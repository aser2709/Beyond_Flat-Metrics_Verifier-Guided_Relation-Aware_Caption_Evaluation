#!/usr/bin/env python3
"""
Generate textual Hierarchical Parsing Graphs from a standard dataset manifest.

Design goals:
- Dataset-independent: reads captions from a standard JSONL manifest.
- Shard-safe: each process writes to its own explicitly supplied output files.
- Resume-safe: existing outputs are reused only when their run signature matches.
- Traceable: preserves raw model output, parsed HSG, failures, configuration,
  source indices, source keys, and input hashes.
- Compatible with the existing relation extractor: output_jsonl contains rows
  in the form {"caption": {"object_0": [...], ...}}.

The external launcher is responsible for:
- selecting free GPUs;
- assigning one shard per worker;
- supplying distinct output paths for every shard;
- merging shard outputs after all shards pass validation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, MutableMapping, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from rtpt.rtpt import RTPT
except ImportError as exc:
    raise ImportError(
        "RTPT is required for pipeline timing. "
        "Install it with: python -m pip install rtpt==0.0.4"
    ) from exc


PROMPT_VERSION = 'hifi_paper_style_v1_plus_author_alignment_v1'

PAPER_PROMPT_TEMPLATE = 'Given an image description, please help me parse and extract all objects and assign a number to each object. For each object, find all attributes and relations related to it, and summarize each as a phrase. Each phrase should contain the object. If there are multiple objects of the same kind, assign a number to each of them.\n\nDescription: A group of people are walking on the beach. One of them is a girl carrying a pink and white umbrella with a black logo waving her hands. Another girl is looking at her.\nOutput:\nObjects:\n1. Object: people_1\nPhrases: a group of people_1, people_1 walking on beach_2\n2. Object: beach_2\nPhrases: beach_2\n......\n\nAdditional formatting requirements:\n\n1. Extract every concrete visual object explicitly mentioned in the description.\n\n2. Assign object numbers globally across the entire description in order of first mention. The numbering must not restart for different object types.\n\nCorrect:\nmechanic_1, gloves_2, delivery van_3, tool cabinet_4\n\nIncorrect:\nmechanic_1, gloves_1, delivery van_1, tool cabinet_1\n\n3. Use sequential object numbers without gaps:\n_1, _2, _3, ...\n\n4. Every numbered object referenced in a phrase must have its own Object entry.\n\n5. Do not create Object entries for actions, attributes, time expressions, seasons, or abstract concepts. Only create an entry when the description explicitly mentions a concrete visual object or place.\n\n6. Use the base object category on the Object line. Put adjectives and descriptive properties in the Phrases line.\n\nCorrect:\nObject: gloves_2\nPhrases: orange gloves_2\n\nIncorrect:\nObject: orange gloves_2\n\n7. Preserve genuine compound object categories.\n\nCorrect:\ndelivery van_3\ntool cabinet_4\ntraffic light_5\n\nDo not reduce delivery van to van when the complete compound name identifies the object category.\n\n8. Use spaces inside multiword object names. The only underscore must be the underscore before the final numeric suffix.\n\nCorrect:\ndelivery van_3\n\nIncorrect:\ndelivery_van_3\n\n9. Every attribute phrase must contain its owning numbered object.\n\nCorrect:\norange gloves_2\nmetal tool cabinet_4\n\n10. Every relation phrase must contain the numbered source object and all numbered target objects.\n\nCorrect:\nmechanic_1 repairs delivery van_3\n\nIncorrect:\nmechanic repairs delivery van\nmechanic_1 repairs delivery van\n\n11. Write each directed relation only under the object that performs or owns the relation as stated in the description.\n\nDo not repeat the relation in reverse under the target object.\n\nFor:\nmechanic_1 repairs delivery van_3\n\ndo not add:\ndelivery van_3 repaired by mechanic_1\n\n12. Do not add passive inverse phrases such as:\nworn by\nheld by\ncarried by\nrepaired by\nkicked by\nwatched by\n\nunless the original description explicitly states the relation in that passive direction.\n\n13. Separate independent attributes and relations into separate comma-separated phrases. Do not join separate facts with "and" when they can be represented as individual phrases.\n\n14. When an object has no additional attribute or relation, use its bare numbered object as its phrase.\n\n15. Preserve articles only where they are grammatically appropriate inside a relation phrase.\n\n16. Do not invent objects, attributes, or relations that are not stated in the description.\n\n17. Output only the Objects and Phrases structure. Do not output reasoning, explanations, notes, or markdown.\n\nSynthetic example:\n\nDescription: A mechanic wearing orange gloves repairs a delivery van beside a metal tool cabinet.\n\nOutput:\nObjects:\n1. Object: mechanic_1\nPhrases: mechanic_1 wearing orange gloves_2, mechanic_1 repairs delivery van_3, mechanic_1 beside metal tool cabinet_4\n2. Object: gloves_2\nPhrases: orange gloves_2\n3. Object: delivery van_3\nPhrases: delivery van_3\n4. Object: tool cabinet_4\nPhrases: metal tool cabinet_4\n\nNow parse the following description according to the original instructions and all additional requirements above.\n\nNow parse the following description in exactly the same format.\nDo not write explanations.\nDo not use markdown.\nUse object names with numeric suffixes like bus_1, building_2, man_1, man_2.\nEvery phrase must contain numbered object names when possible.\n\nDescription: {caption}\nOutput:\nObjects:\n'


PIPELINE_MODE = "author_additive_v1_single_pass_nonthinking"
LOCKED_MODEL_NAME = "Qwen/Qwen3-32B"
LOCKED_MAX_NEW_TOKENS = 512
LOCKED_TOP_P = 0.9
LOCKED_SEED = 1234
LOCKED_NORMALIZER_REPAIR_ENABLED = False

def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def normalize_text(value: Any) -> str:
    return " ".join(str(value).split())


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")

    return hashlib.sha256(payload).hexdigest()


def read_manifest(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []

    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue

            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid manifest JSON on line {line_number}: {exc}"
                ) from exc

            if not isinstance(row, dict):
                raise ValueError(
                    f"Manifest line {line_number} is not a JSON object"
                )

            if "caption" not in row:
                raise KeyError(
                    f"Manifest line {line_number} has no 'caption' field"
                )

            caption = normalize_text(row["caption"])
            if not caption:
                raise ValueError(
                    f"Manifest line {line_number} has an empty caption"
                )

            rows.append(row)

    if not rows:
        raise ValueError(f"Manifest contains no usable rows: {path}")

    return rows


def build_unique_caption_tasks(
    manifest_rows: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Deduplicate captions before model inference.

    The first occurrence determines the canonical caption text. All source
    indices and source keys using the same normalized caption are preserved.
    """
    tasks_by_caption: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()

    for source_index, row in enumerate(manifest_rows):
        caption = normalize_text(row["caption"])
        normalized_caption = normalize_text(caption)

        if normalized_caption not in tasks_by_caption:
            tasks_by_caption[normalized_caption] = {
                "unique_caption_index": len(tasks_by_caption),
                "caption": caption,
                "normalized_caption": normalized_caption,
                "first_source_sample_index": source_index,
                "source_sample_indices": [],
                "source_keys": [],
                "image_paths": [],
            }

        task = tasks_by_caption[normalized_caption]
        task["source_sample_indices"].append(source_index)
        task["source_keys"].append(
            str(row.get("source_key", source_index))
        )

        image_path = row.get("image_path")
        if image_path is not None:
            image_path = str(image_path)
            if image_path not in task["image_paths"]:
                task["image_paths"].append(image_path)

    return list(tasks_by_caption.values())


def clean_object_base(value: str) -> str:
    value = normalize_text(value).lower()
    value = re.sub(r"^(?:a|an|the)\s+", "", value)
    value = re.sub(r"_\d+$", "", value)
    value = re.sub(r"[^a-z0-9_\-\s]", "", value)
    value = value.replace("_", " ")
    value = value.replace("-", " ")
    value = normalize_text(value)

    return value or "object"



def normalize_numbered_object_tokens(text: str) -> str:
    """Convert soccer_ball_1 to soccer ball_1 without removing the id."""
    pattern = re.compile(
        r"\b([A-Za-z0-9]+(?:_[A-Za-z0-9]+)+)_([0-9]+)\b"
    )

    def repl(match: re.Match[str]) -> str:
        return match.group(1).replace("_", " ") + "_" + match.group(2)

    return pattern.sub(repl, text)


def parse_paper_objects_output(
    text: str,
    caption: str,
) -> Dict[str, List[str]]:
    """
    Parse output such as:

    Objects:
    1. Object: people_1
    Phrases: a group of people_1, people_1 walking on beach_2
    2. Object: beach_2
    Phrases: beach_2

    Output keys are deterministically reindexed from zero:
    people_0, beach_1, ...
    """
    cleaned_text = normalize_numbered_object_tokens(text.strip())
    cleaned_text = re.sub(
        r"^```(?:text|json)?",
        "",
        cleaned_text,
        flags=re.IGNORECASE,
    ).strip()
    cleaned_text = re.sub(r"```$", "", cleaned_text).strip()

    objects_position = cleaned_text.lower().find("objects:")
    if objects_position >= 0:
        cleaned_text = cleaned_text[
            objects_position + len("objects:"):
        ].strip()

    lines = [
        line.strip()
        for line in cleaned_text.splitlines()
        if line.strip()
    ]

    parsed_objects: List[Tuple[str, List[str]]] = []
    current_object_index: int | None = None

    for line in lines:
        if re.match(
            r"^(?:description|output|note|explanation)\s*:",
            line,
            flags=re.IGNORECASE,
        ):
            continue

        object_match = re.match(
            r"^(?:\d+\.\s*)?Object\s*:\s*(.+)$",
            line,
            flags=re.IGNORECASE,
        )

        if object_match:
            raw_object = normalize_text(
                object_match.group(1).rstrip(".,;:")
            )
            parsed_objects.append((raw_object, []))
            current_object_index = len(parsed_objects) - 1
            continue

        alternative_object_match = re.match(
            r"^\d+\.\s*(.+?)\s*$",
            line,
        )

        if (
            alternative_object_match
            and "phrases:" not in line.lower()
            and "_" in line
        ):
            raw_object = normalize_text(
                alternative_object_match.group(1).rstrip(".,;:")
            )
            parsed_objects.append((raw_object, []))
            current_object_index = len(parsed_objects) - 1
            continue

        phrase_match = re.match(
            r"^Phrases?\s*:\s*(.*)$",
            line,
            flags=re.IGNORECASE,
        )

        if phrase_match:
            if current_object_index is None:
                continue

            phrase_text = phrase_match.group(1).strip().rstrip(".")
            phrases = [
                normalize_text(part)
                for part in phrase_text.split(",")
                if normalize_text(part)
            ]

            parsed_objects[current_object_index][1].extend(phrases)
            continue

        if current_object_index is not None:
            if len(line.split()) <= 30:
                continuation_phrases = [
                    normalize_text(part)
                    for part in line.rstrip(".").split(",")
                    if normalize_text(part)
                ]
                parsed_objects[current_object_index][1].extend(
                    continuation_phrases
                )

    if not parsed_objects:
        raise ValueError(
            "The model output contains no parseable object entries"
        )

    result: "OrderedDict[str, List[str]]" = OrderedDict()

    for object_index, (raw_object, raw_phrases) in enumerate(
        parsed_objects
    ):
        base = clean_object_base(raw_object)
        object_key = f"{base}_{object_index}"

        unique_phrases: List[str] = []
        seen_phrases = set()

        for phrase in raw_phrases:
            phrase = normalize_text(phrase)
            if not phrase:
                continue

            phrase_lower = phrase.lower()

            if phrase_lower in {
                base,
                f"a {base}",
                f"an {base}",
                f"the {base}",
                object_key.lower(),
                raw_object.lower(),
            }:
                continue

            if phrase not in seen_phrases:
                seen_phrases.add(phrase)
                unique_phrases.append(phrase)

        result[object_key] = unique_phrases

    validate_hsg(result, caption)
    return dict(result)


def validate_hsg(
    hsg: Mapping[str, Any],
    caption: str,
) -> None:
    if not isinstance(hsg, Mapping) or not hsg:
        raise ValueError(
            f"Parsed HSG is empty for caption: {caption!r}"
        )

    for object_key, phrases in hsg.items():
        if not isinstance(object_key, str):
            raise TypeError("Every HSG object key must be a string")

        if not re.search(r"_\d+$", object_key):
            raise ValueError(
                f"HSG object key has no numeric suffix: {object_key!r}"
            )

        if not isinstance(phrases, list):
            raise TypeError(
                f"HSG phrases for {object_key!r} must be a list"
            )

        for phrase in phrases:
            if not isinstance(phrase, str):
                raise TypeError(
                    f"HSG phrase for {object_key!r} is not a string"
                )

            if not normalize_text(phrase):
                raise ValueError(
                    f"HSG phrase for {object_key!r} is empty"
                )


def resolve_torch_dtype(name: str) -> Any:
    normalized = name.lower()

    if normalized in {"float16", "fp16"}:
        return torch.float16
    if normalized in {"bfloat16", "bf16"}:
        return torch.bfloat16
    if normalized in {"float32", "fp32"}:
        return torch.float32
    if normalized == "auto":
        return "auto"

    raise ValueError(f"Unsupported torch dtype: {name}")



META_PHRASE_PATTERNS = (
    "okay, let's",
    "okay, let us",
    "let me ",
    "let's ",
    "now the phrases",
    "now, for each object",
    "for each object",
    "i need to",
    "the user wants",
    "the description is",
    "breaking it down",
    "first,",
    "wait,",
    "so the objects",
    "the objects would be",
    "the main objects",
)

NUMBERED_OBJECT_TOKEN_RE = re.compile(
    r"\b[A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)*_\d+\b"
)


def reject_reasoning_output(raw_text: str) -> None:
    lowered = raw_text.lower()

    if "<think" in lowered or "</think>" in lowered:
        raise ValueError(
            "The model returned Qwen thinking/reasoning output"
        )


def validate_non_meta_hsg(
    hsg: Dict[str, List[str]],
) -> None:
    for object_name, phrases in hsg.items():
        if not isinstance(phrases, list):
            raise TypeError(
                f"HSG phrases for {object_name!r} must be a list"
            )

        for phrase in phrases:
            normalized = normalize_text(str(phrase))
            lowered = normalized.lower()

            if not normalized:
                continue

            if any(
                lowered.startswith(pattern)
                for pattern in META_PHRASE_PATTERNS
            ):
                raise ValueError(
                    "Meta/explanatory text was parsed as an HSG "
                    f"phrase: {normalized!r}"
                )

            if "<think" in lowered or "</think>" in lowered:
                raise ValueError(
                    "Thinking text was parsed as an HSG phrase"
                )

            if not NUMBERED_OBJECT_TOKEN_RE.search(normalized):
                raise ValueError(
                    "Parsed HSG phrase contains no numbered "
                    f"object token: {normalized!r}"
                )

            if normalized.count('"') % 2 != 0:
                raise ValueError(
                    "Parsed HSG phrase contains an unfinished "
                    f"quotation: {normalized!r}"
                )


def get_model_input_device(model: Any) -> torch.device:
    model_device = getattr(model, "device", None)

    if model_device is not None:
        model_device = torch.device(model_device)
        if model_device.type != "meta":
            return model_device

    for parameter in model.parameters():
        if parameter.device.type != "meta":
            return parameter.device

    raise RuntimeError("Could not determine the model input device")


@torch.no_grad()
def generate_raw_text(
    model: Any,
    tokenizer: Any,
    prompt: str,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    qwen_no_thinking: bool,
) -> str:
    """Generate one final answer with Qwen thinking hard-disabled."""
    messages = [{"role": "user", "content": prompt}]
    input_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    inputs = tokenizer([input_text], return_tensors="pt")
    inputs = inputs.to(get_model_input_device(model))

    generation_kwargs: Dict[str, Any] = {
        "max_new_tokens": LOCKED_MAX_NEW_TOKENS,
        "do_sample": False,
        "pad_token_id": tokenizer.eos_token_id,
    }
    outputs = model.generate(**inputs, **generation_kwargs)
    generated_tokens = outputs[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(generated_tokens, skip_special_tokens=True)

def generate_hsg(
    model: Any,
    tokenizer: Any,
    caption: str,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    qwen_no_thinking: bool,
    normalizer_mode: str,
    normalizer_max_new_tokens: int,
    diagnostics: MutableMapping[str, Any] | None = None,
) -> Dict[str, Any]:
    """Run the locked author-aligned single-pass Text-HSG path."""
    if diagnostics is None:
        diagnostics = {}
    else:
        diagnostics.clear()

    initial_prompt = PAPER_PROMPT_TEMPLATE.format(caption=caption)
    diagnostics["initial_prompt"] = initial_prompt
    initial_raw = generate_raw_text(
        model=model,
        tokenizer=tokenizer,
        prompt=initial_prompt,
        max_new_tokens=LOCKED_MAX_NEW_TOKENS,
        temperature=0.0,
        top_p=LOCKED_TOP_P,
        qwen_no_thinking=True,
    )
    diagnostics["initial_raw_model_output"] = initial_raw

    initial_hsg: Dict[str, List[str]] | None = None
    initial_error = ""
    try:
        reject_reasoning_output(initial_raw)
        initial_hsg = parse_paper_objects_output(initial_raw, caption)
        validate_non_meta_hsg(initial_hsg)
    except Exception as exc:
        initial_error = f"{type(exc).__name__}: {exc}"

    diagnostics.update(
        {
            "initial_parsed_hsg": initial_hsg,
            "initial_error": initial_error,
            "normalizer_used": False,
            "normalizer_prompt": "",
            "normalizer_initial_raw_model_output": "",
            "normalizer_initial_error": "",
            "normalizer_repair_used": False,
            "normalizer_repair_prompt": "",
            "normalizer_repair_raw_model_output": "",
            "normalizer_repair_precanonical_hsg": None,
            "normalizer_repair_canonicalization": {},
            "normalizer_repair_parsed_hsg": None,
            "normalizer_repair_error": "",
            "normalizer_raw_model_output": "",
        }
    )

    if initial_hsg is None:
        raise ValueError(initial_error or "Initial Text-HSG generation failed")

    diagnostics["parsed_hsg"] = initial_hsg
    return dict(diagnostics)

def atomic_write_json(
    path: Path,
    value: Any,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(path.name + ".tmp")

    with temporary_path.open("w", encoding="utf-8") as handle:
        json.dump(
            value,
            handle,
            ensure_ascii=False,
            indent=2,
        )
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())

    os.replace(temporary_path, path)


def atomic_write_jsonl(
    path: Path,
    rows: Iterable[Mapping[str, Any]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(path.name + ".tmp")

    with temporary_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(
                json.dumps(
                    row,
                    ensure_ascii=False,
                )
                + "\n"
            )

        handle.flush()
        os.fsync(handle.fileno())

    os.replace(temporary_path, path)


def load_compatibility_output(
    path: Path,
) -> Dict[str, Dict[str, List[str]]]:
    results: Dict[str, Dict[str, List[str]]] = {}

    if not path.exists():
        return results

    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue

            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid output JSONL line {line_number}: {exc}"
                ) from exc

            if not isinstance(row, dict) or len(row) != 1:
                raise ValueError(
                    f"Output line {line_number} must contain exactly "
                    "one caption-to-HSG mapping"
                )

            caption, hsg = next(iter(row.items()))
            normalized_caption = normalize_text(caption)
            validate_hsg(hsg, normalized_caption)
            results[normalized_caption] = hsg

    return results


def load_records_by_caption(
    path: Path,
) -> Dict[str, Dict[str, Any]]:
    records: Dict[str, Dict[str, Any]] = {}

    if not path.exists():
        return records

    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue

            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSONL line {line_number} in {path}: {exc}"
                ) from exc

            if not isinstance(row, dict):
                raise ValueError(
                    f"Line {line_number} in {path} is not an object"
                )

            normalized_caption = normalize_text(
                row.get(
                    "normalized_caption",
                    row.get("caption", ""),
                )
            )

            if not normalized_caption:
                raise ValueError(
                    f"Line {line_number} in {path} has no caption key"
                )

            records[normalized_caption] = row

    return records


def build_run_signature(
    args: argparse.Namespace,
    manifest_sha256: str,
) -> Tuple[str, Dict[str, Any]]:
    signature_data = {
        "pipeline_mode": PIPELINE_MODE,
        "prompt_version": PROMPT_VERSION,
        "manifest_jsonl": str(Path(args.manifest_jsonl).resolve()),
        "manifest_sha256": manifest_sha256,
        "model_name": LOCKED_MODEL_NAME,
        "torch_dtype": args.torch_dtype,
        "device_map": args.device_map,
        "attn_implementation": args.attn_implementation,
        "trust_remote_code": bool(args.trust_remote_code),
        "qwen_no_thinking": True,
        "max_new_tokens": LOCKED_MAX_NEW_TOKENS,
        "temperature": 0.0,
        "top_p": LOCKED_TOP_P,
        "seed": LOCKED_SEED,
        "normalizer_repair_enabled": (
            LOCKED_NORMALIZER_REPAIR_ENABLED
        ),
        "limit_source_rows": args.limit_source_rows,
        "num_shards": args.num_shards,
        "shard_id": args.shard_id,
        "fallback_on_error": False,
        "normalizer_mode": "off",
        "normalizer_max_new_tokens": 0,
        "launcher_gpu_contract_version": (
            args.launcher_gpu_contract_version
        ),
        "launcher_gpu_group_policy": (
            args.launcher_gpu_group_policy
        ),
        "launcher_gpus_per_worker": (
            args.launcher_gpus_per_worker
        ),
        "launcher_max_workers": (
            args.launcher_max_workers
        ),
        "launcher_resolved_gpu_groups": json.loads(
            args.launcher_resolved_gpu_groups_json
        ),
        "launcher_generator_sha256": (
            args.launcher_generator_sha256
        ),
        "launcher_sharder_sha256": (
            args.launcher_sharder_sha256
        ),
        "launcher_prompt_sha256": (
            args.launcher_prompt_sha256
        ),
    }
    return sha256_json(signature_data), signature_data

def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Generate textual HSG JSONL from a standard dataset manifest"
        )
    )

    parser.add_argument(
        "--manifest_jsonl",
        required=True,
    )
    parser.add_argument(
        "--output_jsonl",
        required=True,
        help=(
            "Compatibility JSONL consumed by the relation extractor. "
            "Each line is {caption: hsg}."
        ),
    )
    parser.add_argument(
        "--raw_audit_jsonl",
        required=True,
    )
    parser.add_argument(
        "--failure_jsonl",
        required=True,
    )
    parser.add_argument(
        "--summary_json",
        required=True,
    )

    parser.add_argument(
        "--model_name",
        default=LOCKED_MODEL_NAME,
    )
    parser.add_argument(
        "--torch_dtype",
        default="bfloat16",
        choices=[
            "float16",
            "fp16",
            "bfloat16",
            "bf16",
            "float32",
            "fp32",
            "auto",
        ],
    )
    parser.add_argument(
        "--device_map",
        default="auto",
    )
    parser.add_argument(
        "--attn_implementation",
        default="eager",
    )
    parser.add_argument(
        "--trust_remote_code",
        action="store_true",
    )
    parser.add_argument(
        "--qwen_no_thinking",
        action="store_true",
    )

    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=512,
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
    )
    parser.add_argument(
        "--top_p",
        type=float,
        default=0.9,
    )
    parser.add_argument(
        "--normalizer_mode",
        choices=["off", "conditional", "always"],
        default="off",
    )
    parser.add_argument(
        "--normalizer_max_new_tokens",
        type=int,
        default=768,
    )

    parser.add_argument(
        "--limit_source_rows",
        type=int,
        default=0,
    )
    parser.add_argument(
        "--num_shards",
        type=int,
        default=1,
    )
    parser.add_argument(
        "--shard_id",
        type=int,
        default=0,
    )
    parser.add_argument(
        "--flush_every",
        type=int,
        default=20,
    )
    parser.add_argument(
        "--fallback_on_error",
        action="store_true",
    )
    parser.add_argument(
        "--rtpt_initials",
        default=os.environ.get("RTPT_INITIALS", "AH"),
        help="Initials shown by RTPT in the process title",
    )
    parser.add_argument(
        "--launcher_gpu_contract_version",
        default="",
    )
    parser.add_argument(
        "--launcher_gpu_group_policy",
        default="",
    )
    parser.add_argument(
        "--launcher_gpus_per_worker",
        type=int,
        default=0,
    )
    parser.add_argument(
        "--launcher_max_workers",
        type=int,
        default=0,
    )
    parser.add_argument(
        "--launcher_resolved_gpu_groups_json",
        default="[]",
    )
    parser.add_argument(
        "--launcher_generator_sha256",
        default="",
    )
    parser.add_argument(
        "--launcher_sharder_sha256",
        default="",
    )
    parser.add_argument(
        "--launcher_prompt_sha256",
        default="",
    )

    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--resume",
        action="store_true",
    )
    mode_group.add_argument(
        "--force",
        action="store_true",
    )

    args = parser.parse_args()

    # Locked Stage 00 production policy. Deprecated compatibility flags are
    # accepted by argparse but cannot activate thinking, normalization, repair,
    # fallback generation, sampling, or a different model.
    args.model_name = LOCKED_MODEL_NAME
    args.qwen_no_thinking = True
    args.max_new_tokens = LOCKED_MAX_NEW_TOKENS
    args.temperature = 0.0
    args.top_p = LOCKED_TOP_P
    args.normalizer_mode = "off"
    args.normalizer_max_new_tokens = 1
    args.fallback_on_error = False
    torch.manual_seed(LOCKED_SEED)


    manifest_path = Path(args.manifest_jsonl)
    output_path = Path(args.output_jsonl)
    audit_path = Path(args.raw_audit_jsonl)
    failure_path = Path(args.failure_jsonl)
    summary_path = Path(args.summary_json)

    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Manifest not found: {manifest_path}"
        )

    if args.num_shards < 1:
        raise ValueError("--num_shards must be at least 1")

    if args.shard_id < 0 or args.shard_id >= args.num_shards:
        raise ValueError(
            "--shard_id must satisfy "
            "0 <= shard_id < num_shards"
        )

    if args.limit_source_rows < 0:
        raise ValueError("--limit_source_rows cannot be negative")

    if args.flush_every < 1:
        raise ValueError("--flush_every must be at least 1")

    if args.max_new_tokens < 1:
        raise ValueError("--max_new_tokens must be at least 1")

    if args.normalizer_max_new_tokens < 1:
        raise ValueError("--normalizer_max_new_tokens must be at least 1")

    if args.fallback_on_error and args.normalizer_mode != "off":
        raise ValueError(
            "--fallback_on_error is incompatible with the Qwen normalizer; "
            "malformed normalized HSGs must remain failures"
        )

    if args.temperature < 0:
        raise ValueError("--temperature cannot be negative")

    if not 0 < args.top_p <= 1:
        raise ValueError("--top_p must be in the interval (0, 1]")

    output_files = [
        output_path,
        audit_path,
        failure_path,
        summary_path,
    ]

    if args.force:
        for path in output_files:
            path.unlink(missing_ok=True)

    existing_files = [
        path
        for path in output_files
        if path.exists()
    ]

    if existing_files and not args.resume:
        formatted = "\n".join(str(path) for path in existing_files)
        raise FileExistsError(
            "Output files already exist. Use --resume only for a "
            "matching run, or --force to recreate them:\n"
            f"{formatted}"
        )

    manifest_sha256 = sha256_file(manifest_path)
    run_signature, signature_data = build_run_signature(
        args,
        manifest_sha256,
    )

    if args.resume and existing_files:
        if not summary_path.is_file():
            raise RuntimeError(
                "Cannot safely resume because outputs exist but the "
                "summary file is missing. Use --force to recreate "
                "this shard."
            )

        existing_summary = json.loads(
            summary_path.read_text(encoding="utf-8")
        )

        existing_signature = existing_summary.get("run_signature")

        if existing_signature != run_signature:
            raise RuntimeError(
                "Resume refused because the existing output was "
                "created with a different manifest or configuration.\n"
                f"existing signature: {existing_signature}\n"
                f"current signature : {run_signature}\n"
                "Use --force only when the existing shard should be "
                "discarded."
            )

    manifest_rows = read_manifest(manifest_path)

    if args.limit_source_rows > 0:
        manifest_rows = manifest_rows[:args.limit_source_rows]

    unique_tasks = build_unique_caption_tasks(manifest_rows)

    shard_tasks = [
        task
        for task in unique_tasks
        if task["unique_caption_index"] % args.num_shards
        == args.shard_id
    ]

    shard_caption_keys = {
        task["normalized_caption"]
        for task in shard_tasks
    }

    results = load_compatibility_output(output_path)
    audit_records = load_records_by_caption(audit_path)
    failure_records = load_records_by_caption(failure_path)

    unknown_result_keys = set(results) - shard_caption_keys
    unknown_audit_keys = set(audit_records) - shard_caption_keys
    unknown_failure_keys = set(failure_records) - shard_caption_keys

    if (
        unknown_result_keys
        or unknown_audit_keys
        or unknown_failure_keys
    ):
        raise RuntimeError(
            "Existing output contains captions that do not belong "
            "to the current shard/configuration. Use --force after "
            "checking the paths."
        )

    task_order = {
        task["normalized_caption"]: position
        for position, task in enumerate(shard_tasks)
    }

    def ordered_result_rows() -> Iterable[Dict[str, Any]]:
        for task in shard_tasks:
            key = task["normalized_caption"]
            if key in results:
                yield {
                    task["caption"]: results[key]
                }

    def ordered_record_rows(
        records: Mapping[str, Dict[str, Any]],
    ) -> Iterable[Dict[str, Any]]:
        for key in sorted(
            records,
            key=lambda item: task_order[item],
        ):
            yield records[key]

    def build_summary(
        status: str,
        started_at: str,
    ) -> Dict[str, Any]:
        success_count = sum(
            1
            for row in audit_records.values()
            if row.get("status") == "success"
        )
        fallback_count = sum(
            1
            for row in audit_records.values()
            if row.get("status") == "fallback"
        )
        normalized_count = sum(
            1
            for row in audit_records.values()
            if row.get("normalizer_used") is True
        )

        completed_count = len(results)
        remaining_count = len(shard_tasks) - completed_count

        return {
            "script": Path(__file__).name,
            "prompt_version": PROMPT_VERSION,
            "status": status,
            "started_at": started_at,
            "updated_at": utc_now(),
            "run_signature": run_signature,
            "signature_data": signature_data,
            "inputs": {
                "manifest_jsonl": str(manifest_path),
                "manifest_sha256": manifest_sha256,
            },
            "outputs": {
                "output_jsonl": str(output_path),
                "raw_audit_jsonl": str(audit_path),
                "failure_jsonl": str(failure_path),
                "summary_json": str(summary_path),
            },
            "counts": {
                "manifest_rows_considered": len(manifest_rows),
                "unique_captions_all": len(unique_tasks),
                "unique_captions_in_shard": len(shard_tasks),
                "completed_outputs": completed_count,
                "successful_outputs": success_count,
                "fallback_outputs": fallback_count,
                "normalized_outputs": normalized_count,
                "current_failures": len(failure_records),
                "remaining_without_output": remaining_count,
            },
            "timing": {
                "started_at": started_at,
                "updated_at": utc_now(),
                "elapsed_seconds": round(
                    time.perf_counter() - stage_perf_started,
                    3,
                ),
                "completed_iterations": completed_count,
                "max_iterations": len(shard_tasks),
                "average_seconds_per_completed": (
                    round(
                        (
                            time.perf_counter()
                            - stage_perf_started
                        )
                        / completed_count,
                        3,
                    )
                    if completed_count > 0
                    else None
                ),
            },
            "config": {
                "model_name": args.model_name,
                "torch_dtype": args.torch_dtype,
                "device_map": args.device_map,
                "attn_implementation": args.attn_implementation,
                "trust_remote_code": bool(
                    args.trust_remote_code
                ),
                "qwen_no_thinking": bool(
                    args.qwen_no_thinking
                ),
                "max_new_tokens": args.max_new_tokens,
                "temperature": args.temperature,
                "top_p": args.top_p,
                "seed": LOCKED_SEED,
                "normalizer_mode": args.normalizer_mode,
                "normalizer_repair_enabled": (
                    LOCKED_NORMALIZER_REPAIR_ENABLED
                ),
                "normalizer_max_new_tokens": args.normalizer_max_new_tokens,
                "limit_source_rows": args.limit_source_rows,
                "num_shards": args.num_shards,
                "shard_id": args.shard_id,
                "flush_every": args.flush_every,
                "fallback_on_error": bool(
                    args.fallback_on_error
                ),
                "rtpt_initials": args.rtpt_initials,
            },
        }

    started_at = utc_now()
    stage_perf_started = time.perf_counter()

    def flush(status: str) -> None:
        atomic_write_jsonl(
            output_path,
            ordered_result_rows(),
        )
        atomic_write_jsonl(
            audit_path,
            ordered_record_rows(audit_records),
        )
        atomic_write_jsonl(
            failure_path,
            ordered_record_rows(failure_records),
        )
        atomic_write_json(
            summary_path,
            build_summary(
                status=status,
                started_at=started_at,
            ),
        )

    todo_tasks = [
        task
        for task in shard_tasks
        if task["normalized_caption"] not in results
    ]

    print("=" * 100)
    print("TEXTUAL HSG GENERATION")
    print("=" * 100)
    print("manifest:", manifest_path)
    print("manifest rows considered:", len(manifest_rows))
    print("unique captions all:", len(unique_tasks))
    print(
        "shard:",
        f"{args.shard_id}/{args.num_shards}",
    )
    print("unique captions in shard:", len(shard_tasks))
    print("already completed:", len(results))
    print("to generate:", len(todo_tasks))
    print("model:", args.model_name)
    print("run signature:", run_signature)
    print("=" * 100)

    if not todo_tasks:
        final_status = (
            "complete"
            if len(results) == len(shard_tasks)
            else "incomplete"
        )
        flush(final_status)

        print("No model inference is required.")
        print("status:", final_status)
        return

    rtpt = RTPT(
        name_initials=args.rtpt_initials,
        experiment_name=(
            f"HSG_s{args.shard_id:03d}"
        ),
        max_iterations=max(1, len(todo_tasks)),
    )
    rtpt.start()

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name,
        trust_remote_code=bool(args.trust_remote_code),
    )

    model_kwargs: Dict[str, Any] = {
        "torch_dtype": resolve_torch_dtype(
            args.torch_dtype
        ),
        "device_map": args.device_map,
        "trust_remote_code": bool(
            args.trust_remote_code
        ),
    }

    if args.attn_implementation != "auto":
        model_kwargs["attn_implementation"] = (
            args.attn_implementation
        )

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        **model_kwargs,
    )
    model.eval()

    flush("running")

    for local_index, task in enumerate(todo_tasks, 1):
        caption = task["caption"]
        normalized_caption = task["normalized_caption"]

        print(
            f"[{local_index}/{len(todo_tasks)}] "
            f"{caption}",
            flush=True,
        )

        generation_diagnostics: Dict[str, Any] = {}

        try:
            generation = generate_hsg(
                model=model,
                tokenizer=tokenizer,
                caption=caption,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                qwen_no_thinking=bool(
                    args.qwen_no_thinking
                ),
                normalizer_mode=args.normalizer_mode,
                normalizer_max_new_tokens=(
                    args.normalizer_max_new_tokens
                ),
                diagnostics=generation_diagnostics,
            )
            parsed_hsg = generation["parsed_hsg"]

            results[normalized_caption] = parsed_hsg
            failure_records.pop(
                normalized_caption,
                None,
            )

            audit_records[normalized_caption] = {
                "status": "success",
                "generated_at": utc_now(),
                "unique_caption_index": task[
                    "unique_caption_index"
                ],
                "caption": caption,
                "normalized_caption": normalized_caption,
                "first_source_sample_index": task[
                    "first_source_sample_index"
                ],
                "source_sample_indices": task[
                    "source_sample_indices"
                ],
                "source_keys": task["source_keys"],
                "image_paths": task["image_paths"],
                "model_name": args.model_name,
                "prompt_version": PROMPT_VERSION,
                "prompt": generation["initial_prompt"],
                "raw_model_output": generation[
                    "initial_raw_model_output"
                ],
                "initial_parsed_hsg": generation[
                    "initial_parsed_hsg"
                ],
                "initial_error": generation["initial_error"],
                "normalizer_used": generation["normalizer_used"],
                "normalizer_prompt": generation[
                    "normalizer_prompt"
                ],
                "normalizer_initial_raw_model_output": generation.get(
                    "normalizer_initial_raw_model_output",
                    generation["normalizer_raw_model_output"],
                ),
                "normalizer_initial_error": generation.get(
                    "normalizer_initial_error",
                    "",
                ),
                "normalizer_repair_used": generation.get(
                    "normalizer_repair_used",
                    False,
                ),
                "normalizer_repair_prompt": generation.get(
                    "normalizer_repair_prompt",
                    "",
                ),
                "normalizer_repair_raw_model_output": generation.get(
                    "normalizer_repair_raw_model_output",
                    "",
                ),
                "normalizer_repair_precanonical_hsg": generation.get(
                    "normalizer_repair_precanonical_hsg"
                ),
                "normalizer_repair_canonicalization": generation.get(
                    "normalizer_repair_canonicalization",
                    {},
                ),
                "normalizer_repair_parsed_hsg": generation.get(
                    "normalizer_repair_parsed_hsg"
                ),
                "normalizer_repair_error": generation.get(
                    "normalizer_repair_error",
                    "",
                ),
                "normalizer_raw_model_output": generation[
                    "normalizer_raw_model_output"
                ],
                "parsed_hsg": parsed_hsg,
                "error": "",
            }

        except Exception as exc:
            error_text = (
                f"{type(exc).__name__}: {exc}"
            )

            print(
                f"[ERROR] {error_text}",
                file=sys.stderr,
                flush=True,
            )

            failure_record = {
                "status": "error",
                "generated_at": utc_now(),
                "unique_caption_index": task[
                    "unique_caption_index"
                ],
                "caption": caption,
                "normalized_caption": normalized_caption,
                "first_source_sample_index": task[
                    "first_source_sample_index"
                ],
                "source_sample_indices": task[
                    "source_sample_indices"
                ],
                "source_keys": task["source_keys"],
                "image_paths": task["image_paths"],
                "model_name": args.model_name,
                "prompt_version": PROMPT_VERSION,
                **generation_diagnostics,
                "error": error_text,
            }

            failure_records[
                normalized_caption
            ] = failure_record

            if args.fallback_on_error:
                fallback_hsg = {
                    "object_0": [caption]
                }

                results[
                    normalized_caption
                ] = fallback_hsg

                audit_records[
                    normalized_caption
                ] = {
                    **failure_record,
                    "status": "fallback",
                    "raw_model_output": "",
                    "parsed_hsg": fallback_hsg,
                }
            else:
                audit_records[
                    normalized_caption
                ] = failure_record

        rtpt.step(
            subtitle=(
                f"s{args.shard_id} "
                f"ok={len(results)} "
                f"fail={len(failure_records)}"
            )
        )

        if (
            local_index % args.flush_every == 0
            or local_index == len(todo_tasks)
        ):
            flush("running")
            print(
                f"[FLUSH] completed={len(results)} "
                f"failures={len(failure_records)}",
                flush=True,
            )

    completed = len(results) == len(shard_tasks)
    final_status = (
        "complete"
        if completed
        else "incomplete"
    )

    flush(final_status)

    print("=" * 100)
    print("DONE")
    print("status:", final_status)
    print("completed outputs:", len(results))
    print("expected outputs:", len(shard_tasks))
    print("current failures:", len(failure_records))
    print("output:", output_path)
    print("audit:", audit_path)
    print("failures:", failure_path)
    print("summary:", summary_path)
    print("=" * 100)

    if not completed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
