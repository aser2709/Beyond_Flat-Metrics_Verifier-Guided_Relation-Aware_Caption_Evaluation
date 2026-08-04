#!/usr/bin/env python3
"""
Caption-level LLM relation extractor for standard benchmarks.

New design:
- One LLM call per caption.
- Full caption is the main source.
- HSG objects / phrases are only helper context.
- Output is a JSON array of all extracted relations.

This avoids the bad candidate-pair problem from the older version.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter, OrderedDict, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

try:
    from rtpt.rtpt import RTPT
except ImportError as exc:
    raise ImportError(
        "RTPT is required for relation-extraction timing. "
        "Install it with: python -m pip install rtpt==0.0.4"
    ) from exc


ALLOWED_FAMILIES = {"spatial", "semantic", "possessive"}

WEAK_RELATIONS_TO_DROP = {
    "offshore",
    "from",
}

ATTRIBUTE_ONLY_TERMS = {
    "blue", "red", "green", "yellow", "orange", "black", "white", "brown",
    "gray", "grey", "colorful", "brightly painted", "painted",
    "large", "small", "rusted", "custom", "close up", "front drivers side",
    "front driver's side", "drivers side", "driver side",
}

PART_TERMS = {
    "headlight", "headlights", "wheel", "wheels", "door", "doors",
    "window", "windows", "front", "side", "driver side", "drivers side",
    "front drivers side", "front driver's side"
}

WHOLE_TERMS = {
    "car", "cars", "corvette", "vehicle", "truck", "bus", "boat", "ship",
    "bike", "bicycle", "motorcycle", "airplane", "plane", "train"
}


NON_CROPPABLE_CONTEXT_TERMS = {
    "country", "countryside", "image", "picture", "photo", "scene"
}

SCENE_WITH_OBJECT_TERMS = {
    "sky", "background", "country", "countryside", "scene"
}

SCENE_CONTAINER_TERMS = {
    "room", "bedroom", "dining room", "living room", "living area",
    "courtyard", "kitchen", "bathroom", "restaurant", "building",
    "area", "field"
}

WEAK_WITH_OBJECT_TERMS = {
    "grass", "road", "window", "sofa", "sky", "background"
}

NON_CROPPABLE_OBJECT_TERMS = {
    "none", "null", "nothing",
    "camera", "viewer",
    "romp", "a romp", "stunt", "a stunt", "trick", "a trick",
    "smile", "smiles", "performance", "activity"
}

CORE_MODIFIER_TERMS = ATTRIBUTE_ONLY_TERMS | {
    "a", "an", "the", "one", "two", "three", "four", "five",
    "first", "second", "third", "fourth", "fifth",
    "potted", "wooden", "furry", "clear"
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def normalize_spaces(x: Any) -> str:
    return " ".join(str(x).split())


def normalize_caption(x: Any) -> str:
    return normalize_spaces(x)


def normalize_loose(x: Any) -> str:
    x = str(x).lower()
    x = re.sub(r"[^a-z0-9\s]", " ", x)
    return normalize_spaces(x)


def normalize_label(x: Any) -> str:
    x = str(x)
    x = re.sub(r"_\d+\b", "", x)
    x = x.replace("_", " ")
    x = normalize_spaces(x)
    return x


def read_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_no}: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"Expected JSON object at {path}:{line_no}")
            yield obj


def load_hsg_jsonl(path: Path) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, str]]:
    exact_map: Dict[str, Dict[str, Any]] = {}
    loose_to_exact: Dict[str, str] = {}

    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if not isinstance(obj, dict):
                raise ValueError(f"Expected dict at {path}:{line_no}")
            for caption, hsg in obj.items():
                cap_norm = normalize_caption(caption)
                exact_map[cap_norm] = hsg
                loose_to_exact[normalize_loose(caption)] = cap_norm

    return exact_map, loose_to_exact


def find_hsg_for_caption(
    caption: str,
    exact_map: Dict[str, Dict[str, Any]],
    loose_to_exact: Dict[str, str],
) -> Tuple[Optional[Dict[str, Any]], str, Optional[str]]:
    cap_norm = normalize_caption(caption)
    if cap_norm in exact_map:
        return exact_map[cap_norm], "exact_space_normalized", cap_norm

    loose = normalize_loose(caption)
    if loose in loose_to_exact:
        exact_key = loose_to_exact[loose]
        return exact_map[exact_key], "loose_normalized", exact_key

    return None, "missing", None


def build_hsg_context(hsg: Dict[str, Any], max_objects: int = 30, max_phrases: int = 40) -> Tuple[List[str], List[str]]:
    object_inventory: List[str] = []
    phrase_hints: List[str] = []

    if not isinstance(hsg, dict):
        return object_inventory, phrase_hints

    for obj_key, phrases in hsg.items():
        clean_obj = normalize_label(obj_key)
        if clean_obj and clean_obj not in object_inventory:
            object_inventory.append(clean_obj)

        if isinstance(phrases, list):
            for p in phrases:
                clean_p = normalize_label(p)
                if clean_p and clean_p not in phrase_hints:
                    phrase_hints.append(clean_p)

    return object_inventory[:max_objects], phrase_hints[:max_phrases]


def build_prompt(caption: str, object_inventory: List[str], phrase_hints: List[str]) -> str:
    object_block = "\n".join(f"- {x}" for x in object_inventory) if object_inventory else "(none)"
    phrase_block = "\n".join(f"- {x}" for x in phrase_hints) if phrase_hints else "(none)"

    return f"""
You are extracting ALL visually checkable relations from one caption.

Main task:
Read the caption and return all pairwise visual relations described in it.

Important rules:
1. The full caption is the main source of truth.
2. The HSG object inventory and HSG phrase hints are only helper context. Ignore them if they are noisy or contradict the caption.
3. Preserve useful descriptors in entity names when needed:
   examples: "first wooden person", "second wooden person", "blue sky", "young child", "red ribbons".
4. Extract all valid pairwise visual relations, not just one.
5. For long enumerated captions, extract the explicit repeated relations such as "by", "near", "under", "on", "in".
6. Do not return duplicates or near-duplicates. If two relations express the same fact, keep only the clearest one.
7. Both subject and object must be visible/croppable entities. Do NOT output relations with object "none", "camera", "viewer", "stunt", "trick", "romp", or other abstract events.
7. Do not return vague scene-level statements that are not a direct relation between two entities.
8. Avoid weak location words such as "offshore" if a clearer relation already exists, such as "docked in".
9. Do not make attributes into objects. For example, do NOT output:
   car --has--> blue
   car --has--> brightly painted
   Instead, ignore pure color/material/quality attributes here.
10. Do not output scene-context "with" relations such as:
   bus --with--> clear blue sky
   man --with--> background
   These are not direct object-object relations.
11. Treat part-whole and "of" relations as possessive, for example:
   "headlights of a car" -> headlights --part of--> car [possessive]
12. Only use these relation families:
   - spatial
   - semantic
   - possessive

Family definitions:
- spatial: location / geometric / support / relative-position relations
  examples: in, on, under, above, near, by, next to, behind, in front of
- semantic: action / interaction / activity relations
  examples: looking at, riding, holding, playing with, pulling, chasing
- possessive: ownership / wearing / carrying / attachment / part-whole / with-has relations
  examples: wearing, carrying, has, with, attached to, part of, of

Return ONLY valid JSON in this exact schema:
{{
  "relations": [
    {{
      "subject": "entity text",
      "relation": "short relation phrase",
      "object": "entity text",
      "relation_family": "spatial|semantic|possessive",
      "confidence": 0.0,
      "reason": "short reason"
    }}
  ]
}}

If no valid relations are present, return:
{{"relations": []}}

Caption:
{caption}

HSG object inventory:
{object_block}

HSG phrase hints:
{phrase_block}
""".strip()


def remove_think_blocks(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


def safe_json_extract(text: str) -> Dict[str, Any]:
    text = remove_think_blocks(text)
    text = text.strip()
    text = re.sub(r"^```(?:json)?", "", text, flags=re.I).strip()
    text = re.sub(r"```$", "", text).strip()

    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass

    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        raise ValueError(f"No JSON object found in model output: {text[:500]}")
    obj = json.loads(m.group(0))
    if not isinstance(obj, dict):
        raise ValueError("Extracted JSON is not an object")
    return obj


def normalize_family(fam: Any) -> str:
    x = normalize_spaces(str(fam)).lower()
    mapping = {
        "spatial": "spatial",
        "semantic": "semantic",
        "possessive": "possessive",
        "spatial relation": "spatial",
        "semantic relation": "semantic",
        "possessive relation": "possessive",
        "action": "semantic",
        "interaction": "semantic",
        "activity": "semantic",
        "position": "spatial",
        "location": "spatial",
        "possession": "possessive",
        "wearing": "possessive",
    }
    return mapping.get(x, "")


def clamp01(x: Any, default: float = 0.0) -> float:
    try:
        v = float(x)
    except Exception:
        return default
    if v != v:
        return default
    return max(0.0, min(1.0, v))


def load_local_model_and_tokenizer(
    model_name: str,
    torch_dtype_name: str,
    device_map: str,
    attn_implementation: str,
    trust_remote_code: bool,
):
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=trust_remote_code,
    )

    dtype_name = str(torch_dtype_name).lower()
    torch_dtype = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
        "fp32": torch.float32,
        "auto": "auto",
    }.get(dtype_name, torch.float16)

    kwargs = {
        "device_map": device_map,
        "trust_remote_code": trust_remote_code,
    }

    if torch_dtype != "auto":
        kwargs["torch_dtype"] = torch_dtype
    else:
        kwargs["torch_dtype"] = "auto"

    if attn_implementation:
        kwargs["attn_implementation"] = attn_implementation

    try:
        model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    except TypeError:
        if "torch_dtype" in kwargs:
            kwargs["dtype"] = kwargs.pop("torch_dtype")
        model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)

    model.eval()
    return model, tokenizer


def build_messages(prompt: str) -> List[Dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You are a strict relation extraction system. "
                "Return only valid JSON. Do not include markdown."
            ),
        },
        {"role": "user", "content": prompt},
    ]


def apply_chat_template_text(tokenizer: Any, messages: List[Dict[str, str]], qwen_no_thinking: bool) -> str:
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=(not qwen_no_thinking),
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )


def first_model_device(model: torch.nn.Module) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def call_local_chat_model(
    model: Any,
    tokenizer: Any,
    prompt: str,
    max_new_tokens: int,
    temperature: float,
    qwen_no_thinking: bool,
) -> str:
    messages = build_messages(prompt)
    text = apply_chat_template_text(tokenizer, messages, qwen_no_thinking=qwen_no_thinking)

    inputs = tokenizer(text, return_tensors="pt")
    device = first_model_device(model)
    inputs = {k: v.to(device) for k, v in inputs.items()}

    do_sample = temperature > 0.0
    gen_kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "use_cache": True,
    }
    if do_sample:
        gen_kwargs["temperature"] = temperature

    with torch.no_grad():
        output_ids = model.generate(**inputs, **gen_kwargs)

    input_len = int(inputs["input_ids"].shape[-1])
    new_ids = output_ids[0][input_len:]
    return tokenizer.decode(new_ids, skip_special_tokens=True).strip()


def dedup_relations(relations: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen = set()
    kept = []
    for r in relations:
        key = (
            normalize_spaces(r.get("subject", "")).lower(),
            normalize_spaces(r.get("relation", "")).lower(),
            normalize_spaces(r.get("object", "")).lower(),
            normalize_spaces(r.get("relation_family", "")).lower(),
        )
        if key in seen:
            continue
        seen.add(key)
        kept.append(r)
    return kept


def looks_attribute_only(x: str) -> bool:
    x_norm = normalize_spaces(x).lower()
    if not x_norm:
        return True
    if x_norm in ATTRIBUTE_ONLY_TERMS:
        return True

    # Color-only or adjective-only objects are not useful for subject/object crop verification.
    words = x_norm.split()
    if len(words) <= 3 and all(w in ATTRIBUTE_ONLY_TERMS for w in words):
        return True

    return False


def contains_any_word(text: str, words: set) -> bool:
    text_l = normalize_spaces(text).lower()
    toks = set(text_l.replace("-", " ").split())
    for w in words:
        w_l = w.lower()
        if w_l in text_l or w_l in toks:
            return True
    return False


def looks_part_whole(subject: str, object_: str) -> bool:
    return contains_any_word(subject, PART_TERMS) and contains_any_word(object_, WHOLE_TERMS)


def normalize_relation_semantics(subject: str, relation: str, object_: str, family: str) -> tuple[str, str]:
    rel_l = normalize_spaces(relation).lower()

    # Normalize pure "of" as part-whole when the family is possessive.
    if rel_l == "of" and family == "possessive":
        return "part of", "possessive"

    # Convert common part-on-whole errors, e.g. headlights on car.
    if rel_l in {"on", "of"} and looks_part_whole(subject, object_):
        return "part of", "possessive"

    # Normalize scene/container relations.
    # Examples:
    # bedroom with bed -> bedroom contains bed
    # courtyard has pagoda -> courtyard contains pagoda
    if rel_l in {"with", "has"} and contains_any_word(subject, SCENE_CONTAINER_TERMS):
        return "contains", "spatial"

    return relation, family


def entity_core_tokens(text: str) -> set:
    text_l = normalize_spaces(text).lower()
    text_l = text_l.replace("-", " ")
    toks = []
    for tok in text_l.split():
        tok = tok.strip()
        if not tok or tok in CORE_MODIFIER_TERMS:
            continue
        # very light singularization for common plurals
        if tok.endswith("s") and len(tok) > 3:
            tok = tok[:-1]
        toks.append(tok)
    return set(toks)


def looks_same_core_entity(a: str, b: str) -> bool:
    ca = entity_core_tokens(a)
    cb = entity_core_tokens(b)
    if not ca or not cb:
        return False
    return ca == cb


def should_drop_text_relation(subject: str, relation: str, object_: str, family: str) -> str:
    rel_l = normalize_spaces(relation).lower()
    obj_l = normalize_spaces(object_).lower()

    # Drop explicit invalid or abstract objects that cannot be cropped.
    if obj_l in NON_CROPPABLE_OBJECT_TERMS:
        return f"non-croppable object dropped: {object_}"

    # Drop abstract/context objects that cannot be cropped reliably.
    if obj_l in NON_CROPPABLE_CONTEXT_TERMS:
        return f"non-croppable context object dropped: {object_}"

    # Drop scene-context 'with' relations, e.g. bus --with--> clear blue sky.
    if rel_l == "with" and contains_any_word(object_, SCENE_WITH_OBJECT_TERMS):
        return f"scene-context with relation dropped: {subject} --{relation}--> {object_}"

    # Drop vague object-with-background/object-with-scene relations.
    # Examples: tv with sofa, tv with window, bicycle with grass.
    # These are usually co-occurrence, not a clear relation for verifier crops.
    if rel_l == "with" and not contains_any_word(subject, SCENE_CONTAINER_TERMS):
        if contains_any_word(object_, WEAK_WITH_OBJECT_TERMS):
            return f"weak with relation dropped: {subject} --{relation}--> {object_}"

    # Drop self-core relations like plant --sprouted--> potted plant.
    # These are usually malformed object/object pairs rather than real pairwise relations.
    if looks_same_core_entity(subject, object_) and rel_l not in {"part of"}:
        return f"same-core entity relation dropped: {subject} --{relation}--> {object_}"

    return ""


def validate_relation_list(parsed: Dict[str, Any], min_confidence: float) -> Tuple[List[Dict[str, Any]], List[str]]:
    accepted: List[Dict[str, Any]] = []
    rejected_reasons: List[str] = []

    relations = parsed.get("relations", [])
    if not isinstance(relations, list):
        return accepted, ["relations field is not a list"]

    for item in relations:
        if not isinstance(item, dict):
            rejected_reasons.append("relation item not dict")
            continue

        subject = normalize_spaces(item.get("subject", ""))
        relation = normalize_spaces(item.get("relation", ""))
        object_ = normalize_spaces(item.get("object", ""))
        family = normalize_family(item.get("relation_family", ""))
        confidence = clamp01(item.get("confidence", 0.0), 0.0)
        reason = normalize_spaces(item.get("reason", ""))

        relation, family = normalize_relation_semantics(subject, relation, object_, family)

        if not subject or not relation or not object_:
            rejected_reasons.append("missing subject/relation/object")
            continue
        if family not in ALLOWED_FAMILIES:
            rejected_reasons.append(f"invalid family: {family}")
            continue
        if subject.lower() == object_.lower():
            rejected_reasons.append("subject equals object")
            continue

        rel_l = relation.lower().strip()
        if rel_l in WEAK_RELATIONS_TO_DROP:
            rejected_reasons.append(f"weak relation dropped: {relation}")
            continue

        drop_reason = should_drop_text_relation(subject, relation, object_, family)
        if drop_reason:
            rejected_reasons.append(drop_reason)
            continue

        if looks_attribute_only(subject):
            rejected_reasons.append(f"attribute-only subject dropped: {subject}")
            continue

        if looks_attribute_only(object_):
            rejected_reasons.append(f"attribute-only object dropped: {object_}")
            continue

        if confidence < min_confidence:
            rejected_reasons.append(f"low confidence: {confidence}")
            continue

        accepted.append({
            "subject": subject,
            "relation": relation,
            "object": object_,
            "relation_family": family,
            "confidence": confidence,
            "reason": reason,
        })

    accepted = dedup_relations(accepted)
    return accepted, rejected_reasons


def main() -> None:
    ap = argparse.ArgumentParser()

    ap.add_argument("--manifest_jsonl", required=True)
    ap.add_argument("--gpt_txt", required=True)
    ap.add_argument("--output_jsonl", required=True)
    ap.add_argument("--raw_audit_jsonl", required=True)
    ap.add_argument("--summary_json", required=True)

    ap.add_argument("--caption_id_prefix", default="bench")
    ap.add_argument("--relation_id_prefix", default="bench_rel_")

    ap.add_argument("--model_name", default="Qwen/Qwen3-8B")
    ap.add_argument("--torch_dtype", default="float16", choices=["float16", "fp16", "bfloat16", "bf16", "float32", "fp32", "auto"])
    ap.add_argument("--device_map", default="auto")
    ap.add_argument("--attn_implementation", default="eager")
    ap.add_argument("--trust_remote_code", action="store_true")
    ap.add_argument("--qwen_no_thinking", action="store_true")
    ap.add_argument("--max_new_tokens", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=0.0)

    ap.add_argument("--limit_source_rows", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--shard_id", type=int, default=0)
    ap.add_argument("--max_relations_per_caption", type=int, default=0)
    ap.add_argument("--min_confidence", type=float, default=0.30)
    ap.add_argument(
        "--rtpt_initials",
        default="AH",
        help="Initials shown by RTPT in the process title",
    )

    args = ap.parse_args()

    manifest_path = Path(args.manifest_jsonl)
    gpt_path = Path(args.gpt_txt)
    output_path = Path(args.output_jsonl)
    raw_path = Path(args.raw_audit_jsonl)
    summary_path = Path(args.summary_json)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    exact_hsg, loose_to_exact = load_hsg_jsonl(gpt_path)

    manifest_rows_all = list(read_jsonl(manifest_path))
    indexed_manifest_rows = list(enumerate(manifest_rows_all))

    if args.limit_source_rows and args.limit_source_rows > 0:
        indexed_manifest_rows = indexed_manifest_rows[:args.limit_source_rows]

    if args.num_shards < 1:
        raise SystemExit("--num_shards must be >= 1")
    if args.shard_id < 0 or args.shard_id >= args.num_shards:
        raise SystemExit("--shard_id must satisfy 0 <= shard_id < num_shards")

    if args.num_shards > 1:
        indexed_manifest_rows = [
            (orig_idx, row)
            for orig_idx, row in indexed_manifest_rows
            if orig_idx % args.num_shards == args.shard_id
        ]

    stage_started_at = utc_now()
    stage_perf_started = time.perf_counter()

    print("Loading local LLM:", args.model_name, flush=True)
    model, tokenizer = load_local_model_and_tokenizer(
        model_name=args.model_name,
        torch_dtype_name=args.torch_dtype,
        device_map=args.device_map,
        attn_implementation=args.attn_implementation,
        trust_remote_code=bool(args.trust_remote_code),
    )
    print("Local LLM loaded.", flush=True)

    relation_counter = 0
    accepted_total = 0
    call_count = 0
    family_counter = Counter()
    caption_match_counter = Counter()
    skipped_counter = Counter()

    processed_caption_count = 0

    caption_rtpt = RTPT(
        name_initials=args.rtpt_initials,
        experiment_name=f"REL_s{args.shard_id:03d}",
        max_iterations=max(1, len(indexed_manifest_rows)),
    )
    caption_rtpt.start()

    def mark_caption_done(
        caption_id: str,
        status: str,
    ) -> None:
        nonlocal processed_caption_count

        processed_caption_count += 1

        caption_rtpt.step(
            subtitle=(
                f"{caption_id} "
                f"{processed_caption_count}/"
                f"{len(indexed_manifest_rows)} "
                f"{status}"
            )
        )

    with output_path.open("w", encoding="utf-8") as fout, raw_path.open("w", encoding="utf-8") as fraw:
        for local_idx, (source_index, row) in enumerate(indexed_manifest_rows):
            source_key = str(row.get("source_key", source_index))
            image_path = str(row["image_path"])
            caption = normalize_caption(row["caption"])
            caption_id = f"{args.caption_id_prefix}_{source_index:06d}"

            hsg, match_mode, hsg_key = find_hsg_for_caption(caption, exact_hsg, loose_to_exact)
            caption_match_counter[match_mode] += 1

            if hsg is None:
                skipped_counter["missing_hsg_for_caption"] += 1
                mark_caption_done(
                    caption_id,
                    "missing_hsg",
                )
                continue

            object_inventory, phrase_hints = build_hsg_context(hsg)
            prompt = build_prompt(caption, object_inventory, phrase_hints)

            try:
                raw_text = call_local_chat_model(
                    model=model,
                    tokenizer=tokenizer,
                    prompt=prompt,
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                    qwen_no_thinking=args.qwen_no_thinking,
                )
                parsed = safe_json_extract(raw_text)
                parse_error = ""
            except Exception as exc:
                raw_text = ""
                parsed = {}
                parse_error = f"{type(exc).__name__}: {exc}"

            call_count += 1

            accepted_relations, rejected_reasons = validate_relation_list(parsed, args.min_confidence)

            if args.max_relations_per_caption and args.max_relations_per_caption > 0:
                accepted_relations = accepted_relations[:args.max_relations_per_caption]

            raw_rec = OrderedDict()
            raw_rec["caption_id"] = caption_id
            raw_rec["source_sample_index"] = source_index
            raw_rec["source_key"] = source_key
            raw_rec["image_path"] = image_path
            raw_rec["caption"] = caption
            raw_rec["hsg_caption_match_mode"] = match_mode
            raw_rec["hsg_caption_key_used"] = hsg_key
            raw_rec["hsg_object_inventory"] = object_inventory
            raw_rec["hsg_phrase_hints"] = phrase_hints
            raw_rec["llm_model"] = args.model_name
            raw_rec["llm_backend"] = "local_huggingface"
            raw_rec["prompt"] = prompt
            raw_rec["raw_model_output"] = raw_text
            raw_rec["parsed"] = parsed
            raw_rec["parse_error"] = parse_error
            raw_rec["accepted_relations"] = accepted_relations
            raw_rec["rejected_reasons"] = rejected_reasons

            fraw.write(json.dumps(raw_rec, ensure_ascii=False) + "\n")
            fraw.flush()

            if parse_error:
                skipped_counter["parse_or_generation_error"] += 1
                mark_caption_done(
                    caption_id,
                    "generation_error",
                )
                continue

            if not accepted_relations:
                skipped_counter["no_accepted_relations"] += 1
                mark_caption_done(
                    caption_id,
                    "no_relations",
                )
                continue

            for local_rel_i, rel in enumerate(accepted_relations):
                relation_counter += 1
                accepted_total += 1
                family_counter[rel["relation_family"]] += 1

                out = OrderedDict()
                # Deterministic and shard-safe relation id:
                # source_index is unique globally, local_rel_i is unique inside one caption.
                out["relation_id"] = f"{args.relation_id_prefix}{source_index:06d}_r{local_rel_i:02d}"
                out["caption_id"] = caption_id
                out["source_sample_index"] = source_index
                out["source_key"] = source_key
                out["image_path"] = image_path
                out["caption"] = caption

                out["subject"] = rel["subject"]
                out["relation"] = rel["relation"]
                out["object"] = rel["object"]
                out["relation_family"] = rel["relation_family"]

                out["llm_confidence"] = rel["confidence"]
                out["llm_reason"] = rel["reason"]
                out["llm_model"] = args.model_name
                out["llm_backend"] = "local_huggingface"

                out["hsg_caption_match_mode"] = match_mode
                out["hsg_caption_key_used"] = hsg_key
                out["hsg_object_inventory"] = object_inventory
                out["hsg_phrase_hints"] = phrase_hints

                fout.write(json.dumps(out, ensure_ascii=False) + "\n")
                fout.flush()

            print(f"[CAPTION OK] {caption_id} -> {len(accepted_relations)} relation(s)", flush=True)

            mark_caption_done(
                caption_id,
                f"relations={len(accepted_relations)}",
            )

    stage_completed_at = utc_now()
    elapsed_seconds = round(
        time.perf_counter() - stage_perf_started,
        3,
    )

    summary = {
        "script": Path(__file__).name,
        "manifest_jsonl": str(manifest_path),
        "gpt_txt": str(gpt_path),
        "output_jsonl": str(output_path),
        "raw_audit_jsonl": str(raw_path),
        "source_rows_seen": len(indexed_manifest_rows),
        "caption_level_llm_calls": call_count,
        "accepted_relations": accepted_total,
        "selected_by_family": dict(family_counter),
        "caption_match_counter": dict(caption_match_counter),
        "skipped": dict(skipped_counter),
        "timing": {
            "started_at": stage_started_at,
            "completed_at": stage_completed_at,
            "elapsed_seconds": elapsed_seconds,
            "processed_caption_iterations": processed_caption_count,
            "expected_caption_iterations": len(indexed_manifest_rows),
            "average_seconds_per_processed_caption": (
                round(
                    elapsed_seconds / processed_caption_count,
                    3,
                )
                if processed_caption_count > 0
                else None
            ),
        },
        "config": {
            "model_name": args.model_name,
            "llm_backend": "local_huggingface",
            "torch_dtype": args.torch_dtype,
            "device_map": args.device_map,
            "attn_implementation": args.attn_implementation,
            "qwen_no_thinking": bool(args.qwen_no_thinking),
            "limit_source_rows": args.limit_source_rows,
            "num_shards": args.num_shards,
            "shard_id": args.shard_id,
            "max_relations_per_caption": args.max_relations_per_caption,
            "min_confidence": args.min_confidence,
            "rtpt_initials": args.rtpt_initials,
        },
    }

    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("=" * 100)
    print("DONE")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
