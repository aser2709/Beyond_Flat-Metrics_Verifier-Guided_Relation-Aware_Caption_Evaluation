#!/usr/bin/env python3
"""
relcf_19_qwen3vl32b_yesno_relation_verifier.py

Run the two-pass Qwen3-VL-32B-Instruct yes/no verifier for semantic,
spatial, and possessive relation-crop records produced by relcf_18.

Critical design choices implemented here:
  - Spatial records are verified with a geometry/position-focused prompt.
  - Pass 1 uses generation only to produce visual evidence.
  - Pass 2 does NOT use generate(); it uses a direct model(**final_prefix_inputs)
    forward pass and reads final_logits = logits[0, -1, :].
  - Pass 2 final_prefix_inputs are rebuilt from the full pass-2 chat-template
    text using processor(text=text, images=[crop_image], return_tensors="pt").
  - Pass 1 uses add_generation_prompt=True.
  - Pass 2 uses add_generation_prompt=False.
  - The single-item Pass 2 processor call does not use padding=True.
  - Truncated Pass 1 evidence is decoded with skip_special_tokens=False.
  - P(YES) is normalized only between logsumexp(YES token IDs) and
    logsumexp(NO token IDs).
  - "Final answer:" is placed in the assistant turn of the Pass 2 messages.

Before running verification, audit the tokenizer once and hardcode the
single-token YES/NO IDs below. Do not use string forms for final-logit indexing.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import time

# STAGE06_PROCESS_TITLE_ETA_PATCH_V1_BEGIN
# Updates the OS process title so nvidia-smi shows Stage06 progress/ETA.
# Uses setproctitle when available; falls back to prctl's short comm name.
import ctypes as _stage06_ctypes
import math as _stage06_math
import os as _stage06_os

try:
    from setproctitle import setproctitle as _stage06_setproctitle  # type: ignore
except Exception:
    _stage06_setproctitle = None  # type: ignore


def _stage06_eta_hms(seconds: object) -> str:
    try:
        value = float(seconds)  # type: ignore[arg-type]
    except Exception:
        return "unknown"
    if not _stage06_math.isfinite(value) or value < 0:
        return "unknown"
    value_i = int(round(value))
    hours, rem = divmod(value_i, 3600)
    minutes, secs = divmod(rem, 60)
    if hours >= 100:
        return f"{hours}h"
    if hours:
        return f"{hours:02d}h{minutes:02d}m"
    return f"{minutes:02d}m{secs:02d}s"


def _stage06_compact_gpu_label() -> str:
    raw = _stage06_os.environ.get("CUDA_VISIBLE_DEVICES", "?")
    compact = "".join(ch for ch in raw if ch.isdigit())
    return compact or "auto"


def _stage06_update_process_title(done: int, total: int, elapsed_seconds: float, extra: str = "") -> None:
    if str(_stage06_os.environ.get("STAGE06_ENABLE_PROCESS_TITLE", "1")).lower() in {"0", "false", "no"}:
        return

    total_i = max(1, int(total))
    done_i = max(0, min(int(done), total_i))
    elapsed = max(0.001, float(elapsed_seconds))
    rate = done_i / elapsed if done_i > 0 else 0.0
    remaining = (total_i - done_i) / rate if rate > 0 else None
    pct = 100.0 * done_i / total_i
    eta = _stage06_eta_hms(remaining)

    # Keep the beginning compact because some tools truncate process names.
    title = f"@P06g{_stage06_compact_gpu_label()} {done_i}/{total_i} {pct:04.1f}% eta={eta}"
    if extra:
        title = f"{title} {extra[:20]}"

    if _stage06_setproctitle is not None:
        try:
            _stage06_setproctitle(title)
            return
        except Exception:
            pass

    # Fallback: Linux comm is limited to 15 bytes, but still identifies the worker.
    try:
        libc = _stage06_ctypes.CDLL(None)
        short = title[:15].encode("utf-8", errors="ignore")
        libc.prctl(15, _stage06_ctypes.c_char_p(short), 0, 0, 0)
    except Exception:
        pass
# STAGE06_PROCESS_TITLE_ETA_PATCH_V1_END

from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
from PIL import Image
from transformers import AutoProcessor

try:
    from transformers import Qwen3VLForConditionalGeneration  # type: ignore
except Exception:  # pragma: no cover
    Qwen3VLForConditionalGeneration = None  # type: ignore

try:
    from transformers import AutoModelForImageTextToText  # type: ignore
except Exception:  # pragma: no cover
    AutoModelForImageTextToText = None  # type: ignore


# -----------------------------------------------------------------------------
# IMPORTANT: replace these after running --audit_token_ids_only once.
# Keep only integer IDs whose candidate string is exactly one tokenizer token.
# Do not put strings in final_logits indexing.
# -----------------------------------------------------------------------------
YES_TOKEN_IDS: List[int] = [7414, 9454, 9693, 9834, 14004, 14080]
NO_TOKEN_IDS: List[int] = [902, 2152, 2308, 2753, 5664, 8996]

MODEL_NAME_DEFAULT = "Qwen/Qwen3-VL-32B-Instruct"
PASS1_TRUNCATION_SIDE = "left_keep_last_256"
SCORE_TYPE = "independent_yes_probability"
DECISION_RULE_VERSION = "strict_yes_gt_no_with_entity_identity_gate_and_full_image_fallback_v3"
OUTLINED_MODE = "outlined_pair_v1"
FULL_IMAGE_FALLBACK_MODE = "full_image_no_distinct_pair_fallback_v1"
VISUAL_USABILITY_FALLBACK_MODE = "full_image_no_usable_crop_fallback_v1"
FULL_IMAGE_FALLBACK_MODES = {FULL_IMAGE_FALLBACK_MODE, VISUAL_USABILITY_FALLBACK_MODE}
ADAPTIVE_POLICY_VERSION = "top10_min_side96_first5yes_highest_pyes_v2"
FULL_IMAGE_FALLBACK_SUFFIX = "__full_image_no_distinct_pair_fallback_v1"
VISUAL_USABILITY_FALLBACK_SUFFIX = "__full_image_no_usable_crop_fallback_v1"


SCHEMA_KEYS = [
    "relation_id",
    "caption_id",
    "image_path",
    "caption",
    "subject",
    "object",
    "relation",
    "variant",
    "source_variant",
    "expected_decision",
    "expected_verifier_label",
    "source_label",
    "reused_grounding_from_relation_id",
    "grounding_reused_for_relation_variant",
    "relation_family",
    "verification_mode",
    "crop_path",
    "crop_clean_path",
    "overlay_full_path",
    "crop_mask_overlay_path",
    "crop_longest_side_px",
    "aspect_ratio_fixed",
    "grounding_mode",
    "low_confidence_grounding",
    "score_reliable",
    "fallback_mode",
    "small_object_warning",
    "question",
    "verifier_model",
    "score_type",
    "yes_probability",
    "no_probability",
    "relation_support_score",
    "decision_confidence",
    "binary_decision",
    "pass1_evidence",
    "pass1_evidence_clean",
    "pass1_output_path",
    "pass1_output_length",
    "pass1_truncated",
    "pass1_truncation_side",
    "group_subject",
    "n_instances",
    "instance_yes_probabilities",
    "group_mean_yes_probability",
    "threshold_used",
    "fraction_above_threshold",
    "calibration_status",
    "aggregation_method",
    "union_mask_used",
    "stage06_subject_identity_verdict",
    "stage06_object_identity_verdict",
    "stage06_entity_identity_gate_passed",
    "stage06_subject_presence_verdict",
    "stage06_object_presence_verdict",
    "stage06_distinct_instances_verdict",
    "stage06_full_image_fallback_gate_passed",
    "stage06_upstream_no_distinct_pair",
]


def read_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_no}: {exc}") from exc


def write_jsonl(records: Sequence[Dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def normalize_label(text: Any) -> str:
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s_-]", " ", text)
    return " ".join(text.replace("_", " ").split())


def relation_debug_dir_from_record(record: Dict[str, Any]) -> Path:
    explicit = record.get("stage06_debug_dir")
    if explicit:
        return Path(str(explicit))
    pass1_path = record.get("pass1_output_path")
    if pass1_path:
        return Path(pass1_path).parent
    crop_path = record.get("crop_path")
    if crop_path:
        return Path(crop_path).parent
    raise ValueError(f"Cannot infer debug directory for {record.get('relation_id')}")


def make_pass1_prompt(record: Dict[str, Any]) -> str:
    """Compatibility wrapper.

    The verifier uses the open-vocabulary exact-relation prompt below.
    Keep this function generic so no old hardcoded possessive/action wording
    can accidentally be reused.
    """
    if str(record.get("verification_mode") or OUTLINED_MODE) in FULL_IMAGE_FALLBACK_MODES:
        return make_full_image_fallback_pass1_prompt(record)
    return make_directional_pass1_prompt(record)


def make_pass2_user_prompt(record: Dict[str, Any]) -> str:
    """Compatibility wrapper for the open-vocabulary exact-relation prompt."""
    if str(record.get("verification_mode") or OUTLINED_MODE) in FULL_IMAGE_FALLBACK_MODES:
        return make_full_image_fallback_pass2_user_prompt(record)
    return make_directional_pass2_user_prompt(record)


def make_messages(prompt: str) -> List[Dict[str, Any]]:
    return [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": prompt},
            ],
        }
    ]


def make_pass2_messages(user_prompt: str, truncated_evidence: str) -> List[Dict[str, Any]]:
    # Final answer is deliberately in the assistant turn. add_generation_prompt=False
    # is used later so the final prefix ends at this assistant content.
    return [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": user_prompt},
            ],
        },
        {
            "role": "assistant",
            "content": [
                {
                    "type": "text",
                    "text": (
                        "Prior visual evidence:\n"
                        f"{truncated_evidence}\n\n"
                        "Final answer:"
                    ),
                }
            ],
        },
    ]


def processor_chat_text(processor: Any, messages: List[Dict[str, Any]], add_generation_prompt: bool) -> str:
    return processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=add_generation_prompt,
    )


def first_model_device(model: torch.nn.Module) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def move_inputs_to_device(inputs: Any, device: torch.device) -> Any:
    if hasattr(inputs, "to"):
        return inputs.to(device)
    if isinstance(inputs, dict):
        return {k: (v.to(device) if hasattr(v, "to") else v) for k, v in inputs.items()}
    return inputs


def decode_ids(tokenizer: Any, ids: torch.Tensor, skip_special_tokens: bool) -> str:
    ids_list = ids.detach().cpu().tolist()
    return tokenizer.decode(ids_list, skip_special_tokens=skip_special_tokens)


def prepare_pass1_evidence_for_prefix(text: str) -> Tuple[str, bool]:
    """Remove any generated final YES/NO answer from Pass 1 before Pass 2.

    pass1_output.txt still stores the raw model output. This cleaned evidence is
    only the assistant-history text inserted before the controlled Pass-2
    "Final answer:" prefix.

    Important: remove from the first generated "Final answer:" marker onward,
    not only if it appears as the exact final suffix. Some Qwen outputs append
    special tokens or extra text after the generated final answer.
    """
    original = text
    cleaned = text.rstrip()

    # Remove generated final-answer block anywhere in the Pass-1 evidence.
    # Pass 2 is the only place where "Final answer:" is allowed.
    m = re.search(
        r"(?is)(?:^|\n)\s*Final\s+answer\s*:\s*(?:YES|NO|Yes|No|yes|no)?\b.*$",
        cleaned,
    )
    if m:
        cleaned = cleaned[:m.start()].rstrip()

    # Defensive cleanup of common chat/template endings.
    cleaned = re.sub(r"(?is)(?:\n|\s)*<\|im_end\|>\s*$", "", cleaned).rstrip()
    cleaned = re.sub(r"(?is)(?:\n|\s)*<\|endoftext\|>\s*$", "", cleaned).rstrip()

    return cleaned, cleaned != original.rstrip()



def truncate_ids_left_keep_last(ids: torch.Tensor, max_tokens: int) -> Tuple[torch.Tensor, bool]:
    if ids.numel() <= max_tokens:
        return ids, False
    return ids[-max_tokens:], True


def logsumexp_for_ids(logits: torch.Tensor, token_ids: Sequence[int]) -> torch.Tensor:
    if not token_ids:
        raise ValueError("Token ID list is empty. Hardcode YES_TOKEN_IDS and NO_TOKEN_IDS first.")
    idx = torch.tensor(list(token_ids), dtype=torch.long, device=logits.device)
    return torch.logsumexp(logits.index_select(0, idx), dim=0)


def yes_no_probability(final_logits: torch.Tensor, yes_token_ids: Sequence[int], no_token_ids: Sequence[int]) -> Tuple[float, float, float, float]:
    logits = final_logits.float()
    yes_mass = logsumexp_for_ids(logits, yes_token_ids)
    no_mass = logsumexp_for_ids(logits, no_token_ids)
    two = torch.stack([yes_mass, no_mass], dim=0)
    probs = torch.softmax(two, dim=0)
    yes_p = float(probs[0].detach().cpu().item())
    no_p = float(probs[1].detach().cpu().item())
    return yes_p, no_p, float(yes_mass.detach().cpu().item()), float(no_mass.detach().cpu().item())


def strict_binary_decision(
    yes_probability: float,
    no_probability: float,
) -> str:
    """Return YES only when P(YES) is strictly greater than P(NO)."""
    return "YES" if yes_probability > no_probability else "NO"


def ordered_schema_record(values: Dict[str, Any]) -> Dict[str, Any]:
    # Keep the old schema order, but do not drop experiment metadata such as
    # source_pair_index, same_words_pair_index, selected_variant, etc.
    # Missing legacy keys are filled with None to make paired experiments robust.
    out = {k: values.get(k) for k in SCHEMA_KEYS}

    for k, v in values.items():
        if k not in out:
            out[k] = v

    return out


def update_metadata_json(debug_dir: Path, update: Dict[str, Any]) -> None:
    meta_path = debug_dir / "metadata.json"
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            meta = {}
    else:
        meta = {}
    meta["relcf_19"] = update
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_debug_files(
    debug_dir: Path,
    pass1_prompt: str,
    pass1_output_raw: str,
    pass2_prefix_text: str,
    verifier_score: Dict[str, Any],
) -> Dict[str, str]:
    debug_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "prompt_pass1": debug_dir / "prompt_pass1.txt",
        "pass1_output": debug_dir / "pass1_output.txt",
        "pass2_prefix": debug_dir / "pass2_prefix.txt",
        "verifier_score": debug_dir / "verifier_score.json",
    }
    paths["prompt_pass1"].write_text(pass1_prompt, encoding="utf-8")
    paths["pass1_output"].write_text(pass1_output_raw, encoding="utf-8")
    paths["pass2_prefix"].write_text(pass2_prefix_text, encoding="utf-8")
    paths["verifier_score"].write_text(json.dumps(verifier_score, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {k: str(v) for k, v in paths.items()}


def load_model_and_processor(model_name: str) -> Tuple[Any, Any]:
    processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)

    dtype_name = os.environ.get("HIFI_QWEN3_DTYPE", "float16").lower()
    torch_dtype = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }.get(dtype_name, torch.float16)

    kwargs = {
        "device_map": os.environ.get("HIFI_QWEN3_DEVICE_MAP", "auto"),
        "attn_implementation": os.environ.get("HIFI_QWEN3_ATTN_IMPL", "eager"),
        "torch_dtype": torch_dtype,
        "trust_remote_code": True,
    }

    model_cls = Qwen3VLForConditionalGeneration
    if model_cls is not None:
        try:
            model = model_cls.from_pretrained(model_name, **kwargs)
            model.eval()
            return model, processor
        except TypeError:
            kwargs_alt = dict(kwargs)
            kwargs_alt["dtype"] = kwargs_alt.pop("torch_dtype")
            model = model_cls.from_pretrained(model_name, **kwargs_alt)
            model.eval()
            return model, processor

    if AutoModelForImageTextToText is None:
        raise RuntimeError("Neither Qwen3VLForConditionalGeneration nor AutoModelForImageTextToText is available.")

    try:
        model = AutoModelForImageTextToText.from_pretrained(model_name, **kwargs)
    except TypeError:
        kwargs_alt = dict(kwargs)
        kwargs_alt["dtype"] = kwargs_alt.pop("torch_dtype")
        model = AutoModelForImageTextToText.from_pretrained(model_name, **kwargs_alt)
    model.eval()
    return model, processor


def audit_token_ids(model_name: str) -> None:
    processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
    tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor

    yes_candidates = ["YES", " Yes", " yes", "Yes", "yes", " YES"]
    no_candidates = ["NO", " No", " no", "No", "no", " NO"]

    def audit(cands: Sequence[str]) -> List[Dict[str, Any]]:
        rows = []
        for text in cands:
            ids = tokenizer.encode(text, add_special_tokens=False)
            rows.append({"text": text, "ids": ids, "n_tokens": len(ids), "single_token": len(ids) == 1})
        return rows

    yes_rows = audit(yes_candidates)
    no_rows = audit(no_candidates)
    yes_ids = sorted({row["ids"][0] for row in yes_rows if row["single_token"]})
    no_ids = sorted({row["ids"][0] for row in no_rows if row["single_token"]})

    print("YES audit:")
    print(json.dumps(yes_rows, indent=2, ensure_ascii=False))
    print("NO audit:")
    print(json.dumps(no_rows, indent=2, ensure_ascii=False))
    print("\nPaste these integer lists into the script constants only after manual review:")
    print(f"YES_TOKEN_IDS = {yes_ids}")
    print(f"NO_TOKEN_IDS = {no_ids}")


def relation_specific_direction_rule(record: Dict[str, Any]) -> str:
    """Prompt-only diagnostic: assign the hierarchy to the exact quoted relation."""
    return """
Use a generic open-vocabulary visual-evidence hierarchy.
Do not use a fixed closed list of relation types.

First infer the minimal visual condition required by the exact quoted relation phrase in ordinary visual language.
The required condition may involve one or more generic evidence dimensions:
contact, support, containment, attachment, manual control, body-object configuration,
relative position, proximity, gaze/body direction, co-participation, or shared activity.

For container/content or holder/content meanings, interpret containment according to the visible object type.
Closed containers may require enclosure, but open containers and serving/support objects such as bowls, pots,
cups, plates, platters, trays, baskets, or similar holders can visually contain an item when the item is
inside, resting within, placed on the functional holding surface, or arranged as part of the contents.
Do not require closed physical enclosure for open containers or serving surfaces.

Do not impose a stronger condition than the exact quoted relation actually requires.
For example:
- Do not require visible motion when a still image can show the exact relation through a canonical configuration.
- Do not require every finger or exact contact point when the full body-object configuration strongly establishes the exact relation.
- Do not require physical touch for broad interaction or co-activity relations when directed posture, gesture, gaze, or coordinated activity establishes that exact relation.
- Do not reject support/contact relations only because a fine point is hidden, if visible posture and alignment establish that exact relation.

However, do not accept the relation from scene plausibility alone.
The outlined roles must match exactly: red-outlined SUBJECT -> blue-outlined OBJECT.
If the relation is true only for another subject, another object, or the inverse direction, assign LEVEL_0.

MANDATORY ENTITY-IDENTITY GATE:
Before evaluating the exact relation, first verify the two outlined identities independently.
- Judge only the red-outlined subject instance.
- Judge only the blue-outlined object instance.
- Do not substitute another similar entity elsewhere in the image.
- Do not use scene or caption plausibility to repair a wrong outlined identity.
- Evaluate subject and object independently.
- MATCHED means the outlined instance clearly or strongly matches the stated entity/category/role.
- NOT_MATCHED means the outlined instance is a different entity/category/role.
- UNCERTAIN means the outlined instance is too ambiguous, hidden, incomplete, or unclear to establish the stated identity.

Entity-identity mapping:
- If either identity is NOT_MATCHED, exact relation evidence level must be LEVEL_0, status must be CONTRADICTED, and the final decision must be NO. NOT_MATCHED takes precedence if the other identity is UNCERTAIN.
- If neither identity is NOT_MATCHED but either identity is UNCERTAIN, exact relation evidence level must be LEVEL_1 or LEVEL_2, status must be NOT_CONFIRMED, and the final decision must be NO. LEVEL_3 or LEVEL_4 is prohibited.
- YES is permitted only if the subject identity is MATCHED, the object identity is MATCHED, the exact relation evidence level is LEVEL_3 or LEVEL_4, and the exact relation status is CONFIRMED.
- When both identities are MATCHED, the exact-relation hierarchy below remains applicable.

CRITICAL SCOPE RULE:
Assign the evidence level only to the exact quoted relation, never to a component, prerequisite, broader relation, or visually similar relation.
Holding, touching, proximity, gaze, manual control, active engagement, or another component may be evidence,
but it must not itself receive LEVEL_3 or LEVEL_4 unless it establishes the exact quoted relation.
If a component relation is strong but the exact quoted relation remains merely possible or ambiguous,
assign the exact quoted relation LEVEL_2, not LEVEL_3.

Evaluate only the exact quoted relation using this hierarchy:

LEVEL_4 DIRECT:
The exact quoted relation is directly visible through clear contact, containment, open-container holding,
support, attachment, manipulation, or another unambiguous configuration that directly establishes it.

LEVEL_3 STRONG_CONFIGURATION:
The exact quoted relation itself is strongly established by canonical posture, alignment, placement,
co-participation, directed gesture/gaze/body orientation, or object-use configuration,
even if a fine contact point is hidden or occluded.

LEVEL_2 WEAK_AMBIGUOUS:
The exact quoted relation is only suggested. A component or related relation may be visible,
but the exact quoted relation is not established.

LEVEL_1 NONE:
The subject and object are visible, but no meaningful visual evidence supports the exact quoted relation.

LEVEL_0 CONTRADICTED:
The image contradicts the exact quoted relation, an outlined identity or role is wrong,
the direction is wrong, or the relation holds only for a different pair.

The level/status mapping is mandatory:
- LEVEL_4 or LEVEL_3 -> CONFIRMED
- LEVEL_2 or LEVEL_1 -> NOT_CONFIRMED
- LEVEL_0 -> CONTRADICTED

In the prose, distinguish component evidence from evidence for the exact quoted relation.
At the end, emit exactly one machine-readable level line and exactly one machine-readable status line.
""".strip()



def make_directional_question(record: Dict[str, Any]) -> str:
    subject = record.get("subject")
    obj = record.get("object")
    relation = record.get("relation")
    rule = relation_specific_direction_rule(record)

    return (
        f"Does the red-outlined SUBJECT ({subject}) satisfy exactly this relation with the blue-outlined OBJECT ({obj}): '{relation}'?\n"
        "First verify that the red outline is the stated SUBJECT and the blue outline is the stated OBJECT. "
        "Only then evaluate the exact directed relation.\n"
        f"{rule}\n"
        "Important: the answer must be NO for visually similar relations, implied relations, or better-but-different captions. "
        "Judge only the exact quoted relation and only the outlined SUBJECT -> OBJECT pair. "
        "Never substitute another similar instance elsewhere in the image."
    )


def make_directional_pass1_prompt(record: Dict[str, Any]) -> str:
    return (
        "Inspect the image carefully and write concise visual evidence only. "
        "Do not write a final YES/NO answer.\n\n"
        + make_directional_question(record)
        + "\n\n"
        "Analyze only the exact quoted relation for the outlined SUBJECT -> OBJECT pair.\n"
        "In your evidence, explicitly state:\n"
        "1. Whether the red-outlined instance matches the stated SUBJECT identity/category/role.\n"
        "2. Whether the blue-outlined instance matches the stated OBJECT identity/category/role.\n"
        "3. Which observations are merely component or related evidence.\n"
        "4. What exact evidence confirms, fails to confirm, or contradicts the exact quoted relation.\n"
        "5. One hierarchy level assigned only to the exact quoted relation after the identity gate.\n\n"
        "Identity-gate rules:\n"
        "- Judge only the red-outlined subject instance and only the blue-outlined object instance.\n"
        "- Do not substitute another similar entity elsewhere in the image.\n"
        "- Do not use scene or caption plausibility to repair a wrong outlined identity.\n"
        "- Evaluate subject and object independently before relation evaluation.\n"
        "- MATCHED means the outlined instance clearly or strongly matches the stated entity/category/role.\n"
        "- NOT_MATCHED means the outlined instance is a different entity/category/role.\n"
        "- UNCERTAIN means the outlined instance is too ambiguous, hidden, incomplete, or unclear to establish the stated identity.\n\n"
        "Never assign LEVEL_3 or LEVEL_4 merely because holding, touching, proximity, "
        "manual control, engagement, or another component relation is strong. "
        "If the component is strong but the exact relation remains ambiguous, use LEVEL_2.\n\n"
        "End with exactly these four lines, replacing each bracket with one allowed value:\n"
        "Subject identity verdict: [MATCHED|NOT_MATCHED|UNCERTAIN]\n"
        "Object identity verdict: [MATCHED|NOT_MATCHED|UNCERTAIN]\n"
        "Exact relation evidence level: [LEVEL_0|LEVEL_1|LEVEL_2|LEVEL_3|LEVEL_4]\n"
        "Exact relation status: [CONFIRMED|NOT_CONFIRMED|CONTRADICTED]\n\n"
        "Use exactly one value on each line. Do not repeat either machine-readable field elsewhere.\n"
        "If either identity is NOT_MATCHED, use LEVEL_0 and CONTRADICTED.\n"
        "If either identity is UNCERTAIN and neither is NOT_MATCHED, use LEVEL_1 or LEVEL_2 and NOT_CONFIRMED.\n"
        "The mandatory mapping is LEVEL_4/LEVEL_3=CONFIRMED, "
        "LEVEL_2/LEVEL_1=NOT_CONFIRMED, LEVEL_0=CONTRADICTED.\n"
        "Do not include the phrase 'Final answer:' in this evidence."
    )



def make_directional_pass2_user_prompt(record: Dict[str, Any]) -> str:
    return (
        "Use the image and the prior visual evidence to answer the verification question.\n"
        "Answer with exactly one token: YES or NO.\n"
        "Do not explain after the final answer.\n\n"
        "The hierarchy must apply only to the exact quoted relation, not to a component, prerequisite, "
        "broader relation, or visually similar relation.\n"
        "First re-check both identity verdicts from the image and prior evidence:\n"
        "- Subject identity must be MATCHED for YES.\n"
        "- Object identity must be MATCHED for YES.\n"
        "- If either identity is NOT_MATCHED, answer NO.\n"
        "- If neither identity is NOT_MATCHED but either identity is UNCERTAIN, answer NO.\n"
        "- Do not substitute another similar instance elsewhere in the image.\n"
        "- Do not use scene or caption plausibility to repair a wrong outlined identity.\n"
        "Mandatory final mapping:\n"
        "YES = subject MATCHED, object MATCHED, and exact-relation LEVEL_3 or LEVEL_4 with status CONFIRMED.\n"
        "NO = exact-relation LEVEL_2 or LEVEL_1 with status NOT_CONFIRMED, "
        "or LEVEL_0 with status CONTRADICTED, or any subject/object identity verdict other than MATCHED.\n"
        "If prior evidence gives LEVEL_3/LEVEL_4 to a component such as holding, touching, proximity, "
        "manual control, or engagement while saying the exact relation is not confirmed, "
        "treat the exact relation as at most LEVEL_2 and answer NO.\n"
        "Re-check the image; do not blindly trust an inconsistent prior label.\n\n"
        "Verification question:\n"
        + make_directional_question(record)
    )


def make_full_image_fallback_question(record: Dict[str, Any]) -> str:
    subject = record.get("subject")
    obj = record.get("object")
    relation = record.get("relation")
    if str(record.get("verification_mode") or "") == VISUAL_USABILITY_FALLBACK_MODE:
        upstream_note = (
            "The ranked crops were too small for reliable visual verification. "
        )
    else:
        upstream_note = (
            "The upstream mask system found no trustworthy distinct "
            "subject-object mask pair. "
        )
    return (
        f"Does the visually identifiable SUBJECT ({subject}) satisfy exactly this directed relation "
        f"with the visually identifiable OBJECT ({obj}): '{relation}'?\n"
        + upstream_note
        + "This is not proof that the caption is false. Judge the image independently. "
        + "Do not assume absence merely because localization or crop selection failed."
    )


def make_full_image_fallback_pass1_prompt(record: Dict[str, Any]) -> str:
    return (
        "Inspect the entire original image carefully. There are no localization overlays. "
        "Do not write a final YES/NO answer.\n\n"
        + make_full_image_fallback_question(record)
        + "\n\n"
        "Required full-image fallback checks:\n"
        "1. Determine whether a visually identifiable subject exists.\n"
        "2. Determine whether a visually identifiable object exists.\n"
        "3. Determine whether they are two distinct semantic instances.\n"
        "4. Spatial overlap or containment does not make two entities identical when they are conceptually different, such as a person and a shirt.\n"
        "5. Only after those checks, judge the exact directed relation.\n"
        "Do not confirm a merely related, broader, reversed, or component relation. "
        "Do not use caption plausibility without visual evidence.\n\n"
        "Fallback mapping:\n"
        "- If subject presence or object presence is NOT_MATCHED, use LEVEL_0, CONTRADICTED, and final NO.\n"
        "- If both are MATCHED but instances are NOT_DISTINCT, use LEVEL_0, CONTRADICTED, and final NO.\n"
        "- If no contradiction exists but any presence or distinctness verdict is UNCERTAIN, use LEVEL_1 or LEVEL_2, NOT_CONFIRMED, and final NO.\n"
        "- YES is permitted only when subject presence is MATCHED, object presence is MATCHED, distinct instances verdict is DISTINCT, exact relation level is LEVEL_3 or LEVEL_4, and exact relation status is CONFIRMED.\n"
        "- When both entities are matched and distinct, preserve the existing exact-relation hierarchy; reversed direction or relation holding for another pair is LEVEL_0/CONTRADICTED, and weak or component-only evidence is LEVEL_1 or LEVEL_2/NOT_CONFIRMED.\n\n"
        "End with exactly these five lines, replacing each bracket with one allowed value:\n"
        "Subject presence verdict: [MATCHED|NOT_MATCHED|UNCERTAIN]\n"
        "Object presence verdict: [MATCHED|NOT_MATCHED|UNCERTAIN]\n"
        "Distinct instances verdict: [DISTINCT|NOT_DISTINCT|UNCERTAIN]\n"
        "Exact relation evidence level: [LEVEL_0|LEVEL_1|LEVEL_2|LEVEL_3|LEVEL_4]\n"
        "Exact relation status: [CONFIRMED|NOT_CONFIRMED|CONTRADICTED]\n\n"
        "Use exactly one value on each line. Do not repeat any machine-readable field elsewhere. "
        "Do not include the phrase 'Final answer:' in this evidence."
    )


def make_full_image_fallback_pass2_user_prompt(record: Dict[str, Any]) -> str:
    return (
        "Use the full image and the prior visual evidence to answer with exactly one token: YES or NO.\n"
        "The absence of a reliable outlined crop is not proof that the caption is false. "
        "Judge the image independently.\n\n"
        "YES is permitted only if all are true: subject presence MATCHED, object presence MATCHED, distinct instances DISTINCT, exact relation LEVEL_3 or LEVEL_4, and exact relation status CONFIRMED.\n"
        "Answer NO if either entity is NOT_MATCHED, if the entities are NOT_DISTINCT, if any required presence/distinctness verdict is UNCERTAIN, if the level is LEVEL_0/LEVEL_1/LEVEL_2, if status is NOT_CONFIRMED or CONTRADICTED, if direction is reversed, if the relation holds only for another pair, or if evidence is weak/component-only.\n"
        "Do not use caption plausibility without visual evidence.\n\n"
        "Verification question:\n"
        + make_full_image_fallback_question(record)
    )



def replace_first_text_content(messages: List[Dict[str, Any]], new_text: str) -> List[Dict[str, Any]]:
    """Preserve the existing image message structure, replacing only the user text."""
    import copy
    out = copy.deepcopy(messages)

    for msg in out:
        content = msg.get("content")
        if isinstance(content, list):
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    item["text"] = new_text
                    return out
        elif isinstance(content, str):
            msg["content"] = new_text
            return out

    raise ValueError("Could not find a text content item to replace in messages.")


def force_pass2_prefix_ends_at_final_answer(text: str) -> Tuple[str, str, bool]:
    """Force Pass-2 prefix to end exactly after assistant-side 'Final answer:'.

    Qwen chat templates may append an assistant end marker even with
    add_generation_prompt=False. For logit scoring, logits[0, -1, :] must be
    conditioned on the final colon in 'Final answer:', not on <|im_end|>.
    """
    marker = "Final answer:"
    pos = text.rfind(marker)
    if pos < 0:
        raise ValueError("Pass-2 chat template text does not contain 'Final answer:'")

    keep_until = pos + len(marker)
    stripped_suffix = text[keep_until:]
    forced = text[:keep_until]
    changed = stripped_suffix != ""
    return forced, stripped_suffix, changed


def process_record(
    record: Dict[str, Any],
    model: Any,
    processor: Any,
    model_name: str,
    yes_token_ids: Sequence[int],
    no_token_ids: Sequence[int],
    max_pass1_new_tokens: int,
    max_pass1_history_tokens: int,
) -> Dict[str, Any]:
    out = dict(record)
    family = normalize_label(record.get("relation_family", ""))
    debug_dir = relation_debug_dir_from_record(record)

    if family not in {"semantic", "spatial", "possessive"}:
        out["verifier_model"] = None
        out["score_type"] = None
        out["yes_probability"] = None
        out["no_probability"] = None
        out["relation_support_score"] = None
        out["decision_confidence"] = None
        out["binary_decision"] = None
        out["pass1_evidence"] = None
        out["pass1_evidence_clean"] = None
        out["pass1_output_length"] = None
        out["pass1_truncated"] = None
        out["pass1_truncation_side"] = None
        verifier_score = {
            "stage": "relcf_19",
            "skipped": True,
            "skip_reason": "unsupported_relation_family",
            "relation_family": record.get("relation_family"),
        }
        write_debug_files(debug_dir, "", "", "", verifier_score)
        update_metadata_json(debug_dir, verifier_score)
        return ordered_schema_record(out)

    crop_path = Path(str(record.get("crop_path", "")))
    if not crop_path.exists():
        raise FileNotFoundError(f"crop_path does not exist for {record.get('relation_id')}: {crop_path}")

    crop_image = Image.open(crop_path).convert("RGB")
    tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor
    model_device = first_model_device(model)

    # ------------------------
    # Pass 1: generate evidence
    # ------------------------
    # Use the exact-relation Pass-1 prompt.
    # Do not use the older broad prompt, because it can treat similar/implied relations as evidence.
    verification_mode = str(record.get("verification_mode") or OUTLINED_MODE)
    pass1_prompt = make_pass1_prompt(record)
    pass1_messages = make_messages(pass1_prompt)
    pass1_text = processor_chat_text(processor, pass1_messages, add_generation_prompt=True)
    pass1_inputs = processor(text=pass1_text, images=[crop_image], return_tensors="pt")
    pass1_inputs = move_inputs_to_device(pass1_inputs, model_device)

    with torch.no_grad():
        generated = model.generate(
            **pass1_inputs,
            max_new_tokens=max_pass1_new_tokens,
            do_sample=False,
            use_cache=True,
        )

    input_len = int(pass1_inputs["input_ids"].shape[-1])
    pass1_ids = generated[0][input_len:]
    pass1_output_raw = decode_ids(tokenizer, pass1_ids, skip_special_tokens=False)

    # Keep the raw output in pass1_output.txt, but do not let a generated
    # "Final answer: YES/NO" contaminate Pass-2 scoring.
    pass1_prefix_source_text, pass1_final_answer_removed = prepare_pass1_evidence_for_prefix(pass1_output_raw)
    pass1_prefix_source_ids = torch.tensor(
        tokenizer.encode(pass1_prefix_source_text, add_special_tokens=False),
        dtype=torch.long,
    )

    pass1_ids_trunc, pass1_truncated = truncate_ids_left_keep_last(pass1_prefix_source_ids, max_pass1_history_tokens)

    # Critical: keep special tokens such as <think> and </think> when reconstructing
    # Pass-2 conversation history. Only generated final-answer/EOM tail was stripped.
    pass1_truncated_text = decode_ids(tokenizer, pass1_ids_trunc, skip_special_tokens=False)
    pass1_truncated_clean = decode_ids(tokenizer, pass1_ids_trunc, skip_special_tokens=True)

    # ------------------------
    # Pass 2: direct forward over final prefix, no generate()
    # ------------------------
    pass2_user_prompt = make_pass2_user_prompt(record)
    pass2_messages = make_pass2_messages(pass2_user_prompt, pass1_truncated_text)
    pass2_prefix_text_raw = processor_chat_text(processor, pass2_messages, add_generation_prompt=False)
    pass2_prefix_text, pass2_template_suffix_removed, pass2_prefix_forced = force_pass2_prefix_ends_at_final_answer(
        pass2_prefix_text_raw
    )

    # Critical: rebuild final_prefix_inputs from full pass-2 chat-template text,
    # clipped only after the assistant-side 'Final answer:' prefix so logits[0, -1, :]
    # corresponds to the next YES/NO token.
    # Do not reuse pass-1 inputs. Do not use padding=True for this single item.
    final_prefix_inputs = processor(text=pass2_prefix_text, images=[crop_image], return_tensors="pt")
    final_prefix_inputs = move_inputs_to_device(final_prefix_inputs, model_device)

    with torch.no_grad():
        final_outputs = model(**final_prefix_inputs)
        final_logits = final_outputs.logits[0, -1, :]

    yes_p, no_p, yes_logit_mass, no_logit_mass = yes_no_probability(final_logits, yes_token_ids, no_token_ids)
    binary = strict_binary_decision(yes_p, no_p)
    decision_conf = max(yes_p, no_p)

    verifier_score = {
        "stage": "relcf_19",
        "skipped": False,
        "model": model_name,
        "score_type": SCORE_TYPE,
        "yes_token_ids": list(yes_token_ids),
        "no_token_ids": list(no_token_ids),
        "yes_probability": yes_p,
        "no_probability": no_p,
        "yes_logit_mass": yes_logit_mass,
        "no_logit_mass": no_logit_mass,
        "relation_support_score": yes_p,
        "decision_confidence": decision_conf,
        "binary_decision": binary,
        "pass1_output_length_tokens": int(pass1_ids.numel()),
        "pass1_evidence_prefix_length_tokens": int(pass1_ids_trunc.numel()),
        "pass1_final_answer_removed_from_prefix": bool(pass1_final_answer_removed),
        "pass1_truncated": bool(pass1_truncated),
        "pass1_truncation_side": PASS1_TRUNCATION_SIDE,
        "pass2_prefix_forced_to_final_answer": bool(pass2_prefix_forced),
        "pass2_template_suffix_removed_repr": repr(pass2_template_suffix_removed[-80:]),
        "pass2_prefix_final_answer_count": int(pass2_prefix_text.count("Final answer:")),
        "pass2_prefix_endswith_final_answer": bool(pass2_prefix_text.rstrip().endswith("Final answer:")),
        "crop_path": str(crop_path),
        "verification_mode": verification_mode,
        "relation_id": record.get("relation_id"),
        "relation_family": record.get("relation_family"),
        "score_reliable": record.get("score_reliable"),
    }

    debug_paths = write_debug_files(
        debug_dir=debug_dir,
        pass1_prompt=pass1_prompt,
        pass1_output_raw=pass1_output_raw,
        pass2_prefix_text=pass2_prefix_text,
        verifier_score=verifier_score,
    )
    update_metadata_json(debug_dir, {**verifier_score, "debug_paths": debug_paths})

    out["question"] = pass2_user_prompt
    out["verifier_model"] = model_name
    out["score_type"] = SCORE_TYPE
    out["yes_probability"] = yes_p
    out["no_probability"] = no_p
    out["relation_support_score"] = yes_p
    out["decision_confidence"] = decision_conf
    out["binary_decision"] = binary
    out["verification_mode"] = verification_mode
    out["stage06_upstream_no_distinct_pair"] = (
        verification_mode == FULL_IMAGE_FALLBACK_MODE
    )
    out["stage06_visual_usability_fallback"] = (
        verification_mode == VISUAL_USABILITY_FALLBACK_MODE
    )
    if verification_mode in FULL_IMAGE_FALLBACK_MODES:
        out["stage06_subject_identity_verdict"] = None
        out["stage06_object_identity_verdict"] = None
        out["stage06_entity_identity_gate_passed"] = False
    else:
        out["stage06_subject_presence_verdict"] = None
        out["stage06_object_presence_verdict"] = None
        out["stage06_distinct_instances_verdict"] = None
        out["stage06_full_image_fallback_gate_passed"] = False
    # pass1_evidence is the actual possibly-truncated evidence inserted into Pass 2.
    # Full raw Pass-1 output is stored in pass1_output.txt.
    out["pass1_evidence"] = pass1_truncated_text
    out["pass1_evidence_clean"] = pass1_truncated_clean
    out["pass1_output_path"] = str(debug_dir / "pass1_output.txt")
    out["pass1_output_length"] = int(pass1_ids.numel())
    out["pass1_truncated"] = bool(pass1_truncated)
    out["pass1_truncation_side"] = PASS1_TRUNCATION_SIDE

    # Preserve relcf_18 calibration/reliability fields. relcf_20 calibrates later.
    if out.get("calibration_status") is None:
        out["calibration_status"] = "not_calibrated"

    return ordered_schema_record(out)



def relation_group_id(record: Dict[str, Any]) -> str:
    for key in (
        "stage06_relation_group_id",
        "pipeline_item_id",
        "source_dataset_relation_id",
        "source_relation_id",
        "dataset_relation_id",
    ):
        value = record.get(key)
        if value is not None and str(value).strip():
            return str(value)
    value = record.get("relation_id")
    if value is not None:
        text = str(value)
        if (
            "__rank_" not in text
            and FULL_IMAGE_FALLBACK_SUFFIX not in text
            and VISUAL_USABILITY_FALLBACK_SUFFIX not in text
        ):
            return text
    uid = str(record.get("candidate_uid") or record.get("relation_id") or "")
    if "__rank_" in uid:
        return uid.split("__rank_", 1)[0]
    if FULL_IMAGE_FALLBACK_SUFFIX in uid:
        return uid.split(FULL_IMAGE_FALLBACK_SUFFIX, 1)[0]
    if VISUAL_USABILITY_FALLBACK_SUFFIX in uid:
        return uid.split(VISUAL_USABILITY_FALLBACK_SUFFIX, 1)[0]
    raise ValueError(f"Cannot infer Stage 06 relation group for {uid!r}")


def candidate_rank(record: Dict[str, Any]) -> int:
    for key in ("candidate_rank", "pair_rank", "rank"):
        value = record.get(key)
        if value not in (None, ""):
            rank = int(value)
            if rank < 0:
                raise ValueError(f"Negative candidate rank for {record.get('candidate_uid')}")
            return rank
    if str(record.get("verification_mode") or "") in FULL_IMAGE_FALLBACK_MODES:
        return 0
    uid = str(record.get("candidate_uid") or record.get("relation_id") or "")
    match = re.search(r"__rank_(\d+)", uid)
    if match:
        return int(match.group(1))
    raise ValueError(f"Cannot infer Stage 06 candidate rank for {uid!r}")


def group_records_in_rank_order(
    records: Sequence[Dict[str, Any]],
    max_candidates_per_relation: int,
) -> List[Tuple[str, List[Dict[str, Any]]]]:
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    order: List[str] = []
    seen_ids: set[str] = set()
    for record in records:
        uid = str(record.get("candidate_uid") or record.get("relation_id") or "")
        if not uid:
            raise ValueError("Stage 06 record has no candidate identity")
        if uid in seen_ids:
            raise ValueError(f"Duplicate Stage 06 candidate identity: {uid}")
        seen_ids.add(uid)
        group_id = relation_group_id(record)
        if group_id not in grouped:
            grouped[group_id] = []
            order.append(group_id)
        grouped[group_id].append(record)

    result: List[Tuple[str, List[Dict[str, Any]]]] = []
    for group_id in order:
        rows = sorted(
            grouped[group_id],
            key=lambda row: (
                candidate_rank(row),
                str(row.get("candidate_uid") or row.get("relation_id") or ""),
            ),
        )
        if len(rows) > max_candidates_per_relation:
            raise ValueError(
                f"Relation {group_id} has {len(rows)} Stage 06 rows; "
                f"maximum is {max_candidates_per_relation}"
            )
        ranks = [candidate_rank(row) for row in rows]
        if len(ranks) != len(set(ranks)):
            raise ValueError(f"Duplicate candidate ranks for relation {group_id}: {ranks}")
        result.append((group_id, rows))
    return result

def main() -> None:
    parser = argparse.ArgumentParser(description="Run relcf_19 two-pass Qwen3-VL relation verifier.")
    parser.add_argument("--input_jsonl", help="Input JSONL from relcf_18.")
    parser.add_argument("--output_jsonl", help="Output JSONL with verifier fields filled.")
    parser.add_argument("--model_name", default=MODEL_NAME_DEFAULT)
    parser.add_argument("--max_pass1_new_tokens", type=int, default=768)
    parser.add_argument("--max_pass1_history_tokens", type=int, default=768)
    parser.add_argument("--max_candidates_per_relation", type=int, default=10)
    parser.add_argument("--stop_after_yes", type=int, default=5)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--audit_token_ids_only", action="store_true", help="Audit tokenizer YES/NO single-token IDs and exit.")
    args = parser.parse_args()

    if args.audit_token_ids_only:
        audit_token_ids(args.model_name)
        return

    if not args.input_jsonl or not args.output_jsonl:
        raise SystemExit("--input_jsonl and --output_jsonl are required unless --audit_token_ids_only is used.")
    if args.max_candidates_per_relation != 10:
        raise SystemExit(
            "Stage 06 max candidates per relation is locked to 10; "
            f"received {args.max_candidates_per_relation}"
        )
    if args.stop_after_yes != 5:
        raise SystemExit(
            "Stage 06 early-stop YES count is locked to 5; "
            f"received {args.stop_after_yes}"
        )

    if not YES_TOKEN_IDS or not NO_TOKEN_IDS:
        raise SystemExit(
            "YES_TOKEN_IDS and NO_TOKEN_IDS are empty. Run --audit_token_ids_only once, "
            "review the single-token IDs, hardcode them at the top of this script, then rerun."
        )

    rows = list(read_jsonl(Path(args.input_jsonl)))
    if args.limit is not None:
        rows = rows[: args.limit]
    relation_groups = group_records_in_rank_order(
        rows, args.max_candidates_per_relation
    )

    model, processor = load_model_and_processor(args.model_name)
    tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor
    output_path = Path(args.output_jsonl)
    out_rows: List[Dict[str, Any]] = []
    run_started = time.perf_counter()
    total_available = sum(len(group_rows) for _, group_rows in relation_groups)
    stopped_after_five = 0
    exhausted_before_five = 0
    zero_yes_relations = 0

    for relation_index, (group_id, group_rows) in enumerate(relation_groups, start=1):
        yes_count = 0
        relation_results: List[Dict[str, Any]] = []
        relation_started = time.perf_counter()
        stop_reason = "top10_exhausted_before_five_yes"

        for position, row in enumerate(group_rows, start=1):
            rid = row.get("candidate_uid") or row.get("relation_id", f"row_{position}")
            fam = row.get("relation_family")
            item_started = time.perf_counter()
            _stage06_update_process_title(
                done=len(out_rows),
                total=total_available,
                elapsed_seconds=time.perf_counter() - run_started,
                extra=f"rel={relation_index}/{len(relation_groups)}",
            )
            print(
                f"[RTPT] Stage 06 core | relation {relation_index}/{len(relation_groups)} | "
                f"candidate {position}/{len(group_rows)} | {rid} | family={fam} | state=running",
                flush=True,
            )

            process_row = row
            if str(row.get("verification_mode") or "") == VISUAL_USABILITY_FALLBACK_MODE:
                safe_uid = re.sub(r"[^A-Za-z0-9._-]+", "_", str(rid))
                process_row = dict(row)
                process_row["stage06_debug_dir"] = str(
                    output_path.parent / "visual_fallback_debug" / safe_uid
                )

            result = process_record(
                record=process_row,
                model=model,
                processor=processor,
                model_name=args.model_name,
                yes_token_ids=YES_TOKEN_IDS,
                no_token_ids=NO_TOKEN_IDS,
                max_pass1_new_tokens=args.max_pass1_new_tokens,
                max_pass1_history_tokens=args.max_pass1_history_tokens,
            )

            if str(result.get("binary_decision") or "").upper() == "YES":
                yes_count += 1

            item_elapsed = time.perf_counter() - item_started
            pass1_length = result.get("pass1_output_length")
            evidence_text = str(result.get("pass1_evidence") or "")
            retained_tokens = len(tokenizer.encode(evidence_text, add_special_tokens=False)) if evidence_text else 0
            raw_pass1 = ""
            pass1_path = result.get("pass1_output_path")
            if pass1_path and Path(str(pass1_path)).is_file():
                raw_pass1 = Path(str(pass1_path)).read_text(encoding="utf-8")
            generated_answer = bool(re.search(
                r"(?is)(?:^|\n)\s*Final\s+answer\s*:\s*(?:YES|NO|Yes|No|yes|no)?\b",
                raw_pass1,
            ))
            special_tail = bool(re.search(
                r"(?is)(?:<\|im_end\|>|<\|endoftext\|>)\s*$",
                raw_pass1.rstrip(),
            ))

            result["stage06_candidate_wall_clock_seconds"] = round(item_elapsed, 6)
            result["stage06_max_pass1_new_tokens"] = int(args.max_pass1_new_tokens)
            result["stage06_max_pass1_history_tokens"] = int(args.max_pass1_history_tokens)
            result["stage06_pass1_hit_generation_limit"] = bool(
                pass1_length is not None and int(pass1_length) >= int(args.max_pass1_new_tokens)
            )
            result["stage06_pass1_history_was_truncated"] = bool(result.get("pass1_truncated"))
            result["stage06_pass1_history_tokens_retained"] = int(retained_tokens)
            result["stage06_pass1_truncation_side"] = (
                f"left_keep_last_{args.max_pass1_history_tokens}"
                if result.get("pass1_truncated")
                else "none"
            )
            result["stage06_pass1_generated_final_answer_removed"] = generated_answer
            result["stage06_pass1_special_token_tail_removed"] = special_tail
            result["stage06_adaptive_policy_version"] = ADAPTIVE_POLICY_VERSION
            result["stage06_relation_group_id"] = group_id
            result["stage06_relation_order_index"] = relation_index - 1
            result["stage06_evaluation_position"] = position
            result["stage06_candidate_rank"] = candidate_rank(row)
            result["stage06_relation_available_count"] = len(group_rows)
            result["stage06_yes_count_after_candidate"] = yes_count
            relation_results.append(result)
            out_rows.append(result)
            write_jsonl(out_rows, output_path)

            total_elapsed = time.perf_counter() - run_started
            processed = len(out_rows)
            _stage06_update_process_title(
                done=processed,
                total=total_available,
                elapsed_seconds=total_elapsed,
                extra=f"yes={yes_count}/{args.stop_after_yes}",
            )
            average = total_elapsed / max(1, processed)
            remaining_upper_bound = average * max(0, total_available - processed)
            print(
                f"[RTPT] Stage 06 core | relation {relation_index}/{len(relation_groups)} | "
                f"candidate {position}/{len(group_rows)} | {rid} | "
                f"elapsed={total_elapsed:.1f}s | remaining_upper_bound~{remaining_upper_bound:.1f}s | "
                f"item={item_elapsed:.1f}s | decision={result.get('binary_decision')} | "
                f"yes_count={yes_count}/{args.stop_after_yes}",
                flush=True,
            )

            if yes_count >= args.stop_after_yes:
                stop_reason = "first_five_yes_reached"
                stopped_after_five += 1
                break

        if stop_reason != "first_five_yes_reached":
            exhausted_before_five += 1
        if yes_count == 0:
            zero_yes_relations += 1

        evaluated_count = len(relation_results)
        requests_saved = len(group_rows) - evaluated_count
        relation_elapsed = time.perf_counter() - relation_started
        for result in relation_results:
            result["stage06_relation_yes_count"] = yes_count
            result["stage06_relation_evaluated_count"] = evaluated_count
            result["stage06_relation_requests_saved"] = requests_saved
            result["stage06_relation_stop_reason"] = stop_reason
            result["stage06_relation_early_stopped"] = stop_reason == "first_five_yes_reached"
            result["stage06_relation_wall_clock_seconds"] = round(relation_elapsed, 6)
        write_jsonl(out_rows, output_path)
        print(
            f"[RTPT] Stage 06 core | relation {relation_index}/{len(relation_groups)} | "
            f"{group_id} | evaluated={evaluated_count}/{len(group_rows)} | "
            f"yes={yes_count} | stop={stop_reason}",
            flush=True,
        )

    total_seconds = time.perf_counter() - run_started
    core_summary = {
        "stage": "06_qwen_verifier_core",
        "decision_rule_version": DECISION_RULE_VERSION,
        "adaptive_policy_version": ADAPTIVE_POLICY_VERSION,
        "input_jsonl": str(Path(args.input_jsonl).resolve()),
        "output_jsonl": str(output_path.resolve()),
        "model_name": args.model_name,
        "max_pass1_new_tokens": int(args.max_pass1_new_tokens),
        "max_pass1_history_tokens": int(args.max_pass1_history_tokens),
        "max_candidates_per_relation": int(args.max_candidates_per_relation),
        "stop_after_yes": int(args.stop_after_yes),
        "yes_token_ids": list(YES_TOKEN_IDS),
        "no_token_ids": list(NO_TOKEN_IDS),
        "relation_count": len(relation_groups),
        "available_candidate_count": total_available,
        "evaluated_candidate_count": len(out_rows),
        "requests_saved_by_early_stop": total_available - len(out_rows),
        "relations_stopped_after_five_yes": stopped_after_five,
        "relations_exhausted_before_five_yes": exhausted_before_five,
        "relations_with_zero_yes": zero_yes_relations,
        "wall_clock_seconds": round(total_seconds, 6),
    }
    summary_path = output_path.with_suffix(output_path.suffix + ".core_summary.json")
    summary_path.write_text(json.dumps(core_summary, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(out_rows)} verifier records to {output_path}")
    print(f"Core summary: {summary_path}")


if __name__ == "__main__":
    main()
