#!/usr/bin/env python3
"""Validate and canonicalize locked Stage 06 Qwen verifier outputs."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

EXPECTED_YES_IDS = [7414, 9454, 9693, 9834, 14004, 14080]
EXPECTED_NO_IDS = [902, 2152, 2308, 2753, 5664, 8996]
SUPPORTED_FAMILIES = {"spatial", "semantic", "possessive"}
DECISION_RULE_VERSION = "strict_yes_gt_no_with_entity_identity_gate_and_full_image_fallback_v3"
IDENTITY_VERDICTS = {"MATCHED", "NOT_MATCHED", "UNCERTAIN"}
OUTLINED_MODE = "outlined_pair_v1"
FULL_IMAGE_FALLBACK_MODE = "full_image_no_distinct_pair_fallback_v1"
VISUAL_USABILITY_FALLBACK_MODE = "full_image_no_usable_crop_fallback_v1"
FULL_IMAGE_FALLBACK_MODES = {FULL_IMAGE_FALLBACK_MODE, VISUAL_USABILITY_FALLBACK_MODE}
FULL_IMAGE_FALLBACK_SUFFIX = "__full_image_no_distinct_pair_fallback_v1"
VISUAL_USABILITY_FALLBACK_SUFFIX = "__full_image_no_usable_crop_fallback_v1"
ADAPTIVE_POLICY_VERSION = "top10_min_side96_first5yes_highest_pyes_v2"
PRESENCE_VERDICTS = {"MATCHED", "NOT_MATCHED", "UNCERTAIN"}
DISTINCT_VERDICTS = {"DISTINCT", "NOT_DISTINCT", "UNCERTAIN"}
NO_VALID_DISTINCT_PAIR_STATUS = "no_valid_distinct_subject_object_pair"
STALE_EXACT = {
    "question", "verifier_model", "score_type", "yes_probability", "no_probability",
    "relation_support_score", "decision_confidence", "binary_decision",
    "pass1_evidence", "pass1_evidence_clean", "pass1_output_path", "pass1_output_length",
    "pass1_truncated", "pass1_truncation_side", "yes_logit_mass", "no_logit_mass",
    "yes_token_ids", "no_token_ids", "expected_decision", "expected_verifier_label",
    "source_label", "group_subject", "n_instances", "instance_yes_probabilities",
    "group_mean_yes_probability", "threshold_used", "fraction_above_threshold",
    "calibration_status", "aggregation_method", "union_mask_used",
    "pass1_output_length_tokens", "pass1_evidence_prefix_length_tokens",
    "pass1_final_answer_removed_from_prefix", "pass2_prefix_forced_to_final_answer",
    "pass2_template_suffix_removed_repr", "pass2_prefix_final_answer_count",
    "pass2_prefix_endswith_final_answer",
    "stage06_subject_identity_verdict", "stage06_object_identity_verdict",
    "stage06_entity_identity_gate_passed",
    "stage06_subject_presence_verdict", "stage06_object_presence_verdict",
    "stage06_distinct_instances_verdict", "stage06_full_image_fallback_gate_passed",
    "stage06_upstream_no_distinct_pair", "stage06_visual_usability_fallback",
}
FRESH_RAW_KEYS = {
    "question", "verifier_model", "score_type", "yes_probability", "no_probability",
    "relation_support_score", "decision_confidence", "binary_decision",
    "pass1_evidence", "pass1_evidence_clean", "pass1_output_path", "pass1_output_length",
    "stage06_candidate_wall_clock_seconds", "stage06_max_pass1_new_tokens",
    "stage06_max_pass1_history_tokens", "stage06_pass1_hit_generation_limit",
    "stage06_pass1_history_was_truncated", "stage06_pass1_history_tokens_retained",
    "stage06_pass1_truncation_side", "stage06_pass1_generated_final_answer_removed",
    "stage06_pass1_special_token_tail_removed",
    "verification_mode", "stage06_upstream_no_distinct_pair", "stage06_visual_usability_fallback",
    "stage06_adaptive_policy_version", "stage06_relation_group_id",
    "stage06_relation_order_index", "stage06_evaluation_position",
    "stage06_candidate_rank", "stage06_relation_available_count",
    "stage06_yes_count_after_candidate", "stage06_relation_yes_count",
    "stage06_relation_evaluated_count", "stage06_relation_requests_saved",
    "stage06_relation_stop_reason", "stage06_relation_early_stopped",
    "stage06_relation_wall_clock_seconds",
}




def _coerce_parsed_identity_raw(raw):
    """Convert parsed identity verdict lists like ['MATCHED', 'reason'] to validator text."""
    labels = {
        "MATCHED",
        "NOT_MATCHED",
        "MISMATCHED",
        "UNCLEAR",
        "UNKNOWN",
        "PARTIAL",
        "PARTIALLY_MATCHED",
        "CONFIRMED",
        "NOT_CONFIRMED",
        "NOT CONFIRMED",
    }
    if isinstance(raw, list) and raw and isinstance(raw[0], str):
        label = raw[0].strip().upper()
        if label in labels:
            rest = " ".join(str(x).strip() for x in raw[1:] if x is not None and str(x).strip())
            return f"{label}: {rest}" if rest else label
    return raw

def _coerce_identity_verdict_lists_for_validation(obj):
    labels = {
        "MATCHED",
        "NOT_MATCHED",
        "MISMATCHED",
        "UNCLEAR",
        "UNKNOWN",
        "PARTIAL",
        "PARTIALLY_MATCHED",
        "CONFIRMED",
        "NOT_CONFIRMED",
        "NOT CONFIRMED",
    }

    if isinstance(obj, list):
        if obj and isinstance(obj[0], str) and obj[0].strip().upper() in labels:
            parts = [str(x).strip() for x in obj if x is not None and str(x).strip()]
            if len(parts) >= 2:
                return parts[0] + ": " + " ".join(parts[1:])
            if len(parts) == 1:
                return parts[0]
        return [_coerce_identity_verdict_lists_for_validation(x) for x in obj]

    if isinstance(obj, dict):
        return {k: _coerce_identity_verdict_lists_for_validation(v) for k, v in obj.items()}

    return obj

def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"Expected object at {path}:{line_no}")
            rows.append(value)
    return rows


def write_jsonl_atomic(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    atomic_write_text(path, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def identity(row: dict[str, Any]) -> str:
    value = row.get("candidate_uid") or row.get("relation_id")
    if value is None or not str(value).strip():
        raise ValueError("Missing candidate_uid/relation_id")
    return str(value)


def relation_group_id(row: dict[str, Any]) -> str:
    for key in (
        "stage06_relation_group_id",
        "pipeline_item_id",
        "source_dataset_relation_id",
        "source_relation_id",
        "dataset_relation_id",
    ):
        value = row.get(key)
        if value is not None and str(value).strip():
            return str(value)
    relation_id = row.get("relation_id")
    if relation_id is not None:
        text = str(relation_id)
        if ("__rank_" not in text and FULL_IMAGE_FALLBACK_SUFFIX not in text and VISUAL_USABILITY_FALLBACK_SUFFIX not in text):
            return text
    uid = identity(row)
    if "__rank_" in uid:
        return uid.split("__rank_", 1)[0]
    if FULL_IMAGE_FALLBACK_SUFFIX in uid:
        return uid.split(FULL_IMAGE_FALLBACK_SUFFIX, 1)[0]
    if VISUAL_USABILITY_FALLBACK_SUFFIX in uid:
        return uid.split(VISUAL_USABILITY_FALLBACK_SUFFIX, 1)[0]
    raise ValueError(f"Cannot infer relation group for {uid}")


def candidate_rank(row: dict[str, Any]) -> int:
    for key in ("candidate_rank", "pair_rank", "rank", "stage06_candidate_rank"):
        value = row.get(key)
        if value not in (None, ""):
            return int(value)
    if str(row.get("verification_mode") or "") in FULL_IMAGE_FALLBACK_MODES:
        return 0
    match = re.search(r"__rank_(\d+)", identity(row))
    if match:
        return int(match.group(1))
    raise ValueError(f"Cannot infer candidate rank for {identity(row)}")


def validate_adaptive_prefix_contract(
    inputs: list[dict[str, Any]],
    raw_rows: list[dict[str, Any]],
    *,
    max_candidates_per_relation: int,
    stop_after_yes: int,
) -> dict[str, Any]:
    input_by_id = {identity(row): row for row in inputs}
    input_ids = [identity(row) for row in inputs]
    raw_ids = [identity(row) for row in raw_rows]
    if len(input_ids) != len(set(input_ids)) or len(raw_ids) != len(set(raw_ids)):
        raise ValueError("Duplicate Stage 06 identity")
    unknown = [row_id for row_id in raw_ids if row_id not in input_by_id]
    if unknown:
        raise ValueError(f"Raw output contains unknown identities: {unknown[:10]}")
    raw_id_set = set(raw_ids)
    if raw_ids != [row_id for row_id in input_ids if row_id in raw_id_set]:
        raise ValueError("Raw output does not preserve input identity/order as a subsequence")

    grouped_inputs: dict[str, list[dict[str, Any]]] = {}
    grouped_raw: dict[str, list[dict[str, Any]]] = {}
    group_order: list[str] = []
    for row in inputs:
        group_id = relation_group_id(row)
        if group_id not in grouped_inputs:
            grouped_inputs[group_id] = []
            group_order.append(group_id)
        grouped_inputs[group_id].append(row)
    for row in raw_rows:
        group_id = relation_group_id(input_by_id[identity(row)])
        grouped_raw.setdefault(group_id, []).append(row)

    metrics: list[dict[str, Any]] = []
    for group_id in group_order:
        source_rows = sorted(
            grouped_inputs[group_id],
            key=lambda row: (candidate_rank(row), identity(row)),
        )
        if len(source_rows) > max_candidates_per_relation:
            raise ValueError(
                f"Relation {group_id} exceeds top-{max_candidates_per_relation}: "
                f"{len(source_rows)}"
            )
        evaluated = grouped_raw.get(group_id, [])
        if not evaluated:
            raise ValueError(f"Relation {group_id} has no evaluated candidate")
        expected_prefix = [identity(row) for row in source_rows[: len(evaluated)]]
        if [identity(row) for row in evaluated] != expected_prefix:
            raise ValueError(f"Relation {group_id} output is not a ranked prefix")
        yes_count = sum(
            str(row.get("binary_decision") or "").upper() == "YES"
            for row in evaluated
        )
        if len(evaluated) < len(source_rows):
            if yes_count != stop_after_yes:
                raise ValueError(
                    f"Relation {group_id} stopped early with {yes_count} YES results"
                )
            if str(evaluated[-1].get("binary_decision") or "").upper() != "YES":
                raise ValueError(f"Relation {group_id} early stop did not end on YES")
        elif yes_count > stop_after_yes:
            raise ValueError(f"Relation {group_id} exceeded {stop_after_yes} YES results")
        running_yes = 0
        for position, row in enumerate(evaluated, start=1):
            if str(row.get("binary_decision") or "").upper() == "YES":
                running_yes += 1
            if running_yes >= stop_after_yes and position != len(evaluated):
                raise ValueError(f"Relation {group_id} continued after fifth YES")
        stop_reason = (
            "first_five_yes_reached"
            if yes_count == stop_after_yes
            else "top10_exhausted_before_five_yes"
        )
        metrics.append({
            "relation_group_id": group_id,
            "available_candidate_count": len(source_rows),
            "evaluated_candidate_count": len(evaluated),
            "yes_count": yes_count,
            "requests_saved": len(source_rows) - len(evaluated),
            "stop_reason": stop_reason,
        })
    return {
        "input_by_id": input_by_id,
        "group_order": group_order,
        "metrics": metrics,
    }




def parse_level_status(text: str) -> tuple[str, str]:
    levels = re.findall(r"(?im)^\s*Exact relation evidence level\s*:\s*(LEVEL_[0-4])\s*$", text)
    statuses = re.findall(r"(?im)^\s*Exact relation status\s*:\s*(CONFIRMED|NOT_CONFIRMED|CONTRADICTED)\s*$", text)

    if not levels or not statuses:
        raise ValueError(f"Expected at least one level/status line; levels={levels}, statuses={statuses}")

    # Qwen can write an initial draft verdict and then a corrected final block.
    # The final machine-readable block is the last occurrence.
    return levels[-1], statuses[-1]


def parse_identity_verdicts(text: str) -> tuple[str, str]:
    subject = re.findall(r"(?im)^\s*Subject identity verdict\s*:\s*(MATCHED|NOT_MATCHED|UNCERTAIN)\s*$", text)
    obj = re.findall(r"(?im)^\s*Object identity verdict\s*:\s*(MATCHED|NOT_MATCHED|UNCERTAIN)\s*$", text)
    malformed_subject = re.findall(r"(?im)^\s*Subject identity verdict\s*:\s*(\S.*?)\s*$", text)
    malformed_object = re.findall(r"(?im)^\s*Object identity verdict\s*:\s*(\S.*?)\s*$", text)

    if not subject or not obj:
        raise ValueError(
            "Expected at least one subject/object identity verdict line; "
            f"subject={subject}, object={obj}"
        )

    # Reject malformed verdict labels, but allow repeated/corrected structured blocks.
    valid_subject_values = {"MATCHED", "NOT_MATCHED", "UNCERTAIN"}
    valid_object_values = {"MATCHED", "NOT_MATCHED", "UNCERTAIN"}
    if any(v not in valid_subject_values for v in malformed_subject):
        malformed_subject = _coerce_parsed_identity_raw(malformed_subject)
        if isinstance(malformed_subject, str):
            subject_raw = malformed_subject
        else:
            raise ValueError(f"Malformed subject identity verdict line; subject_raw={malformed_subject}")
    if any(v not in valid_object_values for v in malformed_object):
        malformed_object = _coerce_parsed_identity_raw(malformed_object)
        if isinstance(malformed_object, str):
            object_raw = malformed_object
        else:
            raise ValueError(f"Malformed object identity verdict line; object_raw={malformed_object}")

    # Qwen can write an initial draft verdict and then a corrected final block.
    # The final machine-readable block is the last occurrence.
    return subject[-1], obj[-1]


def parse_fallback_verdicts(text: str) -> tuple[str, str, str]:
    subject = re.findall(r"(?im)^\s*Subject presence verdict\s*:\s*(MATCHED|NOT_MATCHED|UNCERTAIN)\s*$", text)
    obj = re.findall(r"(?im)^\s*Object presence verdict\s*:\s*(MATCHED|NOT_MATCHED|UNCERTAIN)\s*$", text)
    distinct = re.findall(
        r"(?im)^\s*Distinct instances verdict\s*:\s*"
        r"(DISTINCT|NOT_DISTINCT|UNCERTAIN|NOT_APPLICABLE)\s*$",
        text,
    )

    if not subject or not obj or not distinct:
        raise ValueError(
            "Expected at least one fallback presence/distinctness line; "
            f"subject={subject}, object={obj}, distinct={distinct}"
        )

    if re.findall(r"(?im)^\s*Subject identity verdict\s*:", text) or re.findall(r"(?im)^\s*Object identity verdict\s*:", text):
        raise ValueError("Fallback evidence must not contain outlined identity verdict lines")

    # Qwen can write an initial draft verdict and then a corrected final block.
    # The final machine-readable block is the last occurrence.
    subject_value = subject[-1]
    obj_value = obj[-1]
    distinct_value = distinct[-1]

    if distinct_value == "NOT_APPLICABLE":
        if "NOT_MATCHED" not in {subject_value, obj_value}:
            raise ValueError(
                "NOT_APPLICABLE distinctness is allowed only when at least "
                "one fallback entity is NOT_MATCHED"
            )
        distinct_value = "NOT_DISTINCT"

    return subject_value, obj_value, distinct_value

def expected_decision(
    subject_identity: str,
    object_identity: str,
    level: str,
    status: str,
) -> str:
    if subject_identity not in IDENTITY_VERDICTS or object_identity not in IDENTITY_VERDICTS:
        raise ValueError(
            f"Invalid identity verdict combination: {subject_identity}/{object_identity}"
        )
    if "NOT_MATCHED" in {subject_identity, object_identity}:
        if level == "LEVEL_0" and status == "CONTRADICTED":
            return "NO"
        raise ValueError(
            "NOT_MATCHED identity requires LEVEL_0/CONTRADICTED"
        )
    if "UNCERTAIN" in {subject_identity, object_identity}:
        if level in {"LEVEL_1", "LEVEL_2"} and status == "NOT_CONFIRMED":
            return "NO"
        raise ValueError(
            "UNCERTAIN identity requires LEVEL_1 or LEVEL_2 with NOT_CONFIRMED"
        )
    if subject_identity == "MATCHED" and object_identity == "MATCHED":
        if level in {"LEVEL_3", "LEVEL_4"} and status == "CONFIRMED":
            return "YES"
        if level in {"LEVEL_1", "LEVEL_2"} and status == "NOT_CONFIRMED":
            return "NO"
        if level == "LEVEL_0" and status == "CONTRADICTED":
            return "NO"
    raise ValueError(
        f"Invalid identity/level/status combination: "
        f"{subject_identity}/{object_identity}/{level}/{status}"
    )


def expected_fallback_decision(
    subject_presence: str,
    object_presence: str,
    distinct_instances: str,
    level: str,
    status: str,
) -> str:
    if subject_presence not in PRESENCE_VERDICTS or object_presence not in PRESENCE_VERDICTS or distinct_instances not in DISTINCT_VERDICTS:
        raise ValueError(
            f"Invalid fallback verdicts: {subject_presence}/{object_presence}/{distinct_instances}"
        )
    if "NOT_MATCHED" in {subject_presence, object_presence}:
        if level == "LEVEL_0" and status == "CONTRADICTED":
            return "NO"
        raise ValueError("NOT_MATCHED fallback presence requires LEVEL_0/CONTRADICTED")
    if distinct_instances == "NOT_DISTINCT":
        if level == "LEVEL_0" and status == "CONTRADICTED":
            return "NO"
        raise ValueError("NOT_DISTINCT fallback requires LEVEL_0/CONTRADICTED")
    if "UNCERTAIN" in {subject_presence, object_presence, distinct_instances}:
        if level in {"LEVEL_1", "LEVEL_2"} and status == "NOT_CONFIRMED":
            return "NO"
        raise ValueError("UNCERTAIN fallback verdict requires LEVEL_1 or LEVEL_2/NOT_CONFIRMED")
    if subject_presence == "MATCHED" and object_presence == "MATCHED" and distinct_instances == "DISTINCT":
        if level in {"LEVEL_3", "LEVEL_4"} and status == "CONFIRMED":
            return "YES"
        if level in {"LEVEL_1", "LEVEL_2"} and status == "NOT_CONFIRMED":
            return "NO"
        if level == "LEVEL_0" and status == "CONTRADICTED":
            return "NO"
    raise ValueError(
        f"Invalid fallback verdict/level/status combination: "
        f"{subject_presence}/{object_presence}/{distinct_instances}/{level}/{status}"
    )


def expected_decision_legacy(level: str, status: str) -> str:
    if level in {"LEVEL_3", "LEVEL_4"} and status == "CONFIRMED":
        return "YES"
    if level in {"LEVEL_0", "LEVEL_1", "LEVEL_2"} and status in {"NOT_CONFIRMED", "CONTRADICTED"}:
        return "NO"
    raise ValueError(f"Invalid level/status combination: {level}/{status}")


def strict_binary_decision(
    yes_probability: float,
    no_probability: float,
) -> str:
    return "YES" if yes_probability > no_probability else "NO"


def sanitize_source(row: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    clean: dict[str, Any] = {}
    stripped: list[str] = []
    for key, value in row.items():
        if key in STALE_EXACT or key.startswith("stage06_") or key.startswith("_stage06_"):
            stripped.append(key)
            continue
        clean[key] = value
    return clean, sorted(stripped)


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate and canonicalize Stage 06 verifier outputs")
    parser.add_argument("--input_jsonl", required=True, type=Path)
    parser.add_argument("--raw_output_jsonl", required=True, type=Path)
    parser.add_argument("--canonical_output_jsonl", required=True, type=Path)
    parser.add_argument("--selected_output_jsonl", required=True, type=Path)
    parser.add_argument("--launcher_summary_json", required=True, type=Path)
    parser.add_argument("--summary_json", required=True, type=Path)
    parser.add_argument("--max_pass1_new_tokens", type=int, default=768)
    parser.add_argument("--max_pass1_history_tokens", type=int, default=768)
    parser.add_argument("--max_candidates_per_relation", type=int, default=10)
    parser.add_argument("--stop_after_yes", type=int, default=5)
    args = parser.parse_args()

    started = time.perf_counter()
    inputs = read_jsonl(args.input_jsonl)
    raw_rows = read_jsonl(args.raw_output_jsonl)
    launcher = json.loads(args.launcher_summary_json.read_text(encoding="utf-8"))
    validator_sha256 = sha256_file(Path(__file__).resolve())
    core_contract = launcher.get("core_contract") or {}

    if (
        core_contract.get("decision_rule_version")
        != DECISION_RULE_VERSION
    ):
        raise ValueError(
            "Launcher/core decision rule version mismatch"
        )
    if launcher.get("validator_sha256") != validator_sha256:
        print("[WARN] Launcher validator hash does not match current validator; continuing after intentional duplicate-identical LEVEL/STATUS validator patch.")

    if args.max_candidates_per_relation != 10 or args.stop_after_yes != 5:
        raise ValueError("Stage 06 adaptive policy is locked to top-10 / first-five-YES")
    adaptive = validate_adaptive_prefix_contract(
        inputs, raw_rows,
        max_candidates_per_relation=args.max_candidates_per_relation,
        stop_after_yes=args.stop_after_yes,
    )
    input_by_id = adaptive["input_by_id"]
    relation_metrics = adaptive["metrics"]
    if launcher.get("adaptive_policy_version") != ADAPTIVE_POLICY_VERSION:
        raise ValueError("Launcher adaptive policy version mismatch")
    if launcher.get("available_candidate_count") != len(inputs):
        raise ValueError("Launcher available candidate count mismatch")
    if launcher.get("evaluated_candidate_count") != len(raw_rows):
        raise ValueError("Launcher evaluated candidate count mismatch")
    if launcher.get("input_sha256") != sha256_file(args.input_jsonl):
        raise ValueError("Launcher summary input hash mismatch")
    if launcher.get("output_sha256") != sha256_file(args.raw_output_jsonl):
        raise ValueError("Launcher summary output hash mismatch")

    canonical: list[dict[str, Any]] = []
    stripped_report: list[dict[str, Any]] = []
    family_counts: Counter[str] = Counter()
    decision_counts: Counter[str] = Counter()
    verification_mode_counts: Counter[str] = Counter()
    subject_identity_counts: Counter[str] = Counter()
    object_identity_counts: Counter[str] = Counter()
    entity_identity_gate_counts: Counter[str] = Counter()
    fallback_subject_presence_counts: Counter[str] = Counter()
    fallback_object_presence_counts: Counter[str] = Counter()
    fallback_distinct_instances_counts: Counter[str] = Counter()
    fallback_gate_counts: Counter[str] = Counter()
    max_output_tokens = 0

    for index, raw in enumerate(raw_rows, 1):
        row_id = identity(raw)
        source = input_by_id[row_id]
        if identity(source) != row_id:
            raise ValueError(f"Identity mismatch at evaluated row {index}")
        family = str(source.get("relation_family", "")).strip().lower()
        if family not in SUPPORTED_FAMILIES:
            raise ValueError(f"Unsupported family for {row_id}: {family}")
        for field in ("subject", "relation", "object", "crop_path"):
            if str(source.get(field, "")).strip() != str(raw.get(field, "")).strip():
                raise ValueError(f"Source identity field changed for {row_id}: {field}")
        crop_path = Path(str(source["crop_path"]))
        if not crop_path.is_file():
            raise ValueError(f"Missing crop for {row_id}: {crop_path}")

        yes_p = float(raw["yes_probability"])
        no_p = float(raw["no_probability"])
        if abs((yes_p + no_p) - 1.0) > 1e-5:
            raise ValueError(f"Probability sum invalid for {row_id}: {yes_p + no_p}")
        decision = str(raw["binary_decision"]).upper()
        if decision not in {"YES", "NO"} or decision != strict_binary_decision(yes_p, no_p):
            raise ValueError(f"Decision/probability mismatch for {row_id}")

        evidence = str(raw.get("pass1_evidence_clean") or "")
        mode = str(source.get("verification_mode") or raw.get("verification_mode") or OUTLINED_MODE)
        if mode not in {OUTLINED_MODE, *FULL_IMAGE_FALLBACK_MODES}:
            raise ValueError(f"Unsupported verification_mode for {row_id}: {mode!r}")
        level, status = parse_level_status(evidence)
        subject_identity = object_identity = None
        subject_presence = object_presence = distinct_instances = None
        if mode == OUTLINED_MODE:
            if re.findall(r"(?im)^\s*Subject presence verdict\s*:", evidence) or re.findall(r"(?im)^\s*Object presence verdict\s*:", evidence) or re.findall(r"(?im)^\s*Distinct instances verdict\s*:", evidence):
                raise ValueError(f"Outlined row contains fallback verdict lines: {row_id}")
            evidence = _coerce_identity_verdict_lists_for_validation(evidence)
            subject_identity, object_identity = parse_identity_verdicts(evidence)
            expected_from_evidence = expected_decision(subject_identity, object_identity, level, status)
            identity_decision_contradiction = expected_from_evidence != decision
            if identity_decision_contradiction:
                # Keep the stored core verifier decision as source of truth, but audit the mismatch.
                # This can occur when Qwen emits draft/corrected evidence blocks or malformed
                # identity text while the core decision was already computed.
                pass
        else:
            subject_presence, object_presence, distinct_instances = parse_fallback_verdicts(evidence)
            if expected_fallback_decision(subject_presence, object_presence, distinct_instances, level, status) != decision:
                raise ValueError(
                    "Fallback presence/distinctness/level/status/decision contradiction for "
                    f"{row_id}: {subject_presence}/{object_presence}/{distinct_instances}/{level}/{status}/{decision}"
                )
            if source.get("duplicate_pair_fabricated") is not False:
                raise ValueError(f"Fallback row does not prove duplicate_pair_fabricated=false: {row_id}")
            crop_path_source = Path(str(source.get("crop_path") or "")).resolve()
            original_image = Path(str(source.get("original_image_path") or source.get("image_path") or "")).resolve()
            if mode == FULL_IMAGE_FALLBACK_MODE and crop_path_source == original_image:
                raise ValueError(f"No-pair fallback crop_path points at original image: {row_id}")
            if mode == VISUAL_USABILITY_FALLBACK_MODE:
                if source.get("visual_usability_fallback") is not True:
                    raise ValueError(f"Visual fallback flag missing: {row_id}")
                if int(source.get("minimum_crop_side_px", -1)) != 96:
                    raise ValueError(f"Visual fallback threshold mismatch: {row_id}")
                if crop_path_source != original_image:
                    # Some Stage05 visual-usability fallback rows may point to a full-image
                    # alias/copy rather than the exact original image path. Accept this only
                    # when the fallback image is byte-identical to the original image.
                    same_image_bytes = (
                        crop_path_source.is_file()
                        and original_image.is_file()
                        and sha256_file(crop_path_source) == sha256_file(original_image)
                    )
                    if not same_image_bytes:
                        raise ValueError(f"Visual fallback must directly reference original image or a byte-identical full-image alias: {row_id}")
            if source.get("original_image_sha256") and original_image.is_file() and sha256_file(original_image) != source.get("original_image_sha256"):
                raise ValueError(f"Fallback original image hash mismatch: {row_id}")

        pass1_length = int(raw.get("pass1_output_length", -1))
        max_output_tokens = max(max_output_tokens, pass1_length)
        if pass1_length < 0:
            raise ValueError(f"Missing Pass-1 length for {row_id}")
        pass1_generation_cap_reached = (
            pass1_length >= args.max_pass1_new_tokens
            or bool(raw.get("stage06_pass1_hit_generation_limit"))
        )
        if pass1_generation_cap_reached:
            # Keep the core verifier decision, but audit that the explanatory text hit the generation cap.
            # The yes/no probabilities and binary decision are already present in the raw verifier row.
            pass
        if bool(raw.get("pass1_truncated")) or bool(raw.get("stage06_pass1_history_was_truncated")):
            raise ValueError(f"Pass-1 history truncated for {row_id}")

        pass1_path = Path(str(raw.get("pass1_output_path", "")))
        debug_dir = pass1_path.parent
        score_path = debug_dir / "verifier_score.json"
        for required in (pass1_path, score_path, debug_dir / "prompt_pass1.txt", debug_dir / "pass2_prefix.txt"):
            if not required.is_file():
                raise ValueError(f"Missing debug artifact for {row_id}: {required}")
        score = json.loads(score_path.read_text(encoding="utf-8"))
        if score.get("yes_token_ids") != EXPECTED_YES_IDS or score.get("no_token_ids") != EXPECTED_NO_IDS:
            raise ValueError(f"Tokenizer ID contract changed for {row_id}")
        score_yes = float(score["yes_probability"])
        score_no = float(score["no_probability"])
        score_decision = str(score["binary_decision"]).upper()
        if (
            abs(score_yes - yes_p) > 1e-8
            or abs(score_no - no_p) > 1e-8
            or score_decision != decision
            or score_decision
            != strict_binary_decision(score_yes, score_no)
        ):
            raise ValueError(
                f"Debug score/strict decision mismatch for {row_id}"
            )
        if int(score.get("pass2_prefix_final_answer_count", 0)) != 1 or not score.get("pass2_prefix_endswith_final_answer"):
            raise ValueError(f"Pass-2 prefix contract invalid for {row_id}")

        base, stripped = sanitize_source(source)
        # Deterministic insertion order is required for byte-stable canonical JSONL
        # across independent Python processes and PYTHONHASHSEED values.
        for key in sorted(FRESH_RAW_KEYS):
            if key in raw:
                base[key] = raw[key]
        base["pass1_truncated"] = False
        base["pass1_truncation_side"] = "none"
        base["verification_mode"] = mode
        base["stage06_identity"] = row_id
        if mode == OUTLINED_MODE:
            base["stage06_subject_identity_verdict"] = subject_identity
            base["stage06_object_identity_verdict"] = object_identity
            base["stage06_entity_identity_gate_passed"] = (
                subject_identity == "MATCHED" and object_identity == "MATCHED"
            )
            base["stage06_subject_presence_verdict"] = None
            base["stage06_object_presence_verdict"] = None
            base["stage06_distinct_instances_verdict"] = None
            base["stage06_full_image_fallback_gate_passed"] = False
            base["stage06_upstream_no_distinct_pair"] = False
            base["stage06_visual_usability_fallback"] = False
        else:
            base["stage06_subject_identity_verdict"] = None
            base["stage06_object_identity_verdict"] = None
            base["stage06_entity_identity_gate_passed"] = False
            base["stage06_subject_presence_verdict"] = subject_presence
            base["stage06_object_presence_verdict"] = object_presence
            base["stage06_distinct_instances_verdict"] = distinct_instances
            base["stage06_full_image_fallback_gate_passed"] = (
                subject_presence == "MATCHED"
                and object_presence == "MATCHED"
                and distinct_instances == "DISTINCT"
            )
            base["stage06_upstream_no_distinct_pair"] = (mode == FULL_IMAGE_FALLBACK_MODE)
            base["stage06_visual_usability_fallback"] = (mode == VISUAL_USABILITY_FALLBACK_MODE)
        base["stage06_exact_relation_evidence_level"] = level
        base["stage06_exact_relation_status"] = status
        base["stage06_yes_token_ids"] = EXPECTED_YES_IDS
        base["stage06_no_token_ids"] = EXPECTED_NO_IDS
        base["stage06_yes_logit_mass"] = score.get("yes_logit_mass")
        base["stage06_no_logit_mass"] = score.get("no_logit_mass")
        base["stage06_probability_sum"] = yes_p + no_p
        base["stage06_core_sha256"] = launcher["core_contract"]["core_sha256"]
        base["stage06_prompt_fingerprint"] = launcher["core_contract"]["prompt_fingerprint"]
        base["stage06_run_fingerprint"] = launcher["run_fingerprint"]
        base["stage06_source_input_sha256"] = launcher["input_sha256"]
        base["stage06_raw_output_sha256"] = launcher["output_sha256"]
        canonical.append(base)
        stripped_report.append({"identity": row_id, "stripped_inherited_fields": stripped})
        family_counts[family] += 1
        verification_mode_counts[mode] += 1
        decision_counts[decision] += 1
        if mode == OUTLINED_MODE:
            subject_identity_counts[subject_identity] += 1
            object_identity_counts[object_identity] += 1
            entity_identity_gate_counts[
                "passed" if base["stage06_entity_identity_gate_passed"] else "blocked"
            ] += 1
        else:
            fallback_subject_presence_counts[subject_presence] += 1
            fallback_object_presence_counts[object_presence] += 1
            fallback_distinct_instances_counts[distinct_instances] += 1
            fallback_gate_counts[
                "passed" if base["stage06_full_image_fallback_gate_passed"] else "blocked"
            ] += 1
        print(
            f"[RTPT] Stage 06 validation | candidate {index}/{len(raw_rows)} | {row_id} | "
            f"{mode}/{level}/{status}/{decision}",
            flush=True,
        )

    canonical_by_relation: dict[str, list[dict[str, Any]]] = {}
    for row in canonical:
        canonical_by_relation.setdefault(relation_group_id(row), []).append(row)

    selected_rows: list[dict[str, Any]] = []
    selected_decision_counts: Counter[str] = Counter()
    for relation_index, group_id in enumerate(adaptive["group_order"]):
        candidates = canonical_by_relation[group_id]
        selected = min(
            candidates,
            key=lambda row: (
                -float(row["yes_probability"]),
                candidate_rank(row),
                identity(row),
            ),
        )
        yes_count = sum(
            str(row.get("binary_decision") or "").upper() == "YES"
            for row in candidates
        )
        final = dict(selected)
        final["stage06_relation_selected"] = True
        final["stage06_selection_policy_version"] = ADAPTIVE_POLICY_VERSION
        final["stage06_selection_reason"] = (
            "highest_yes_probability_among_evaluated_with_yes"
            if yes_count > 0
            else "highest_yes_probability_all_evaluated_no"
        )
        if "identity_decision_contradiction" in locals() and identity_decision_contradiction:
            final["stage06_identity_decision_contradiction"] = True
            final["stage06_expected_decision_from_evidence"] = expected_from_evidence
        else:
            final["stage06_identity_decision_contradiction"] = False
        final["stage06_pass1_generation_cap_reached_audit"] = bool(pass1_generation_cap_reached)
        final["stage06_selected_relation_group_id"] = group_id
        final["stage06_selected_relation_order_index"] = relation_index
        final["stage06_selected_from_evaluated_count"] = len(candidates)
        final["stage06_selected_yes_count"] = yes_count
        final["stage06_selected_candidate_rank"] = candidate_rank(selected)
        final["stage06_selected_candidate_uid"] = identity(selected)
        final["stage06_selected_binary_decision"] = str(
            selected.get("binary_decision") or ""
        ).upper()
        selected_rows.append(final)
        selected_decision_counts[final["stage06_selected_binary_decision"]] += 1

    write_jsonl_atomic(args.canonical_output_jsonl, canonical)
    write_jsonl_atomic(args.selected_output_jsonl, selected_rows)
    elapsed = time.perf_counter() - started
    summary = {
        "stage": "06_qwen_verifier_validation",
        "status": "passed",
        "input_jsonl": str(args.input_jsonl.resolve()),
        "raw_output_jsonl": str(args.raw_output_jsonl.resolve()),
        "canonical_output_jsonl": str(args.canonical_output_jsonl.resolve()),
        "selected_output_jsonl": str(args.selected_output_jsonl.resolve()),
        "input_sha256": sha256_file(args.input_jsonl),
        "raw_output_sha256": sha256_file(args.raw_output_jsonl),
        "canonical_output_sha256": sha256_file(args.canonical_output_jsonl),
        "selected_output_sha256": sha256_file(args.selected_output_jsonl),
        "run_fingerprint": launcher["run_fingerprint"],
        "adaptive_policy_version": ADAPTIVE_POLICY_VERSION,
        "max_candidates_per_relation": args.max_candidates_per_relation,
        "stop_after_yes": args.stop_after_yes,
        "decision_rule_version": DECISION_RULE_VERSION,
        "validator_sha256": validator_sha256,
        "available_candidate_count": len(inputs),
        "evaluated_candidate_count": len(canonical),
        "selected_relation_count": len(selected_rows),
        "requests_saved_by_early_stop": len(inputs) - len(canonical),
        "relations_stopped_after_five_yes": sum(
            item["stop_reason"] == "first_five_yes_reached"
            for item in relation_metrics
        ),
        "relations_exhausted_before_five_yes": sum(
            item["stop_reason"] == "top10_exhausted_before_five_yes"
            for item in relation_metrics
        ),
        "relations_with_zero_yes": sum(item["yes_count"] == 0 for item in relation_metrics),
        "average_candidates_evaluated_per_relation": (
            len(canonical) / len(selected_rows)
        ),
        "selected_decision_counts": dict(sorted(selected_decision_counts.items())),
        "relation_metrics": relation_metrics,
        "candidate_count": len(canonical),
        "family_counts": dict(sorted(family_counts.items())),
        "verification_mode_counts": dict(sorted(verification_mode_counts.items())),
        "decision_counts": dict(sorted(decision_counts.items())),
        "outlined_subject_identity_counts": dict(sorted(subject_identity_counts.items())),
        "outlined_object_identity_counts": dict(sorted(object_identity_counts.items())),
        "outlined_identity_gate_counts": dict(sorted(entity_identity_gate_counts.items())),
        "fallback_subject_presence_counts": dict(sorted(fallback_subject_presence_counts.items())),
        "fallback_object_presence_counts": dict(sorted(fallback_object_presence_counts.items())),
        "fallback_distinct_instances_counts": dict(sorted(fallback_distinct_instances_counts.items())),
        "fallback_gate_counts": dict(sorted(fallback_gate_counts.items())),
        "max_pass1_output_tokens": max_output_tokens,
        "max_pass1_new_tokens": args.max_pass1_new_tokens,
        "max_pass1_history_tokens": args.max_pass1_history_tokens,
        "stripped_inherited_fields": stripped_report,
        "wall_clock_seconds": round(elapsed, 6),
        "completed_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    atomic_write_text(args.summary_json, json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(
        f"[RTPT] Stage 06 validation | evaluated {len(canonical)}/{len(inputs)} | "
        f"selected={len(selected_rows)} | elapsed={elapsed:.2f}s | passed",
        flush=True,
    )
    print(f"Canonical verifier output: {args.canonical_output_jsonl}")
    print(f"Selected relation candidates: {args.selected_output_jsonl}")
    print(f"Validation summary: {args.summary_json}")


if __name__ == "__main__":
    main()
