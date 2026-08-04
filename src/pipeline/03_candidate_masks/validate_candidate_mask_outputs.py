#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

RELATION_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
REQUIRED_OUTPUTS = (
    "recovery_summary.json",
    "retained_subject_candidates.jsonl",
    "retained_object_candidates.jsonl",
    "all_augmented_pair_metrics.csv",
    "glip_independent_evidence.jsonl",
    "candidate_admission_audit.csv",
)
NO_VALID_DISTINCT_PAIR_STATUS = "no_valid_distinct_subject_object_pair"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise TypeError(f"Expected object at {path}:{line_number}")
            rows.append(value)
    return rows


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file() or path.stat().st_size == 0:
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def is_within(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def validate_relation_id(value: str) -> str:
    value = str(value).strip()
    if not RELATION_ID_PATTERN.fullmatch(value):
        raise ValueError(f"Unsafe relation ID: {value!r}")
    return value


def norm_text(value: Any) -> str:
    return " ".join(
        re.sub(
            r"[^a-z0-9]+",
            " ",
            str(value or "").lower(),
        ).split()
    )


def token_sequence_contains(
    container: list[str],
    child: list[str],
) -> bool:
    if not child or len(child) > len(container):
        return False

    width = len(child)

    return any(
        container[index:index + width] == child
        for index in range(
            len(container) - width + 1
        )
    )


def phrase_contains_role_alias(
    phrase: Any,
    aliases: list[Any],
) -> bool:
    phrase_tokens = norm_text(phrase).split()

    if not phrase_tokens:
        return False

    for alias in aliases:
        alias_tokens = norm_text(alias).split()

        if alias_tokens and token_sequence_contains(
            phrase_tokens,
            alias_tokens,
        ):
            return True

    return False


def is_target_relation_phrase(
    phrase: Any,
    subject_aliases: list[Any],
    object_aliases: list[Any],
) -> bool:
    subject_norms = {
        norm_text(alias)
        for alias in subject_aliases
        if norm_text(alias)
    }
    object_norms = {
        norm_text(alias)
        for alias in object_aliases
        if norm_text(alias)
    }

    same_role_label = bool(
        subject_norms
        and object_norms
        and subject_norms.intersection(object_norms)
    )

    if same_role_label:
        return False

    return (
        phrase_contains_role_alias(
            phrase,
            subject_aliases,
        )
        and phrase_contains_role_alias(
            phrase,
            object_aliases,
        )
    )


def forbidden_direct_candidate_ids(
    rows: list[dict[str, Any]],
    subject_aliases: list[Any],
    object_aliases: list[Any],
) -> list[str]:
    forbidden: list[str] = []

    for row in rows:
        if row.get("source") != "glip_with_sam_independent":
            continue

        candidate_id = str(row.get("candidate_id", ""))
        origin_supports = [
            support
            for support in row.get("supports", [])
            if isinstance(support, dict)
            and support.get("direct_independent_mask")
        ]

        for support in origin_supports:
            if is_target_relation_phrase(
                support.get("phrase", ""),
                subject_aliases,
                object_aliases,
            ):
                forbidden.append(candidate_id)
                break

    return forbidden


def load_generator(path: Path) -> Any:
    spec = importlib.util.spec_from_file_location("stage03_generator_validation", path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def validate_candidate_rows(
    rows: list[dict[str, Any]],
    relation_id: str,
    role: str,
    item_root: Path,
    image_shape: tuple[int, int],
) -> tuple[list[str], set[str], int]:
    errors: list[str] = []
    seen_ids: set[str] = set()
    direct_count = 0
    if not rows:
        return [f"{relation_id}: no {role} candidates"], seen_ids, direct_count
    for row in rows:
        candidate_id = str(row.get("candidate_id", ""))
        if not candidate_id:
            errors.append(f"{relation_id}: {role} candidate has no candidate_id")
            continue
        if candidate_id in seen_ids:
            errors.append(f"{relation_id}: duplicate {role} candidate_id {candidate_id}")
        seen_ids.add(candidate_id)
        if row.get("role") != role:
            errors.append(f"{relation_id}: candidate {candidate_id} role mismatch")
        mask_path = Path(str(row.get("mask_path", ""))).resolve()
        if not is_within(mask_path, item_root):
            errors.append(f"{relation_id}: mask escapes relation root: {mask_path}")
            continue
        if not mask_path.is_file():
            errors.append(f"{relation_id}: missing mask {mask_path}")
            continue
        try:
            mask = np.asarray(np.load(mask_path, allow_pickle=True)).squeeze()
            if mask.ndim != 2:
                errors.append(f"{relation_id}: mask is not 2-D: {mask_path} shape={mask.shape}")
            elif tuple(mask.shape) != image_shape:
                errors.append(
                    f"{relation_id}: mask shape mismatch {mask_path} "
                    f"shape={mask.shape} expected={image_shape}"
                )
            elif not mask.astype(bool).any():
                errors.append(f"{relation_id}: empty mask: {mask_path}")
        except Exception as exc:
            errors.append(f"{relation_id}: cannot load mask {mask_path}: {exc}")
        if row.get("source") == "glip_with_sam_independent":
            direct_count += 1
            if row.get("source_kind") != "direct_independent_glip_sam_mask":
                errors.append(f"{relation_id}: malformed direct-mask provenance {candidate_id}")
    return errors, seen_ids, direct_count


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--summary-json", required=True)
    parser.add_argument("--generator", required=True)
    args = parser.parse_args()

    started = time.time()
    manifest_path = Path(args.manifest).resolve()
    output_root = Path(args.output_root).resolve()
    summary_path = Path(args.summary_json).resolve()
    generator_path = Path(args.generator).resolve()
    for path in (manifest_path, generator_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    manifest_rows = read_jsonl(manifest_path)
    generator = load_generator(generator_path)

    relation_results: list[dict[str, Any]] = []
    errors: list[str] = []
    total_subjects = total_objects = total_pairs = 0
    total_direct_subjects = total_direct_objects = 0

    for index, row in enumerate(manifest_rows, start=1):
        relation_id = validate_relation_id(
            row.get("pipeline_item_id") or row.get("relation_id") or ""
        )
        item_root = (output_root / "relations" / relation_id).resolve()
        relation_errors: list[str] = []
        if not is_within(item_root, output_root / "relations"):
            relation_errors.append(f"{relation_id}: relation output escapes root")
        for name in REQUIRED_OUTPUTS:
            if not (item_root / name).is_file():
                relation_errors.append(f"{relation_id}: missing {name}")

        subjects: list[dict[str, Any]] = []
        objects: list[dict[str, Any]] = []
        pair_rows: list[dict[str, str]] = []
        direct_subjects = direct_objects = 0
        terminal_status = False

        if not relation_errors:
            image_path = Path(str(row.get("image_path", ""))).resolve()
            image = cv2.imread(str(image_path))
            if image is None:
                relation_errors.append(f"{relation_id}: cannot load image {image_path}")
                image_shape = (0, 0)
            else:
                image_shape = image.shape[:2]
            subjects = read_jsonl(item_root / "retained_subject_candidates.jsonl")
            objects = read_jsonl(item_root / "retained_object_candidates.jsonl")
            pair_rows = read_csv(item_root / "all_augmented_pair_metrics.csv")
            summary = json.loads(
                (item_root / "recovery_summary.json").read_text(encoding="utf-8")
            )
            terminal_status = (
                summary.get("relation_result_status")
                == NO_VALID_DISTINCT_PAIR_STATUS
            )
            if terminal_status:
                subject_ids = set()
                object_ids = set()
                direct_subjects = direct_objects = 0
                if subjects:
                    relation_errors.append(
                        f"{relation_id}: terminal no-pair subject candidates are nonempty"
                    )
                if objects:
                    relation_errors.append(
                        f"{relation_id}: terminal no-pair object candidates are nonempty"
                    )
                if pair_rows:
                    relation_errors.append(
                        f"{relation_id}: terminal no-pair pair table is nonempty"
                    )
                if summary.get("duplicate_pair_fabricated") is not False:
                    relation_errors.append(
                        f"{relation_id}: terminal no-pair lacks no-fabrication proof"
                    )
                if summary.get("data_level_terminal_result") is not True:
                    relation_errors.append(
                        f"{relation_id}: terminal no-pair is not marked data-level"
                    )
            else:
                subject_errors, subject_ids, direct_subjects = validate_candidate_rows(
                    subjects, relation_id, "subject", item_root, image_shape
                )
                object_errors, object_ids, direct_objects = validate_candidate_rows(
                    objects, relation_id, "object", item_root, image_shape
                )
                relation_errors.extend(subject_errors)
                relation_errors.extend(object_errors)

            subject_aliases = list(
                row.get("subject_entity_aliases")
                or [row.get("subject", "")]
            )
            object_aliases = list(
                row.get("object_entity_aliases")
                or [row.get("object", "")]
            )
            forbidden_candidate_ids = (
                forbidden_direct_candidate_ids(
                    subjects + objects,
                    subject_aliases,
                    object_aliases,
                )
            )

            for candidate_id in forbidden_candidate_ids:
                relation_errors.append(
                    f"{relation_id}: direct mask originated from "
                    f"target relation phrase: {candidate_id}"
                )

            seen_pairs: set[str] = set()
            for pair in pair_rows:
                pair_key = pair.get("pair_key", "")
                if not pair_key:
                    relation_errors.append(f"{relation_id}: pair row has no pair_key")
                elif pair_key in seen_pairs:
                    relation_errors.append(f"{relation_id}: duplicate pair_key {pair_key}")
                seen_pairs.add(pair_key)
                if pair.get("subject_candidate_id") not in subject_ids:
                    relation_errors.append(
                        f"{relation_id}: pair references unknown subject "
                        f"{pair.get('subject_candidate_id')}"
                    )
                if pair.get("object_candidate_id") not in object_ids:
                    relation_errors.append(
                        f"{relation_id}: pair references unknown object "
                        f"{pair.get('object_candidate_id')}"
                    )
                subject_mask = Path(pair.get("subject_mask_path", "")).resolve()
                object_mask = Path(pair.get("object_mask_path", "")).resolve()
                if not is_within(subject_mask, item_root) or not is_within(object_mask, item_root):
                    relation_errors.append(f"{relation_id}: pair mask path escapes relation root")

            evidence_rows = read_jsonl(item_root / "glip_independent_evidence.jsonl")
            if summary.get("pipeline_item_id") != relation_id:
                relation_errors.append(f"{relation_id}: summary relation ID mismatch")
            counts = summary.get("counts", {})
            if int(counts.get("raw_subject_candidates", -1)) != len(subjects):
                relation_errors.append(f"{relation_id}: subject count mismatch")
            if int(counts.get("raw_object_candidates", -1)) != len(objects):
                relation_errors.append(f"{relation_id}: object count mismatch")
            if int(counts.get("raw_subject_x_object_pairs", -1)) != len(pair_rows):
                relation_errors.append(f"{relation_id}: pair CSV row count mismatch")
            if (
                not terminal_status
                and len(pair_rows) != len(subjects) * len(objects)
            ):
                relation_errors.append(
                    f"{relation_id}: Cartesian pair count mismatch actual={len(pair_rows)} "
                    f"expected={len(subjects) * len(objects)}"
                )
            if int(counts.get("retained_direct_subject_masks", -1)) != direct_subjects:
                relation_errors.append(f"{relation_id}: direct subject count mismatch")
            if int(counts.get("retained_direct_object_masks", -1)) != direct_objects:
                relation_errors.append(f"{relation_id}: direct object count mismatch")
            if int(counts.get("forbidden_relation_phrase_direct_masks", -1)) != 0:
                relation_errors.append(f"{relation_id}: forbidden direct relation-phrase count is nonzero")
            timing = summary.get("timing", {})
            if not timing.get("started_at_utc") or not timing.get("finished_at_utc"):
                relation_errors.append(f"{relation_id}: missing timing fields")
            if float(timing.get("wall_clock_seconds", -1)) < 0:
                relation_errors.append(f"{relation_id}: invalid wall-clock time")
            provenance = summary.get("provenance", {})
            if provenance.get("generator_sha256") != sha256_file(generator_path):
                relation_errors.append(f"{relation_id}: generator hash mismatch")
            dependency_path = Path(str(provenance.get("canonical_dependency_path", "")))
            if not dependency_path.is_file():
                relation_errors.append(f"{relation_id}: locked dependency missing")
            elif provenance.get("canonical_dependency_sha256") != sha256_file(dependency_path):
                relation_errors.append(f"{relation_id}: dependency hash mismatch")
            parameters = summary.get("fingerprint_payload", {}).get("parameters")
            if not isinstance(parameters, dict):
                relation_errors.append(f"{relation_id}: missing fingerprint parameters")
            else:
                expected_fingerprint, _ = generator.configuration_fingerprint_for_parameters(
                    manifest_path, relation_id, parameters
                )
                if summary.get("configuration_fingerprint") != expected_fingerprint:
                    relation_errors.append(f"{relation_id}: configuration fingerprint mismatch")
            direct_evidence = [
                evidence
                for evidence in evidence_rows
                if evidence.get("direct_mask_available")
            ]
            forbidden_direct_evidence = [
                evidence
                for evidence in direct_evidence
                if is_target_relation_phrase(
                    evidence.get("phrase", ""),
                    subject_aliases,
                    object_aliases,
                )
            ]
            if forbidden_direct_evidence:
                relation_errors.append(
                    f"{relation_id}: target relation-phrase direct "
                    f"evidence admitted: "
                    + ",".join(
                        str(evidence.get("evidence_id", ""))
                        for evidence in forbidden_direct_evidence
                    )
                )
            if any(
                evidence.get("phrase_kind") == "relation_phrase"
                for evidence in direct_evidence
            ):
                relation_errors.append(
                    f"{relation_id}: relation-phrase direct evidence admitted"
                )

            total_subjects += len(subjects)
            total_objects += len(objects)
            total_pairs += len(pair_rows)
            total_direct_subjects += direct_subjects
            total_direct_objects += direct_objects

        errors.extend(relation_errors)
        relation_results.append({
            "relation_index": index - 1,
            "relation_id": relation_id,
            "status": "passed" if not relation_errors else "failed",
            "relation_result_status": (
                NO_VALID_DISTINCT_PAIR_STATUS
                if not relation_errors and terminal_status
                else "ordinary"
            ),
            "subject_candidates": len(subjects),
            "object_candidates": len(objects),
            "candidate_pairs": len(pair_rows),
            "direct_subject_masks": direct_subjects,
            "direct_object_masks": direct_objects,
            "errors": relation_errors,
        })
        elapsed = time.time() - started
        average = elapsed / index
        remaining = average * (len(manifest_rows) - index)
        print(
            f"[RTPT] validate candidate masks {index}/{len(manifest_rows)} "
            f"relation={relation_id} errors={len(relation_errors)} "
            f"elapsed={elapsed:.2f}s remaining={remaining:.2f}s",
            flush=True,
        )

    report = {
        "schema_version": 2,
        "stage": "03_candidate_masks",
        "status": "passed" if not errors else "failed",
        "manifest": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "output_root": str(output_root),
        "generator": str(generator_path),
        "generator_sha256": sha256_file(generator_path),
        "started_at_utc": datetime.fromtimestamp(started, timezone.utc).isoformat(),
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "wall_clock_seconds": round(time.time() - started, 6),
        "counts": {
            "relation_rows": len(manifest_rows),
            "passed_relations": sum(result["status"] == "passed" for result in relation_results),
            "failed_relations": sum(result["status"] == "failed" for result in relation_results),
            "ordinary_relation_count": sum(
                result["status"] == "passed"
                and result.get("relation_result_status") == "ordinary"
                for result in relation_results
            ),
            "no_valid_distinct_pair_count": sum(
                result["status"] == "passed"
                and result.get("relation_result_status") == NO_VALID_DISTINCT_PAIR_STATUS
                for result in relation_results
            ),
            "failed_relation_count": sum(
                result["status"] == "failed"
                for result in relation_results
            ),
            "subject_candidates": total_subjects,
            "object_candidates": total_objects,
            "candidate_pairs": total_pairs,
            "direct_subject_masks": total_direct_subjects,
            "direct_object_masks": total_direct_objects,
            "errors": len(errors),
        },
        "relations": relation_results,
        "errors": errors,
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = summary_path.with_name(summary_path.name + ".tmp")
    temporary.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(summary_path)
    print("Validation summary:", summary_path)
    if errors:
        for error in errors[:50]:
            print("ERROR:", error)
        raise SystemExit(1)
    print("[OK] Candidate-mask outputs are complete, fingerprinted, and loadable.")


if __name__ == "__main__":
    main()
