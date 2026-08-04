#!/usr/bin/env python3
"""Prepare the locked Stage 06 input with a 96 px visual-usability gate.

Rows stay in the existing Stage 04 rank order. For each relation, retain the
first ten outlined candidates whose final Stage 05 crop has minimum side at
least 96 pixels. Existing full-image fallback rows are preserved. If a
relation has no usable outlined candidate, create one deterministic full-image
visual-usability fallback that points directly at the original image.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from collections import Counter, OrderedDict
from pathlib import Path
from typing import Any, Iterable

POLICY_VERSION = "stage06_top10_min_side96_existing_rank_order_v2"
OUTLINED_MODE = "outlined_pair_v1"
NO_PAIR_FALLBACK_MODE = "full_image_no_distinct_pair_fallback_v1"
VISUAL_FALLBACK_MODE = "full_image_no_usable_crop_fallback_v1"
FALLBACK_MODES = {NO_PAIR_FALLBACK_MODE, VISUAL_FALLBACK_MODE}
RANK_RE = re.compile(r"__rank_(\d+)")


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def write_jsonl_atomic(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    atomic_write_text(
        path,
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
    )


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise TypeError(f"Expected JSON object at {path}:{line_number}")
            rows.append(value)
    return rows


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def identity(row: dict[str, Any]) -> str:
    value = row.get("candidate_uid") or row.get("relation_id")
    if value is None or not str(value).strip():
        raise ValueError("Every Stage 06 row must contain candidate_uid or relation_id")
    return str(value)


def verification_mode(row: dict[str, Any]) -> str:
    return str(row.get("verification_mode") or OUTLINED_MODE)


def is_fallback(row: dict[str, Any]) -> bool:
    return verification_mode(row) in FALLBACK_MODES


def relation_group_id(row: dict[str, Any]) -> str:
    for key in (
        "pipeline_item_id",
        "source_dataset_relation_id",
        "source_relation_id",
        "dataset_relation_id",
    ):
        value = row.get(key)
        if value is not None and str(value).strip():
            return str(value)

    uid = identity(row)
    if "__rank_" in uid:
        return uid.split("__rank_", 1)[0]
    for suffix in (f"__{NO_PAIR_FALLBACK_MODE}", f"__{VISUAL_FALLBACK_MODE}"):
        if suffix in uid:
            return uid.split(suffix, 1)[0]
    relation_id = row.get("relation_id")
    if relation_id is not None and str(relation_id).strip():
        return str(relation_id)
    raise ValueError(f"Cannot infer relation group for {uid}")


def candidate_rank(row: dict[str, Any]) -> int:
    for key in ("candidate_rank", "pair_rank", "rank"):
        value = row.get(key)
        if value not in (None, ""):
            try:
                rank = int(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid {key}={value!r} for {identity(row)}") from exc
            if rank < 0:
                raise ValueError(f"Negative candidate rank for {identity(row)}")
            return rank
    if is_fallback(row):
        return 0
    match = RANK_RE.search(identity(row))
    if match:
        return int(match.group(1))
    raise ValueError(f"Cannot infer candidate rank for {identity(row)}")


def crop_dimensions(row: dict[str, Any]) -> tuple[int, int]:
    box = row.get("crop_box_px")
    if isinstance(box, (list, tuple)) and len(box) == 4:
        try:
            x1, y1, x2, y2 = [int(value) for value in box]
            width, height = x2 - x1, y2 - y1
            if width > 0 and height > 0:
                return width, height
        except (TypeError, ValueError):
            pass

    for width_key, height_key in (
        ("output_width", "output_height"),
        ("crop_width", "crop_height"),
    ):
        try:
            width = int(row.get(width_key))
            height = int(row.get(height_key))
            if width > 0 and height > 0:
                return width, height
        except (TypeError, ValueError):
            pass

    crop_path = Path(str(row.get("crop_path") or ""))
    if crop_path.is_file():
        try:
            from PIL import Image
            with Image.open(crop_path) as image:
                width, height = image.size
            if width > 0 and height > 0:
                return int(width), int(height)
        except Exception as exc:
            raise ValueError(f"Cannot read crop dimensions for {identity(row)}: {exc}") from exc

    raise ValueError(f"No usable crop dimensions for {identity(row)}")


def source_image_path(row: dict[str, Any]) -> Path:
    for key in (
        "original_image_path",
        "image_path_resolved",
        "image_path",
    ):
        value = row.get(key)
        if value:
            path = Path(str(value)).resolve()
            if path.is_file():
                return path
    raise FileNotFoundError(f"No original image exists for {identity(row)}")


def make_visual_fallback(
    group_id: str,
    ordered: list[dict[str, Any]],
    min_crop_side_px: int,
) -> dict[str, Any]:
    template = dict(ordered[0])
    image_path = source_image_path(template)
    candidate_uid = f"{group_id}__{VISUAL_FALLBACK_MODE}"

    prepared = {
        key: value
        for key, value in template.items()
        if key not in {
            "candidate_output_dir",
            "subject_mask_path",
            "object_mask_path",
            "original_subject_mask_path",
            "original_object_mask_path",
            "crop_clean_path",
            "crop_clean_transparent_path",
            "crop_boxes_only_path",
            "crop_mask_overlay_path",
            "crop_clean_outline_path",
            "metadata_path",
            "subject_mask_sha256",
            "object_mask_sha256",
            "subject_outline_pixels",
            "object_outline_pixels",
            "subject_object_mask_iou",
            "locked_crop_sha256",
            "rendered_or_copied_image_path",
            "rendered_or_copied_image_sha256",
            "source_width",
            "source_height",
            "output_width",
            "output_height",
            "pad_frac",
            "minimum_padding_px",
            "mask_context_px",
            "outline_px",
            "outline_gap_px",
            "outline_alpha",
            "renderer_sha256",
            "canonical_crop_path",
            "canonical_metadata_path",
            "canonical_locked_crop_sha256",
        }
    }
    prepared.update(
        {
            "candidate_uid": candidate_uid,
            "candidate_rank": 0,
            "pair_key": VISUAL_FALLBACK_MODE,
            "pipeline_item_id": group_id,
            "relation_id": group_id,
            "item_id": group_id,
            "verification_mode": VISUAL_FALLBACK_MODE,
            "fallback_mode": True,
            "no_distinct_pair_fallback": False,
            "visual_usability_fallback": True,
            "fallback_reason": "no_ranked_crop_meets_minimum_side_gate",
            "rendering_applied": False,
            "full_image_copy": False,
            "subject_mask_applicable": False,
            "object_mask_applicable": False,
            "subject_mask_path": None,
            "object_mask_path": None,
            "original_subject_mask_path": None,
            "original_object_mask_path": None,
            "original_image_path": str(image_path),
            "original_image_sha256": sha256_file(image_path),
            "image_path": str(image_path),
            "image_path_resolved": str(image_path),
            "crop_path": str(image_path),
            "crop_alias_path": str(image_path),
            "crop_box_px": None,
            "minimum_crop_side_px": min_crop_side_px,
            "rejected_ranked_candidate_count": len(ordered),
            "rejected_ranked_candidate_ids": [identity(row) for row in ordered],
            "crop_visualization_style": "full_image_direct_reference_no_rendering",
            "crop_generation_method": VISUAL_FALLBACK_MODE,
            "mask_source": "not_applicable_visual_usability_fallback",
            "verifier_subject_marker": None,
            "verifier_object_marker": None,
            "direct_mask_identity_verified": None,
        }
    )
    return prepared


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Create deterministic top-10 Stage 06 input with a 96 px visual gate."
    )
    parser.add_argument("--input-jsonl", required=True, type=Path)
    parser.add_argument("--output-jsonl", required=True, type=Path)
    parser.add_argument("--summary-json", required=True, type=Path)
    parser.add_argument("--max-candidates-per-relation", type=int, default=10)
    parser.add_argument("--min-crop-side-px", type=int, default=96)
    args = parser.parse_args()

    source = args.input_jsonl.resolve()
    output = args.output_jsonl.resolve()
    summary_path = args.summary_json.resolve()
    max_candidates = int(args.max_candidates_per_relation)
    min_crop_side_px = int(args.min_crop_side_px)
    if max_candidates != 10:
        raise ValueError(f"Stage 06 top-K policy is locked to 10; received {max_candidates}")
    if min_crop_side_px != 96:
        raise ValueError(f"Stage 06 minimum crop side is locked to 96; received {min_crop_side_px}")
    if not source.is_file():
        raise FileNotFoundError(source)

    rows = read_jsonl(source)
    if not rows:
        raise ValueError("Stage 06 source input is empty")

    groups: OrderedDict[str, list[dict[str, Any]]] = OrderedDict()
    all_ids: list[str] = []
    for row in rows:
        row_id = identity(row)
        all_ids.append(row_id)
        groups.setdefault(relation_group_id(row), []).append(row)
    if len(all_ids) != len(set(all_ids)):
        duplicates = [key for key, count in Counter(all_ids).items() if count > 1]
        raise ValueError(f"Duplicate candidate identities: {duplicates[:10]}")

    selected_rows: list[dict[str, Any]] = []
    relation_summaries: list[dict[str, Any]] = []
    source_distribution: Counter[int] = Counter()
    selected_distribution: Counter[int] = Counter()
    rejected_too_small_total = 0
    replacement_total = 0
    visual_fallback_relations = 0
    existing_fallback_relations = 0

    for relation_index, (group_id, group_rows) in enumerate(groups.items()):
        ordered = sorted(group_rows, key=lambda row: (candidate_rank(row), identity(row)))
        fallback_rows = [row for row in ordered if is_fallback(row)]
        if fallback_rows:
            if len(ordered) != 1 or len(fallback_rows) != 1:
                raise ValueError(f"Fallback relation {group_id} must contain exactly one row")
            retained = [dict(fallback_rows[0])]
            rejected_small: list[dict[str, Any]] = []
            source_ordinary: list[dict[str, Any]] = []
            existing_fallback_relations += 1
            fallback_kind = verification_mode(retained[0])
        else:
            source_ordinary = ordered
            usable: list[dict[str, Any]] = []
            rejected_small = []
            for row in ordered:
                width, height = crop_dimensions(row)
                if min(width, height) >= min_crop_side_px:
                    candidate = dict(row)
                    candidate["stage06_crop_width"] = width
                    candidate["stage06_crop_height"] = height
                    candidate["stage06_crop_min_side"] = min(width, height)
                    usable.append(candidate)
                else:
                    rejected_small.append(row)
            retained = usable[:max_candidates]
            if not retained:
                retained = [make_visual_fallback(group_id, ordered, min_crop_side_px)]
                visual_fallback_relations += 1
                fallback_kind = VISUAL_FALLBACK_MODE
            else:
                fallback_kind = None

        original_top10_ids = {identity(row) for row in source_ordinary[:max_candidates]}
        replacement_total += sum(identity(row) not in original_top10_ids for row in retained if not is_fallback(row))
        rejected_too_small_total += len(rejected_small)
        source_distribution[len(ordered)] += 1
        selected_distribution[len(retained)] += 1

        for position, row in enumerate(retained, start=1):
            prepared = dict(row)
            prepared["stage06_relation_group_id"] = group_id
            prepared["stage06_relation_order_index"] = relation_index
            prepared["stage06_top10_position"] = position
            prepared["stage06_source_candidate_count"] = len(ordered)
            prepared["stage06_top10_candidate_count"] = len(retained)
            prepared["stage06_top10_policy_version"] = POLICY_VERSION
            prepared["stage06_min_crop_side_px"] = min_crop_side_px
            selected_rows.append(prepared)

        relation_summaries.append(
            {
                "relation_group_id": group_id,
                "relation_order_index": relation_index,
                "source_candidate_count": len(ordered),
                "selected_candidate_count": len(retained),
                "selected_candidate_ids": [identity(row) for row in retained],
                "selected_candidate_ranks": [candidate_rank(row) for row in retained],
                "rejected_too_small_count": len(rejected_small),
                "rejected_too_small_ids": [identity(row) for row in rejected_small],
                "replacement_candidate_count": sum(
                    identity(row) not in original_top10_ids for row in retained if not is_fallback(row)
                ),
                "fallback_relation": bool(fallback_kind),
                "fallback_mode": fallback_kind,
            }
        )

    write_jsonl_atomic(output, selected_rows)
    summary = {
        "status": "passed",
        "policy_version": POLICY_VERSION,
        "source_input_jsonl": str(source),
        "output_jsonl": str(output),
        "source_input_sha256": sha256_file(source),
        "output_sha256": sha256_file(output),
        "max_candidates_per_relation": max_candidates,
        "min_crop_side_px": min_crop_side_px,
        "relation_count": len(groups),
        "source_candidate_count": len(rows),
        "top10_candidate_count": len(selected_rows),
        "rejected_too_small_candidate_count": rejected_too_small_total,
        "replacement_candidate_count": replacement_total,
        "existing_fallback_relation_count": existing_fallback_relations,
        "visual_usability_fallback_relation_count": visual_fallback_relations,
        "source_candidates_per_relation_distribution": {
            str(key): value for key, value in sorted(source_distribution.items())
        },
        "top10_candidates_per_relation_distribution": {
            str(key): value for key, value in sorted(selected_distribution.items())
        },
        "relation_summaries": relation_summaries,
    }
    atomic_write_text(
        summary_path,
        json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
    )

    print("STAGE06_TOP10_PREPARATION_STATUS=passed")
    print(f"RELATIONS={len(groups)}")
    print(f"SOURCE_CANDIDATES={len(rows)}")
    print(f"TOP10_CANDIDATES={len(selected_rows)}")
    print(f"MIN_CROP_SIDE_PX={min_crop_side_px}")
    print(f"REJECTED_TOO_SMALL={rejected_too_small_total}")
    print(f"REPLACEMENTS_USED={replacement_total}")
    print(f"VISUAL_FALLBACK_RELATIONS={visual_fallback_relations}")
    print(f"OUTPUT_JSONL={output}")
    print(f"SUMMARY_JSON={summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
