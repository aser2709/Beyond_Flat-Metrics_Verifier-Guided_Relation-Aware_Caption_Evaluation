#!/usr/bin/env python3
"""Generate a canonical recovery root from independent GLIP grounding and
real SAM + OneFormer proposal masks.

The script is general and manifest-driven.

It:
  * reads independent subject/object GLIP boxes;
  * preserves aligned direct independent GLIP+SAM masks;
  * rejects relation-phrase masks from candidate admission;
  * loads real full-image SAM and OneFormer masks;
  * recovers a broad proposal pool when one role has no GLIP evidence;
  * does not cluster or deduplicate different masks upstream;
  * writes the files required by relcf_113;
  * uses a hash-locked local copy of relcf_113's functions.

Original image, GLIP, SAM, OneFormer, and depth artifacts are read-only.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import os
import time
import importlib.util
import json
import math
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np


def norm_text(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(value or "").lower()).strip()


def compact_text(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value or "").lower())


def safe_name(value: Any) -> str:
    text = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value or ""))
    return text.strip("_") or "item"


def unwrap(value: Any) -> Any:
    while (
        isinstance(value, np.ndarray)
        and value.dtype == object
        and value.shape == ()
    ):
        value = value.item()
    return value


def to_numpy(value: Any) -> np.ndarray:
    value = unwrap(value)

    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()

    return np.asarray(value)


def as_list(value: Any) -> List[Any]:
    value = unwrap(value)

    if value is None:
        return []
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, tuple):
        return list(value)
    if isinstance(value, list):
        return value

    return [value]


def nested_get(value: Any, *indices: int) -> Any:
    current = unwrap(value)

    for index in indices:
        current = unwrap(current)

        if isinstance(current, np.ndarray):
            if current.ndim == 0 or index >= current.shape[0]:
                return None
            current = current[index]
        elif isinstance(current, (list, tuple)):
            if index >= len(current):
                return None
            current = current[index]
        else:
            return None

    return unwrap(current)


def as_float(value: Any, default: float = 0.0) -> float:
    try:
        if value in (None, "", "None", "nan", "NaN"):
            return default
        return float(value)
    except Exception:
        return default


def read_manifest(path: Path) -> List[Dict[str, Any]]:
    if path.suffix.lower() == ".jsonl":
        rows = []
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                line = line.strip()
                if not line:
                    continue
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise TypeError(
                        f"Expected JSON object at {path}:{line_number}"
                    )
                rows.append(value)
        return rows

    value = json.loads(path.read_text(encoding="utf-8"))

    if isinstance(value, dict):
        return [value]
    if isinstance(value, list) and all(
        isinstance(row, dict) for row in value
    ):
        return value

    raise TypeError(f"Unsupported manifest structure: {path}")


def select_manifest_row(
    manifest_path: Path,
    item_id: str,
) -> Dict[str, Any]:
    rows = read_manifest(manifest_path)

    for row in rows:
        candidate_id = str(
            row.get("pipeline_item_id")
            or row.get("item_id")
            or ""
        )

        if candidate_id == item_id:
            return row

    available = [
        str(
            row.get("pipeline_item_id")
            or row.get("item_id")
            or ""
        )
        for row in rows[:20]
    ]

    raise KeyError(
        f"Item {item_id!r} not found in {manifest_path}. "
        f"Examples: {available}"
    )


def write_jsonl(
    path: Path,
    rows: Iterable[Dict[str, Any]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(
                json.dumps(row, ensure_ascii=False) + "\n"
            )


def write_csv(
    path: Path,
    rows: Sequence[Dict[str, Any]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    if not rows:
        path.write_text("", encoding="utf-8")
        return

    fields: List[str] = []

    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)

    with path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fields,
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)


def is_within(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except Exception:
        return False


def load_npy_value(path: Path) -> Any:
    return unwrap(np.load(path, allow_pickle=True))


def choose_keyed_value(
    payload: Any,
    image_path: Path,
) -> Any:
    payload = unwrap(payload)

    if not isinstance(payload, dict):
        return payload

    keys = (
        image_path.name,
        image_path.stem,
        str(image_path.name),
        str(image_path.stem),
    )

    for key in keys:
        if key in payload:
            return unwrap(payload[key])

    normalized_stem = norm_text(image_path.stem)

    for key, value in payload.items():
        if norm_text(key) == normalized_stem:
            return unwrap(value)

    if len(payload) == 1:
        return unwrap(next(iter(payload.values())))

    raise KeyError(
        f"Could not identify image {image_path.name} in artifact. "
        f"Example keys: {list(payload)[:10]}"
    )


def mask_bbox(mask: np.ndarray) -> List[int]:
    ys, xs = np.where(mask)

    if len(xs) == 0:
        return [0, 0, 1, 1]

    return [
        int(xs.min()),
        int(ys.min()),
        int(xs.max()) + 1,
        int(ys.max()) + 1,
    ]


def normalize_mask(
    value: Any,
    height: int,
    width: int,
) -> np.ndarray:
    value = unwrap(value)

    if isinstance(value, dict):
        for key in ("segmentation", "mask", "binary_mask"):
            if key in value:
                value = value[key]
                break

    mask = to_numpy(value).squeeze().astype(bool)

    if mask.ndim != 2:
        raise ValueError(
            f"Expected 2-D mask, received shape {mask.shape}"
        )

    if mask.shape != (height, width):
        mask = cv2.resize(
            mask.astype(np.uint8),
            (width, height),
            interpolation=cv2.INTER_NEAREST,
        ).astype(bool)

    return mask


def load_sam_proposals(
    sam_path: Path,
    image_path: Path,
    height: int,
    width: int,
) -> List[Dict[str, Any]]:
    selected = choose_keyed_value(
        load_npy_value(sam_path),
        image_path,
    )

    records = as_list(selected)
    proposals: List[Dict[str, Any]] = []

    for index, record in enumerate(records):
        record = unwrap(record)

        try:
            mask = normalize_mask(
                record,
                height,
                width,
            )
        except Exception as exc:
            raise RuntimeError(
                f"Could not load SAM mask {index} from {sam_path}"
            ) from exc

        if not mask.any():
            continue

        proposals.append(
            {
                "proposal_id": f"sam_{index:04d}",
                "source": "sam",
                "source_kind": "sam_existing_glip_recovered",
                "source_index": index,
                "semantic_category": None,
                "mask": mask,
                "area": int(mask.sum()),
                "bbox": mask_bbox(mask),
                "original_artifact": str(sam_path),
            }
        )

    return proposals


def load_oneformer_proposals(
    oneformer_path: Path,
    image_path: Path,
    height: int,
    width: int,
) -> List[Dict[str, Any]]:
    selected = choose_keyed_value(
        load_npy_value(oneformer_path),
        image_path,
    )
    selected = unwrap(selected)

    proposals: List[Dict[str, Any]] = []

    # Also support already-converted SAM-style records.
    if isinstance(selected, list) and selected and isinstance(
        unwrap(selected[0]),
        dict,
    ) and any(
        key in unwrap(selected[0])
        for key in ("segmentation", "mask", "binary_mask")
    ):
        for index, record in enumerate(selected):
            record = unwrap(record)
            mask = normalize_mask(
                record,
                height,
                width,
            )

            if not mask.any():
                continue

            proposals.append(
                {
                    "proposal_id": f"oneformer_{index:04d}",
                    "source": "oneformer",
                    "source_kind": (
                        "oneformer_existing_glip_recovered"
                    ),
                    "source_index": index,
                    "semantic_category": record.get(
                        "category",
                        record.get("category_id"),
                    ),
                    "mask": mask,
                    "area": int(mask.sum()),
                    "bbox": mask_bbox(mask),
                    "original_artifact": str(oneformer_path),
                }
            )

        return proposals

    selected_list = as_list(selected)

    if len(selected_list) != 2:
        raise TypeError(
            "Expected OneFormer value as "
            "(panoptic_id_map, segment_metadata), "
            f"received type={type(selected)}"
        )

    total_mask = to_numpy(selected_list[0]).squeeze()
    categories = as_list(selected_list[1])

    if total_mask.ndim != 2:
        raise ValueError(
            f"OneFormer map must be 2-D, shape={total_mask.shape}"
        )

    if total_mask.shape != (height, width):
        total_mask = cv2.resize(
            total_mask.astype(np.int32),
            (width, height),
            interpolation=cv2.INTER_NEAREST,
        )

    for index, category in enumerate(categories):
        category = unwrap(category)

        if not isinstance(category, dict):
            continue

        segment_id = int(category["id"])
        mask = total_mask == segment_id

        if not mask.any():
            continue

        semantic_category = (
            category.get("category")
            or category.get("category_name")
            or category.get("label")
            or category.get("category_id")
        )

        proposals.append(
            {
                "proposal_id": f"oneformer_{index:04d}",
                "source": "oneformer",
                "source_kind": (
                    "oneformer_existing_glip_recovered"
                ),
                "source_index": index,
                "segment_id": segment_id,
                "category_id": category.get("category_id"),
                "semantic_category": semantic_category,
                "mask": mask.astype(bool),
                "area": int(mask.sum()),
                "bbox": mask_bbox(mask),
                "original_artifact": str(oneformer_path),
            }
        )

    return proposals


def label_matches(
    entity: Any,
    target: Any,
) -> bool:
    entity_norm = norm_text(entity)
    target_norm = norm_text(target)

    if not entity_norm or not target_norm:
        return False

    if entity_norm == target_norm:
        return True

    if compact_text(entity) == compact_text(target):
        return True

    if entity_norm in target_norm or target_norm in entity_norm:
        return True

    entity_tokens = entity_norm.split()
    target_tokens = target_norm.split()

    return bool(
        entity_tokens
        and target_tokens
        and entity_tokens[-1] == target_tokens[-1]
    )


def phrase_matches_any(
    phrase: str,
    hints: Sequence[str],
) -> bool:
    normalized_phrase = norm_text(phrase)

    for hint in hints:
        normalized_hint = norm_text(hint)

        if not normalized_hint:
            continue

        if (
            normalized_phrase == normalized_hint
            or normalized_hint in normalized_phrase
            or normalized_phrase in normalized_hint
        ):
            return True

    return False


def normalize_boxes(value: Any) -> List[List[float]]:
    value = unwrap(value)

    if value is None:
        return []

    try:
        array = np.asarray(value, dtype=np.float32)

        if array.ndim == 1 and array.size >= 4:
            return [
                [float(v) for v in array[:4].tolist()]
            ]

        if array.ndim >= 2 and array.shape[-1] >= 4:
            flattened = array.reshape(-1, array.shape[-1])

            return [
                [float(v) for v in row[:4].tolist()]
                for row in flattened
            ]
    except Exception:
        pass

    boxes: List[List[float]] = []

    for child in as_list(value):
        boxes.extend(normalize_boxes(child))

    return boxes


def normalize_scores(value: Any) -> List[float]:
    value = unwrap(value)

    if value is None:
        return []

    try:
        return [
            float(item)
            for item in np.asarray(
                value,
                dtype=np.float32,
            ).reshape(-1).tolist()
        ]
    except Exception:
        return [
            as_float(item)
            for item in as_list(value)
        ]


def select_caption_entry(
    payload: Dict[str, Any],
    caption: str,
) -> Tuple[str, Dict[str, Any], List[Dict[str, Any]]]:
    if "grounded_phrases" in payload:
        return "<direct-entry>", payload, []

    target = norm_text(caption)
    target_tokens = set(target.split())

    scored: List[Tuple[float, str]] = []
    audit: List[Dict[str, Any]] = []

    for key in payload:
        normalized_key = norm_text(key)
        key_tokens = set(normalized_key.split())

        exact = 1.0 if normalized_key == target else 0.0
        containment = (
            0.80
            if target and (
                target in normalized_key
                or normalized_key in target
            )
            else 0.0
        )
        token_overlap = (
            len(key_tokens & target_tokens)
            / max(1, len(key_tokens | target_tokens))
        )

        score = max(exact, containment, token_overlap)

        scored.append((score, str(key)))
        audit.append(
            {
                "caption_key": str(key),
                "caption_match_score": score,
            }
        )

    if not scored:
        raise RuntimeError("Empty GLIP artifact")

    scored.sort(key=lambda item: (-item[0], item[1]))
    best_score, best_key = scored[0]

    if best_score <= 0 and len(payload) != 1:
        raise RuntimeError(
            f"Could not match caption {caption!r}; "
            f"available keys={list(payload)[:20]}"
        )

    entry = unwrap(payload[best_key])

    if not isinstance(entry, dict):
        raise TypeError(
            f"Selected GLIP entry is not a dict: {type(entry)}"
        )

    return best_key, entry, audit


def extract_independent_glip_evidence(
    glip_path: Path,
    caption: str,
    subject: str,
    obj: str,
    subject_entity_aliases: Sequence[str],
    object_entity_aliases: Sequence[str],
    subject_phrase_hints: Sequence[str],
    object_phrase_hints: Sequence[str],
    min_glip_score: float,
) -> Tuple[
    Dict[str, List[Dict[str, Any]]],
    List[Dict[str, Any]],
    str,
    List[Dict[str, Any]],
]:
    payload = load_npy_value(glip_path)

    if not isinstance(payload, dict):
        raise TypeError(
            f"GLIP artifact must contain a dict: {glip_path}"
        )

    caption_key, entry, caption_audit = (
        select_caption_entry(payload, caption)
    )

    phrases = as_list(entry.get("grounded_phrases"))
    entities_all = entry.get("grounded_phrase_entities")
    bboxes_all = entry.get("grounded_bboxes")
    scores_all = entry.get("grounded_scores")

    evidence: Dict[str, List[Dict[str, Any]]] = {
        "subject": [],
        "object": [],
    }
    inventory: List[Dict[str, Any]] = []

    same_role_label = (
        norm_text(subject) == norm_text(obj)
        or compact_text(subject) == compact_text(obj)
    )

    for phrase_index, phrase_value in enumerate(phrases):
        phrase = str(phrase_value)

        entities = [
            str(value)
            for value in as_list(
                nested_get(entities_all, phrase_index)
            )
        ]

        subject_entity_hit = any(
            any(
                label_matches(entity, alias)
                for alias in subject_entity_aliases
            )
            for entity in entities
        )
        object_entity_hit = any(
            any(
                label_matches(entity, alias)
                for alias in object_entity_aliases
            )
            for entity in entities
        )

        subject_phrase_hit = phrase_matches_any(
            phrase,
            subject_phrase_hints,
        )
        object_phrase_hit = phrase_matches_any(
            phrase,
            object_phrase_hints,
        )

        if same_role_label:
            if subject_phrase_hit and not object_phrase_hit:
                phrase_kind = "independent_subject"
            elif object_phrase_hit and not subject_phrase_hit:
                phrase_kind = "independent_object"
            else:
                phrase_kind = "ambiguous_same_label"
        elif subject_entity_hit and object_entity_hit:
            phrase_kind = "relation_phrase"
        elif subject_entity_hit:
            phrase_kind = "independent_subject"
        elif object_entity_hit:
            phrase_kind = "independent_object"
        else:
            phrase_kind = "other"

        phrase_detection_count = 0

        for entity_index, entity in enumerate(entities):
            role = ""

            if phrase_kind == "independent_subject" and any(
                label_matches(entity, alias)
                for alias in subject_entity_aliases
            ):
                role = "subject"

            elif phrase_kind == "independent_object" and any(
                label_matches(entity, alias)
                for alias in object_entity_aliases
            ):
                role = "object"

            if not role:
                continue

            boxes = normalize_boxes(
                nested_get(
                    bboxes_all,
                    phrase_index,
                    entity_index,
                )
            )
            scores = normalize_scores(
                nested_get(
                    scores_all,
                    phrase_index,
                    entity_index,
                )
            )

            for box_index, box in enumerate(boxes):
                score = (
                    scores[box_index]
                    if box_index < len(scores)
                    else 0.0
                )

                if score < min_glip_score:
                    continue

                evidence_id = (
                    f"{role}_p{phrase_index:03d}"
                    f"_e{entity_index:02d}"
                    f"_b{box_index:03d}"
                )

                evidence[role].append(
                    {
                        "evidence_id": evidence_id,
                        "role": role,
                        "phrase_index": phrase_index,
                        "entity_index": entity_index,
                        "box_index": box_index,
                        "phrase": phrase,
                        "entity": entity,
                        "box": box,
                        "glip_score": float(score),
                        "phrase_kind": phrase_kind,
                    }
                )
                phrase_detection_count += 1

        inventory.append(
            {
                "phrase_index": phrase_index,
                "phrase": phrase,
                "entities": " | ".join(entities),
                "phrase_kind": phrase_kind,
                "independent_evidence_detections": (
                    phrase_detection_count
                ),
                "used_for_candidate_admission": (
                    phrase_kind
                    in {
                        "independent_subject",
                        "independent_object",
                    }
                ),
            }
        )

    return evidence, inventory, caption_key, caption_audit


def box_area(box: Sequence[float]) -> float:
    return max(0.0, box[2] - box[0]) * max(
        0.0,
        box[3] - box[1],
    )


def box_iou(
    first: Sequence[float],
    second: Sequence[float],
) -> float:
    x0 = max(first[0], second[0])
    y0 = max(first[1], second[1])
    x1 = min(first[2], second[2])
    y1 = min(first[3], second[3])

    intersection = max(0.0, x1 - x0) * max(
        0.0,
        y1 - y0,
    )
    union = box_area(first) + box_area(second) - intersection

    return intersection / union if union > 0 else 0.0


def mask_box_features(
    proposal: Dict[str, Any],
    raw_box: Sequence[float],
) -> Dict[str, float]:
    mask = proposal["mask"]
    height, width = mask.shape

    x0 = max(
        0,
        min(width, int(math.floor(raw_box[0]))),
    )
    y0 = max(
        0,
        min(height, int(math.floor(raw_box[1]))),
    )
    x1 = max(
        0,
        min(width, int(math.ceil(raw_box[2]))),
    )
    y1 = max(
        0,
        min(height, int(math.ceil(raw_box[3]))),
    )

    inside_pixels = (
        int(mask[y0:y1, x0:x1].sum())
        if x1 > x0 and y1 > y0
        else 0
    )

    mask_area = max(1, int(proposal["area"]))
    grounded_box_area = max(
        1,
        (x1 - x0) * (y1 - y0),
    )

    mask_inside_box_ratio = inside_pixels / mask_area
    box_filled_by_mask_ratio = (
        inside_pixels / grounded_box_area
    )

    bbox_iou = box_iou(
        proposal["bbox"],
        [x0, y0, x1, y1],
    )

    proposal_bbox = proposal["bbox"]
    center_x = (
        proposal_bbox[0] + proposal_bbox[2]
    ) / 2.0
    center_y = (
        proposal_bbox[1] + proposal_bbox[3]
    ) / 2.0

    center_inside = float(
        x0 <= center_x <= x1
        and y0 <= center_y <= y1
    )

    spatial_score = (
        0.50 * mask_inside_box_ratio
        + 0.25 * bbox_iou
        + 0.15 * min(1.0, box_filled_by_mask_ratio)
        + 0.10 * center_inside
    )

    return {
        "mask_inside_box_ratio": float(
            mask_inside_box_ratio
        ),
        "box_filled_by_mask_ratio": float(
            box_filled_by_mask_ratio
        ),
        "mask_bbox_box_iou": float(bbox_iou),
        "mask_center_inside_box": float(center_inside),
        "spatial_support_score": float(spatial_score),
    }


def build_role_candidates(
    role: str,
    proposals: Sequence[Dict[str, Any]],
    evidence: Sequence[Dict[str, Any]],
    output_root: Path,
    top_per_box: int,
    fallback_per_box: int,
    max_candidates: int,
    min_mask_inside_box: float,
    min_mask_bbox_iou: float,
    min_box_fill: float,
) -> Tuple[
    List[Dict[str, Any]],
    List[Dict[str, Any]],
]:
    aggregated: Dict[str, Dict[str, Any]] = {}
    audit: List[Dict[str, Any]] = []

    for evidence_row in evidence:
        scored: List[
            Tuple[
                float,
                Dict[str, Any],
                Dict[str, float],
                bool,
            ]
        ] = []

        for proposal in proposals:
            features = mask_box_features(
                proposal,
                evidence_row["box"],
            )

            admitted = bool(
                features["mask_inside_box_ratio"]
                >= min_mask_inside_box
                or features["mask_bbox_box_iou"]
                >= min_mask_bbox_iou
                or (
                    features["mask_center_inside_box"] > 0
                    and features[
                        "box_filled_by_mask_ratio"
                    ]
                    >= min_box_fill
                )
            )

            combined_score = (
                0.80 * features["spatial_support_score"]
                + 0.20 * evidence_row["glip_score"]
            )

            scored.append(
                (
                    combined_score,
                    proposal,
                    features,
                    admitted,
                )
            )

        admitted_rows = [
            row for row in scored if row[3]
        ]
        admitted_rows.sort(
            key=lambda row: (
                -row[0],
                row[1]["proposal_id"],
            )
        )

        fallback_used = False

        if admitted_rows:
            selected = admitted_rows[:top_per_box]
        else:
            fallback_used = True
            scored.sort(
                key=lambda row: (
                    -row[0],
                    row[1]["proposal_id"],
                )
            )
            selected = scored[:fallback_per_box]

        selected_ids = {
            row[1]["proposal_id"]
            for row in selected
        }

        for (
            combined_score,
            proposal,
            features,
            admitted,
        ) in scored:
            audit.append(
                {
                    "role": role,
                    "evidence_id": evidence_row["evidence_id"],
                    "phrase": evidence_row["phrase"],
                    "entity": evidence_row["entity"],
                    "glip_score": evidence_row[
                        "glip_score"
                    ],
                    "grounding_box": json.dumps(
                        evidence_row["box"]
                    ),
                    "proposal_id": proposal["proposal_id"],
                    "proposal_source": proposal["source"],
                    "proposal_source_index": proposal[
                        "source_index"
                    ],
                    "semantic_category": proposal.get(
                        "semantic_category"
                    ),
                    **features,
                    "combined_entity_score": (
                        combined_score
                    ),
                    "passed_admission_rule": admitted,
                    "selected_for_grounding_box": (
                        proposal["proposal_id"]
                        in selected_ids
                    ),
                    "fallback_used_for_grounding_box": (
                        fallback_used
                    ),
                }
            )

        for (
            combined_score,
            proposal,
            features,
            admitted,
        ) in selected:
            proposal_id = proposal["proposal_id"]

            support = {
                "evidence_id": evidence_row["evidence_id"],
                "phrase": evidence_row["phrase"],
                "entity": evidence_row["entity"],
                "grounding_box": evidence_row["box"],
                "glip_score": evidence_row["glip_score"],
                "admission_rule_passed": admitted,
                "fallback_used": fallback_used,
                **features,
                "combined_entity_score": combined_score,
            }

            if proposal_id not in aggregated:
                aggregated[proposal_id] = {
                    **proposal,
                    "role": role,
                    "supports": [support],
                    "entity_score": float(combined_score),
                    "recovery_score": float(
                        features["spatial_support_score"]
                    ),
                    "glip_score": float(
                        evidence_row["glip_score"]
                    ),
                }
            else:
                current = aggregated[proposal_id]
                current["supports"].append(support)

                if combined_score > current["entity_score"]:
                    current["entity_score"] = float(
                        combined_score
                    )
                    current["recovery_score"] = float(
                        features[
                            "spatial_support_score"
                        ]
                    )
                    current["glip_score"] = float(
                        evidence_row["glip_score"]
                    )

    ordered = sorted(
        aggregated.values(),
        key=lambda row: (
            -as_float(row["entity_score"]),
            row["proposal_id"],
        ),
    )[:max_candidates]

    role_code = "s" if role == "subject" else "o"
    mask_dir = output_root / "raw_candidate_masks" / role
    mask_dir.mkdir(parents=True, exist_ok=True)

    retained: List[Dict[str, Any]] = []

    for rank, candidate in enumerate(ordered):
        candidate_id = f"raw_{role_code}{rank:03d}"
        mask_path = mask_dir / f"{candidate_id}.npy"

        np.save(
            mask_path,
            candidate["mask"].astype(bool),
        )

        retained.append(
            {
                "candidate_id": candidate_id,
                "role": role,
                "requested_label": "",
                "proposal_id": candidate["proposal_id"],
                "source": candidate["source"],
                "source_kind": candidate["source_kind"],
                "source_index": candidate["source_index"],
                "semantic_category": candidate.get(
                    "semantic_category"
                ),
                "mask_path": str(mask_path),
                "original_mask_path": (
                    f"{candidate['original_artifact']}"
                    f"::proposal={candidate['proposal_id']}"
                ),
                "area": candidate["area"],
                "bbox": candidate["bbox"],
                "entity_score": candidate["entity_score"],
                "recovery_score": candidate[
                    "recovery_score"
                ],
                "glip_score": candidate["glip_score"],
                "support_count": len(
                    candidate["supports"]
                ),
                "supports": candidate["supports"],
            }
        )

    retained_proposal_ids = {
        row["proposal_id"] for row in retained
    }

    for row in audit:
        row["retained_as_role_candidate"] = (
            row["proposal_id"]
            in retained_proposal_ids
        )

    return retained, audit



def best_proposal_scores(
    audit_rows: Sequence[Dict[str, Any]],
) -> Dict[str, float]:
    """Return the strongest role score observed for every proposal."""
    result: Dict[str, float] = {}

    for row in audit_rows:
        proposal_id = str(row["proposal_id"])
        score = as_float(
            row.get("combined_entity_score"),
            float("-inf"),
        )

        if proposal_id not in result or score > result[proposal_id]:
            result[proposal_id] = score

    return result


def load_saved_candidate_mask(
    row: Dict[str, Any],
) -> np.ndarray:
    mask = np.load(
        str(row["mask_path"]),
        allow_pickle=True,
    )

    mask = unwrap(mask)
    mask = np.asarray(mask).squeeze().astype(bool)

    if mask.ndim != 2:
        raise ValueError(
            f"Expected 2-D candidate mask: "
            f"{row.get('mask_path')}, shape={mask.shape}"
        )

    return mask


def candidate_overlap_metrics(
    first: np.ndarray,
    second: np.ndarray,
) -> Dict[str, float]:
    intersection = int(
        np.logical_and(first, second).sum()
    )
    first_area = int(first.sum())
    second_area = int(second.sum())
    union = first_area + second_area - intersection

    first_y, first_x = np.where(first)
    second_y, second_x = np.where(second)

    if len(first_x):
        first_center_x = float(first_x.mean())
        first_center_y = float(first_y.mean())
    else:
        first_center_x = first_center_y = 0.0

    if len(second_x):
        second_center_x = float(second_x.mean())
        second_center_y = float(second_y.mean())
    else:
        second_center_x = second_center_y = 0.0

    height, width = first.shape
    diagonal = max(
        1.0,
        math.hypot(width, height),
    )

    return {
        "mask_iou": intersection / max(1, union),
        "first_contained_in_second": (
            intersection / max(1, first_area)
        ),
        "second_contained_in_first": (
            intersection / max(1, second_area)
        ),
        "area_ratio": (
            min(first_area, second_area)
            / max(1, max(first_area, second_area))
        ),
        "normalized_center_distance": (
            math.hypot(
                first_center_x - second_center_x,
                first_center_y - second_center_y,
            )
            / diagonal
        ),
    }


def strict_cross_role_duplicate(
    metrics: Dict[str, float],
    duplicate_iou: float,
    duplicate_containment: float,
    duplicate_area_ratio: float,
    duplicate_center: float,
) -> Tuple[bool, str]:
    if metrics["mask_iou"] >= duplicate_iou:
        return True, "cross_role_candidate_iou"

    if (
        metrics["first_contained_in_second"]
        >= duplicate_containment
        and metrics["second_contained_in_first"]
        >= duplicate_containment
        and metrics["area_ratio"]
        >= duplicate_area_ratio
        and metrics["normalized_center_distance"]
        <= duplicate_center
    ):
        return (
            True,
            "cross_role_candidate_bidirectional_containment",
        )

    return False, ""


NO_VALID_DISTINCT_PAIR_STATUS = "no_valid_distinct_subject_object_pair"
NO_VALID_DISTINCT_PAIR_REASON = "no_valid_distinct_subject_object_pair"


class NoValidDistinctSubjectObjectPair(RuntimeError):
    def __init__(self, reason_code: str, stats: Dict[str, Any]):
        super().__init__(
            "Balanced fallback could not find any distinct, "
            "non-duplicate subject-object seed pair"
        )
        self.reason_code = reason_code
        self.stats = dict(stats)


def reconcile_exclusive_roles(
    subject_candidates: Sequence[Dict[str, Any]],
    object_candidates: Sequence[Dict[str, Any]],
    subject_audit: Sequence[Dict[str, Any]],
    object_audit: Sequence[Dict[str, Any]],
    min_role_margin: float,
    duplicate_iou: float,
    duplicate_containment: float,
    duplicate_area_ratio: float,
    duplicate_center: float,
    max_candidates_per_role: int,
) -> Tuple[
    List[Dict[str, Any]],
    List[Dict[str, Any]],
    List[Dict[str, Any]],
    List[Dict[str, Any]],
    List[Dict[str, Any]],
    Dict[str, int],
]:
    """Assign every proposal to at most one semantic role.

    Role support is calculated independently from subject and object
    GLIP boxes. Proposals whose role scores are too close are excluded.
    Strict near-identical cross-source conflicts are then retained only
    in the role with stronger evidence.
    """
    subject_by_proposal = {
        str(row["proposal_id"]): dict(row)
        for row in subject_candidates
    }
    object_by_proposal = {
        str(row["proposal_id"]): dict(row)
        for row in object_candidates
    }

    subject_scores = best_proposal_scores(subject_audit)
    object_scores = best_proposal_scores(object_audit)

    proposal_ids = sorted(
        set(subject_by_proposal)
        | set(object_by_proposal)
        | set(subject_scores)
        | set(object_scores)
    )

    assigned_subjects: List[Dict[str, Any]] = []
    assigned_objects: List[Dict[str, Any]] = []
    assignment_audit: List[Dict[str, Any]] = []
    ambiguous_rows: List[Dict[str, Any]] = []

    exact_cross_role_proposals = 0

    for proposal_id in proposal_ids:
        subject_score = as_float(
            subject_scores.get(proposal_id),
            0.0,
        )
        object_score = as_float(
            object_scores.get(proposal_id),
            0.0,
        )

        role_margin = subject_score - object_score
        absolute_margin = abs(role_margin)

        in_subject_pool = (
            proposal_id in subject_by_proposal
        )
        in_object_pool = (
            proposal_id in object_by_proposal
        )

        if in_subject_pool and in_object_pool:
            exact_cross_role_proposals += 1

        assigned_role = ""
        reason = ""

        if absolute_margin < min_role_margin:
            assigned_role = "ambiguous_excluded"
            reason = "role_margin_below_threshold"

            template = (
                subject_by_proposal.get(proposal_id)
                or object_by_proposal.get(proposal_id)
                or {}
            )

            ambiguous_rows.append(
                {
                    "proposal_id": proposal_id,
                    "source": template.get("source"),
                    "source_index": template.get(
                        "source_index"
                    ),
                    "semantic_category": template.get(
                        "semantic_category"
                    ),
                    "subject_score": subject_score,
                    "object_score": object_score,
                    "role_margin": role_margin,
                    "absolute_role_margin": absolute_margin,
                    "reason": reason,
                }
            )

        elif role_margin > 0:
            if in_subject_pool:
                assigned_role = "subject"

                candidate = dict(
                    subject_by_proposal[proposal_id]
                )
                candidate.update(
                    {
                        "subject_role_score": subject_score,
                        "object_role_score": object_score,
                        "role_margin": role_margin,
                        "absolute_role_margin": absolute_margin,
                        "assigned_role": "subject",
                    }
                )
                assigned_subjects.append(candidate)
            else:
                assigned_role = (
                    "subject_preferred_but_not_admitted"
                )
                reason = (
                    "proposal_not_available_in_subject_pool"
                )

        else:
            if in_object_pool:
                assigned_role = "object"

                candidate = dict(
                    object_by_proposal[proposal_id]
                )
                candidate.update(
                    {
                        "subject_role_score": subject_score,
                        "object_role_score": object_score,
                        "role_margin": role_margin,
                        "absolute_role_margin": absolute_margin,
                        "assigned_role": "object",
                    }
                )
                assigned_objects.append(candidate)
            else:
                assigned_role = (
                    "object_preferred_but_not_admitted"
                )
                reason = (
                    "proposal_not_available_in_object_pool"
                )

        assignment_audit.append(
            {
                "proposal_id": proposal_id,
                "source": (
                    subject_by_proposal.get(
                        proposal_id,
                        object_by_proposal.get(
                            proposal_id,
                            {},
                        ),
                    ).get("source")
                ),
                "in_subject_candidate_pool": (
                    in_subject_pool
                ),
                "in_object_candidate_pool": (
                    in_object_pool
                ),
                "subject_score": subject_score,
                "object_score": object_score,
                "role_margin": role_margin,
                "absolute_role_margin": absolute_margin,
                "assigned_role": assigned_role,
                "reason": reason,
            }
        )

    # --------------------------------------------------------------
    # Resolve near-identical masks from different proposal sources.
    # --------------------------------------------------------------
    potential_conflicts: List[Dict[str, Any]] = []

    subject_mask_cache = {
        row["candidate_id"]:
        load_saved_candidate_mask(row)
        for row in assigned_subjects
    }
    object_mask_cache = {
        row["candidate_id"]:
        load_saved_candidate_mask(row)
        for row in assigned_objects
    }

    for subject in assigned_subjects:
        subject_mask = subject_mask_cache[
            subject["candidate_id"]
        ]

        for obj in assigned_objects:
            object_mask = object_mask_cache[
                obj["candidate_id"]
            ]

            metrics = candidate_overlap_metrics(
                subject_mask,
                object_mask,
            )

            duplicate, duplicate_reason = (
                strict_cross_role_duplicate(
                    metrics,
                    duplicate_iou,
                    duplicate_containment,
                    duplicate_area_ratio,
                    duplicate_center,
                )
            )

            if not duplicate:
                continue

            similarity = max(
                metrics["mask_iou"],
                min(
                    metrics[
                        "first_contained_in_second"
                    ],
                    metrics[
                        "second_contained_in_first"
                    ],
                ),
            )

            potential_conflicts.append(
                {
                    "subject_candidate_id": subject[
                        "candidate_id"
                    ],
                    "object_candidate_id": obj[
                        "candidate_id"
                    ],
                    "subject_proposal_id": subject[
                        "proposal_id"
                    ],
                    "object_proposal_id": obj[
                        "proposal_id"
                    ],
                    "subject_source": subject["source"],
                    "object_source": obj["source"],
                    "subject_role_certainty": (
                        subject[
                            "absolute_role_margin"
                        ]
                    ),
                    "object_role_certainty": (
                        obj[
                            "absolute_role_margin"
                        ]
                    ),
                    "subject_entity_score": as_float(
                        subject.get("entity_score")
                    ),
                    "object_entity_score": as_float(
                        obj.get("entity_score")
                    ),
                    "duplicate_reason": duplicate_reason,
                    "similarity": similarity,
                    **metrics,
                }
            )

    potential_conflicts.sort(
        key=lambda row: (
            -row["similarity"],
            row["subject_candidate_id"],
            row["object_candidate_id"],
        )
    )

    removed_subject_ids: set[str] = set()
    removed_object_ids: set[str] = set()
    resolved_conflicts: List[Dict[str, Any]] = []

    for conflict in potential_conflicts:
        subject_id = conflict["subject_candidate_id"]
        object_id = conflict["object_candidate_id"]

        if (
            subject_id in removed_subject_ids
            or object_id in removed_object_ids
        ):
            continue

        subject_priority = (
            conflict["subject_role_certainty"],
            conflict["subject_entity_score"],
            conflict["subject_proposal_id"],
        )
        object_priority = (
            conflict["object_role_certainty"],
            conflict["object_entity_score"],
            conflict["object_proposal_id"],
        )

        if subject_priority >= object_priority:
            removed_object_ids.add(object_id)
            kept_role = "subject"
            dropped_role = "object"
            dropped_candidate_id = object_id
        else:
            removed_subject_ids.add(subject_id)
            kept_role = "object"
            dropped_role = "subject"
            dropped_candidate_id = subject_id

        resolved_conflicts.append(
            {
                **conflict,
                "kept_role": kept_role,
                "dropped_role": dropped_role,
                "dropped_candidate_id": (
                    dropped_candidate_id
                ),
            }
        )

    assigned_subjects = [
        row
        for row in assigned_subjects
        if row["candidate_id"]
        not in removed_subject_ids
    ]
    assigned_objects = [
        row
        for row in assigned_objects
        if row["candidate_id"]
        not in removed_object_ids
    ]

    # Candidate limits are applied only after role reconciliation.
    assigned_subjects.sort(
        key=lambda row: (
            -as_float(row.get("entity_score")),
            -as_float(
                row.get("absolute_role_margin")
            ),
            str(row.get("candidate_id")),
        )
    )
    assigned_objects.sort(
        key=lambda row: (
            -as_float(row.get("entity_score")),
            -as_float(
                row.get("absolute_role_margin")
            ),
            str(row.get("candidate_id")),
        )
    )

    subject_before_cap = len(assigned_subjects)
    object_before_cap = len(assigned_objects)

    assigned_subjects = assigned_subjects[
        :max_candidates_per_role
    ]
    assigned_objects = assigned_objects[
        :max_candidates_per_role
    ]

    for rank, row in enumerate(assigned_subjects):
        row["role_candidate_rank"] = rank

    for rank, row in enumerate(assigned_objects):
        row["role_candidate_rank"] = rank

    stats = {
        "proposals_scored_for_roles": len(proposal_ids),
        "exact_proposals_seen_in_both_candidate_pools": (
            exact_cross_role_proposals
        ),
        "ambiguous_role_proposals_removed": len(
            ambiguous_rows
        ),
        "strict_cross_role_conflicts_resolved": len(
            resolved_conflicts
        ),
        "subject_candidates_before_cap": (
            subject_before_cap
        ),
        "object_candidates_before_cap": (
            object_before_cap
        ),
        "subject_candidates_after_cap": len(
            assigned_subjects
        ),
        "object_candidates_after_cap": len(
            assigned_objects
        ),
    }

    return (
        assigned_subjects,
        assigned_objects,
        assignment_audit,
        ambiguous_rows,
        resolved_conflicts,
        stats,
    )


def balanced_empty_role_fallback(
    subject_candidates: Sequence[Dict[str, Any]],
    object_candidates: Sequence[Dict[str, Any]],
    duplicate_iou: float,
    duplicate_containment: float,
    duplicate_area_ratio: float,
    duplicate_center: float,
    max_candidates_per_role: int,
) -> Tuple[
    List[Dict[str, Any]],
    List[Dict[str, Any]],
    List[Dict[str, Any]],
    Dict[str, Any],
]:
    """Recover non-empty exclusive role pools only when normal assignment fails.

    This fallback preserves:
      * separate subject and object proposal IDs;
      * strict cross-role duplicate rejection;
      * role-specific GLIP support;
      * the normal candidate cap.

    It does not change any successful normal-assignment item.
    """
    if not subject_candidates:
        raise NoValidDistinctSubjectObjectPair(
            "no_pre_reconciliation_subject_candidates",
            {
                "empty_role_balanced_fallback_used": 1,
                "fallback_subject_candidates": 0,
                "fallback_object_candidates": len(object_candidates),
                "fallback_seed_exact_pairs_rejected": 0,
                "fallback_seed_near_duplicate_pairs_rejected": 0,
                "fallback_total_combinations_checked": 0,
                "fallback_rejected_cross_role_iou_min": None,
                "fallback_rejected_cross_role_iou_max": None,
            },
        )

    if not object_candidates:
        raise NoValidDistinctSubjectObjectPair(
            "no_pre_reconciliation_object_candidates",
            {
                "empty_role_balanced_fallback_used": 1,
                "fallback_subject_candidates": len(subject_candidates),
                "fallback_object_candidates": 0,
                "fallback_seed_exact_pairs_rejected": 0,
                "fallback_seed_near_duplicate_pairs_rejected": 0,
                "fallback_total_combinations_checked": 0,
                "fallback_rejected_cross_role_iou_min": None,
                "fallback_rejected_cross_role_iou_max": None,
            },
        )

    subject_rows = [dict(row) for row in subject_candidates]
    object_rows = [dict(row) for row in object_candidates]

    subject_rows.sort(
        key=lambda row: (
            -as_float(row.get("entity_score")),
            str(row.get("proposal_id")),
        )
    )
    object_rows.sort(
        key=lambda row: (
            -as_float(row.get("entity_score")),
            str(row.get("proposal_id")),
        )
    )

    mask_cache: Dict[str, np.ndarray] = {}

    def get_mask(row: Dict[str, Any]) -> np.ndarray:
        candidate_id = str(row["candidate_id"])

        if candidate_id not in mask_cache:
            mask_cache[candidate_id] = load_saved_candidate_mask(row)

        return mask_cache[candidate_id]

    pair_cache: Dict[Tuple[str, str], Tuple[bool, str, Dict[str, float]]] = {}

    def pair_conflict(
        subject: Dict[str, Any],
        obj: Dict[str, Any],
    ) -> Tuple[bool, str, Dict[str, float]]:
        key = (
            str(subject["candidate_id"]),
            str(obj["candidate_id"]),
        )

        if key in pair_cache:
            return pair_cache[key]

        if str(subject["proposal_id"]) == str(obj["proposal_id"]):
            result = (
                True,
                "exact_cross_role_proposal_id",
                {
                    "mask_iou": 1.0,
                    "first_contained_in_second": 1.0,
                    "second_contained_in_first": 1.0,
                    "area_ratio": 1.0,
                    "normalized_center_distance": 0.0,
                },
            )
            pair_cache[key] = result
            return result

        metrics = candidate_overlap_metrics(
            get_mask(subject),
            get_mask(obj),
        )

        duplicate, reason = strict_cross_role_duplicate(
            metrics,
            duplicate_iou,
            duplicate_containment,
            duplicate_area_ratio,
            duplicate_center,
        )

        result = duplicate, reason, metrics
        pair_cache[key] = result
        return result

    # ----------------------------------------------------------------
    # Select the strongest balanced, distinct, non-duplicate seed pair.
    # The minimum of the two entity scores is prioritized so one strong
    # role cannot dominate a very weak opposite-role candidate.
    # ----------------------------------------------------------------
    seed_options: List[Dict[str, Any]] = []
    rejected_seed_exact = 0
    rejected_seed_duplicate = 0
    rejected_seed_ious: List[float] = []

    for subject in subject_rows:
        for obj in object_rows:
            conflict, reason, metrics = pair_conflict(subject, obj)

            if conflict:
                if reason == "exact_cross_role_proposal_id":
                    rejected_seed_exact += 1
                else:
                    rejected_seed_duplicate += 1
                if "mask_iou" in metrics:
                    rejected_seed_ious.append(float(metrics["mask_iou"]))
                continue

            subject_score = as_float(subject.get("entity_score"))
            object_score = as_float(obj.get("entity_score"))

            seed_options.append(
                {
                    "subject": subject,
                    "object": obj,
                    "balanced_score": min(
                        subject_score,
                        object_score,
                    ),
                    "combined_score": (
                        subject_score + object_score
                    ),
                    "subject_score": subject_score,
                    "object_score": object_score,
                    **metrics,
                }
            )

    if not seed_options:
        raise NoValidDistinctSubjectObjectPair(
            NO_VALID_DISTINCT_PAIR_REASON,
            {
                "empty_role_balanced_fallback_used": 1,
                "fallback_subject_candidates": 0,
                "fallback_object_candidates": 0,
                "fallback_seed_exact_pairs_rejected": (
                    rejected_seed_exact
                ),
                "fallback_seed_near_duplicate_pairs_rejected": (
                    rejected_seed_duplicate
                ),
                "fallback_total_combinations_checked": (
                    len(subject_rows) * len(object_rows)
                ),
                "fallback_rejected_cross_role_iou_min": (
                    min(rejected_seed_ious)
                    if rejected_seed_ious
                    else None
                ),
                "fallback_rejected_cross_role_iou_max": (
                    max(rejected_seed_ious)
                    if rejected_seed_ious
                    else None
                ),
            },
        )

    seed_options.sort(
        key=lambda row: (
            -row["balanced_score"],
            -row["combined_score"],
            row["normalized_center_distance"],
            str(row["subject"]["proposal_id"]),
            str(row["object"]["proposal_id"]),
        )
    )

    seed = seed_options[0]

    selected_subjects: List[Dict[str, Any]] = [
        dict(seed["subject"])
    ]
    selected_objects: List[Dict[str, Any]] = [
        dict(seed["object"])
    ]

    selected_subjects[0].update(
        {
            "assigned_role": "subject",
            "role_assignment_mode": (
                "balanced_empty_role_fallback_seed"
            ),
        }
    )
    selected_objects[0].update(
        {
            "assigned_role": "object",
            "role_assignment_mode": (
                "balanced_empty_role_fallback_seed"
            ),
        }
    )

    selected_subject_ids = {
        str(selected_subjects[0]["candidate_id"])
    }
    selected_object_ids = {
        str(selected_objects[0]["candidate_id"])
    }

    selected_subject_proposals = {
        str(selected_subjects[0]["proposal_id"])
    }
    selected_object_proposals = {
        str(selected_objects[0]["proposal_id"])
    }

    audit: List[Dict[str, Any]] = [
        {
            "selection_stage": "seed",
            "role": "subject",
            "candidate_id": selected_subjects[0]["candidate_id"],
            "proposal_id": selected_subjects[0]["proposal_id"],
            "source": selected_subjects[0].get("source"),
            "entity_score": as_float(
                selected_subjects[0].get("entity_score")
            ),
            "paired_seed_candidate_id": (
                selected_objects[0]["candidate_id"]
            ),
            "balanced_seed_score": seed["balanced_score"],
            "combined_seed_score": seed["combined_score"],
        },
        {
            "selection_stage": "seed",
            "role": "object",
            "candidate_id": selected_objects[0]["candidate_id"],
            "proposal_id": selected_objects[0]["proposal_id"],
            "source": selected_objects[0].get("source"),
            "entity_score": as_float(
                selected_objects[0].get("entity_score")
            ),
            "paired_seed_candidate_id": (
                selected_subjects[0]["candidate_id"]
            ),
            "balanced_seed_score": seed["balanced_score"],
            "combined_seed_score": seed["combined_score"],
        },
    ]

    rejected_fill_exact = 0
    rejected_fill_duplicate = 0

    def add_next_subject() -> bool:
        nonlocal rejected_fill_exact
        nonlocal rejected_fill_duplicate

        if len(selected_subjects) >= max_candidates_per_role:
            return False

        for row in subject_rows:
            candidate_id = str(row["candidate_id"])
            proposal_id = str(row["proposal_id"])

            if candidate_id in selected_subject_ids:
                continue

            if proposal_id in selected_object_proposals:
                rejected_fill_exact += 1
                continue

            compatible = True

            for obj in selected_objects:
                conflict, reason, _ = pair_conflict(row, obj)

                if conflict:
                    compatible = False

                    if reason == "exact_cross_role_proposal_id":
                        rejected_fill_exact += 1
                    else:
                        rejected_fill_duplicate += 1

                    break

            if not compatible:
                continue

            selected = dict(row)
            selected.update(
                {
                    "assigned_role": "subject",
                    "role_assignment_mode": (
                        "balanced_empty_role_fallback_fill"
                    ),
                }
            )

            selected_subjects.append(selected)
            selected_subject_ids.add(candidate_id)
            selected_subject_proposals.add(proposal_id)

            audit.append(
                {
                    "selection_stage": "fill",
                    "role": "subject",
                    "candidate_id": selected["candidate_id"],
                    "proposal_id": selected["proposal_id"],
                    "source": selected.get("source"),
                    "entity_score": as_float(
                        selected.get("entity_score")
                    ),
                }
            )

            return True

        return False

    def add_next_object() -> bool:
        nonlocal rejected_fill_exact
        nonlocal rejected_fill_duplicate

        if len(selected_objects) >= max_candidates_per_role:
            return False

        for row in object_rows:
            candidate_id = str(row["candidate_id"])
            proposal_id = str(row["proposal_id"])

            if candidate_id in selected_object_ids:
                continue

            if proposal_id in selected_subject_proposals:
                rejected_fill_exact += 1
                continue

            compatible = True

            for subject in selected_subjects:
                conflict, reason, _ = pair_conflict(subject, row)

                if conflict:
                    compatible = False

                    if reason == "exact_cross_role_proposal_id":
                        rejected_fill_exact += 1
                    else:
                        rejected_fill_duplicate += 1

                    break

            if not compatible:
                continue

            selected = dict(row)
            selected.update(
                {
                    "assigned_role": "object",
                    "role_assignment_mode": (
                        "balanced_empty_role_fallback_fill"
                    ),
                }
            )

            selected_objects.append(selected)
            selected_object_ids.add(candidate_id)
            selected_object_proposals.add(proposal_id)

            audit.append(
                {
                    "selection_stage": "fill",
                    "role": "object",
                    "candidate_id": selected["candidate_id"],
                    "proposal_id": selected["proposal_id"],
                    "source": selected.get("source"),
                    "entity_score": as_float(
                        selected.get("entity_score")
                    ),
                }
            )

            return True

        return False

    # Alternate roles so filling one role cannot consume every useful
    # proposal before the other role is considered.
    while True:
        changed = False

        if len(selected_objects) < max_candidates_per_role:
            changed = add_next_object() or changed

        if len(selected_subjects) < max_candidates_per_role:
            changed = add_next_subject() or changed

        if not changed:
            break

        if (
            len(selected_subjects) >= max_candidates_per_role
            and len(selected_objects) >= max_candidates_per_role
        ):
            break

    if not selected_subjects or not selected_objects:
        raise RuntimeError(
            "Balanced fallback still produced an empty role pool"
        )

    for rank, row in enumerate(selected_subjects):
        row["role_candidate_rank"] = rank

    for rank, row in enumerate(selected_objects):
        row["role_candidate_rank"] = rank

    stats: Dict[str, Any] = {
        "empty_role_balanced_fallback_used": 1,
        "fallback_seed_subject_candidate_id": (
            selected_subjects[0]["candidate_id"]
        ),
        "fallback_seed_object_candidate_id": (
            selected_objects[0]["candidate_id"]
        ),
        "fallback_seed_balanced_score": (
            seed["balanced_score"]
        ),
        "fallback_seed_combined_score": (
            seed["combined_score"]
        ),
        "fallback_subject_candidates": len(
            selected_subjects
        ),
        "fallback_object_candidates": len(
            selected_objects
        ),
        "fallback_seed_exact_pairs_rejected": (
            rejected_seed_exact
        ),
        "fallback_seed_near_duplicate_pairs_rejected": (
            rejected_seed_duplicate
        ),
        "fallback_fill_exact_conflicts_rejected": (
            rejected_fill_exact
        ),
        "fallback_fill_near_duplicate_conflicts_rejected": (
            rejected_fill_duplicate
        ),
    }

    return (
        selected_subjects,
        selected_objects,
        audit,
        stats,
    )

def make_candidate_contact_sheet(
    image_path: Path,
    rows: Sequence[Dict[str, Any]],
    output_path: Path,
    role: str,
) -> None:
    image = cv2.imread(str(image_path))

    if image is None:
        raise FileNotFoundError(image_path)

    if not rows:
        canvas = np.full(
            (300, 800, 3),
            255,
            dtype=np.uint8,
        )
        cv2.putText(
            canvas,
            f"No {role} candidates",
            (30, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (0, 0, 0),
            2,
        )
        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )
        cv2.imwrite(str(output_path), canvas)
        return

    tiles: List[np.ndarray] = []

    for row in rows:
        mask = np.load(row["mask_path"]).astype(bool)
        canvas = image.copy()

        color = (
            np.array([0, 0, 255], dtype=np.float32)
            if role == "subject"
            else np.array([255, 0, 0], dtype=np.float32)
        )

        canvas[mask] = (
            0.55 * canvas[mask]
            + 0.45 * color
        ).astype(np.uint8)

        contours, _ = cv2.findContours(
            mask.astype(np.uint8),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        cv2.drawContours(
            canvas,
            contours,
            -1,
            tuple(int(v) for v in color),
            2,
        )

        target_width = 400
        target_height = max(
            1,
            int(
                canvas.shape[0]
                * target_width
                / canvas.shape[1]
            ),
        )
        canvas = cv2.resize(
            canvas,
            (target_width, target_height),
        )

        header = np.full(
            (58, target_width, 3),
            255,
            dtype=np.uint8,
        )

        cv2.putText(
            header,
            (
                f"{row['candidate_id']} "
                f"{row['source']} "
                f"score={row['entity_score']:.3f}"
            ),
            (7, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            header,
            (
                f"proposal={row['proposal_id']} "
                f"support={row['support_count']}"
            ),
            (7, 44),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )

        tiles.append(np.vstack([header, canvas]))

    columns = 3
    rows_count = math.ceil(len(tiles) / columns)
    tile_height = max(tile.shape[0] for tile in tiles)

    sheet = np.full(
        (
            rows_count * tile_height,
            columns * 400,
            3,
        ),
        238,
        dtype=np.uint8,
    )

    for index, tile in enumerate(tiles):
        row_index, column_index = divmod(
            index,
            columns,
        )
        y0 = row_index * tile_height
        x0 = column_index * 400

        sheet[
            y0:y0 + tile.shape[0],
            x0:x0 + tile.shape[1],
        ] = tile

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    cv2.imwrite(
        str(output_path),
        sheet,
        [cv2.IMWRITE_JPEG_QUALITY, 92],
    )


def import_canonical_module(repo_root: Path) -> Any:
    script = (
        repo_root
        / "relcf/final_standard_bench/"
        / "relcf_113_clean_real_mask_recovery_pairs.py"
    )

    if not script.exists():
        raise FileNotFoundError(script)

    spec = importlib.util.spec_from_file_location(
        "relcf_113_canonical",
        script,
    )

    if spec is None or spec.loader is None:
        raise ImportError(f"Could not import {script}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


def build_raw_pairs(
    canonical: Any,
    subjects: Sequence[Dict[str, Any]],
    objects: Sequence[Dict[str, Any]],
    image_path: Path,
    caption: str,
    subject_label: str,
    relation: str,
    object_label: str,
    pipeline_item_id: str,
    depth_path: Optional[Path],
) -> List[Dict[str, Any]]:
    image = cv2.imread(str(image_path))

    if image is None:
        raise FileNotFoundError(image_path)

    height, width = image.shape[:2]

    depth = canonical.load_depth(
        str(depth_path) if depth_path else None,
        height,
        width,
    )

    rows: List[Dict[str, Any]] = []

    for subject in subjects:
        subject_mask = canonical.load_mask(
            subject["mask_path"]
        )

        for obj in objects:
            object_mask = canonical.load_mask(
                obj["mask_path"]
            )

            metrics = canonical.pair_metrics(
                subject_mask,
                object_mask,
                depth,
            )

            pair_key = (
                f"{subject['candidate_id']}_"
                f"{obj['candidate_id']}"
            )

            subject_entity_score = max(
                as_float(subject.get("entity_score")),
                as_float(subject.get("recovery_score")),
            )
            object_entity_score = max(
                as_float(obj.get("entity_score")),
                as_float(obj.get("recovery_score")),
            )

            rows.append(
                {
                    "pipeline_item_id": pipeline_item_id,
                    "pair_key": pair_key,
                    "subject_candidate_id": subject[
                        "candidate_id"
                    ],
                    "object_candidate_id": obj[
                        "candidate_id"
                    ],
                    "subject": subject_label,
                    "relation": relation,
                    "predicate": relation,
                    "object": object_label,
                    "caption": caption,
                    "image_path": str(image_path),
                    "subject_mask_path": subject[
                        "mask_path"
                    ],
                    "object_mask_path": obj["mask_path"],
                    "subject_source": subject["source"],
                    "object_source": obj["source"],
                    "subject_source_kind": subject[
                        "source_kind"
                    ],
                    "object_source_kind": obj[
                        "source_kind"
                    ],
                    "subject_entity_score": (
                        subject_entity_score
                    ),
                    "object_entity_score": (
                        object_entity_score
                    ),
                    "entity_pair_score": min(
                        subject_entity_score,
                        object_entity_score,
                    ),
                    **metrics,
                }
            )

    rows.sort(key=canonical.ranking_key)

    for rank, row in enumerate(rows):
        row["candidate_rank"] = rank

    return rows


def write_no_valid_distinct_pair_result(
    *,
    output_root: Path,
    args: argparse.Namespace,
    manifest_path: Path,
    image_path: Path,
    glip_path: Path,
    sam_path: Path,
    oneformer_path: Path,
    depth_path: Path | None,
    row: Dict[str, Any],
    caption: str,
    caption_key: str,
    subject_label: str,
    relation: str,
    object_label: str,
    evidence: Dict[str, List[Dict[str, Any]]],
    subject_candidates_before_role: Sequence[Dict[str, Any]],
    object_candidates_before_role: Sequence[Dict[str, Any]],
    subject_audit: Sequence[Dict[str, Any]],
    object_audit: Sequence[Dict[str, Any]],
    role_assignment_audit: Sequence[Dict[str, Any]],
    ambiguous_role_rows: Sequence[Dict[str, Any]],
    cross_role_conflicts: Sequence[Dict[str, Any]],
    role_stats: Dict[str, Any],
    fallback_error: NoValidDistinctSubjectObjectPair,
) -> None:
    """Write an explicit terminal data-level result without fabricating a pair."""
    fallback_stats = dict(fallback_error.stats)
    counts = {
        "independent_subject_glip_boxes": len(evidence["subject"]),
        "independent_object_glip_boxes": len(evidence["object"]),
        "pre_role_subject_candidates": len(
            subject_candidates_before_role
        ),
        "pre_role_object_candidates": len(
            object_candidates_before_role
        ),
        "normal_exclusive_subject_candidates": role_stats.get(
            "normal_exclusive_subject_candidates",
            role_stats.get("subject_candidates_after_cap", 0),
        ),
        "normal_exclusive_object_candidates": role_stats.get(
            "normal_exclusive_object_candidates",
            role_stats.get("object_candidates_after_cap", 0),
        ),
        "post_fallback_subject_candidates": 0,
        "post_fallback_object_candidates": 0,
        "raw_subject_candidates": 0,
        "raw_object_candidates": 0,
        "raw_subject_x_object_pairs": 0,
        **role_stats,
        **fallback_stats,
    }
    write_csv(output_root / "empty_role_fallback_audit.csv", [])
    write_csv(output_root / "role_assignment_audit.csv", role_assignment_audit)
    write_jsonl(output_root / "ambiguous_role_candidates.jsonl", ambiguous_role_rows)
    write_csv(output_root / "cross_role_candidate_conflicts.csv", cross_role_conflicts)
    write_jsonl(output_root / "retained_subject_candidates.jsonl", [])
    write_jsonl(output_root / "retained_object_candidates.jsonl", [])
    write_csv(output_root / "candidate_admission_audit.csv", subject_audit + object_audit)
    make_candidate_contact_sheet(
        image_path,
        [],
        output_root / "subject_candidates_contact_sheet.jpg",
        "subject",
    )
    make_candidate_contact_sheet(
        image_path,
        [],
        output_root / "object_candidates_contact_sheet.jpg",
        "object",
    )
    write_csv(output_root / "all_augmented_pair_metrics.csv", [])
    input_artifacts = {
        "manifest": manifest_path,
        "image_path": image_path,
        "glip_with_sam_path": glip_path,
        "sam_path": sam_path,
        "oneformer_path": oneformer_path,
        "depth_path": depth_path,
    }
    parameters = {
        "top_per_box": args.top_per_box,
        "fallback_per_box": args.fallback_per_box,
        "max_candidates_per_role": args.max_candidates_per_role,
        "min_glip_score": args.min_glip_score,
        "min_mask_inside_box": args.min_mask_inside_box,
        "min_mask_bbox_iou": args.min_mask_bbox_iou,
        "min_box_fill": args.min_box_fill,
        "min_role_margin": args.min_role_margin,
        "empty_role_fallback_candidates": args.empty_role_fallback_candidates,
        "cross_role_candidate_iou": args.cross_role_candidate_iou,
        "cross_role_candidate_containment": args.cross_role_candidate_containment,
        "cross_role_candidate_area_ratio": args.cross_role_candidate_area_ratio,
        "cross_role_candidate_center": args.cross_role_candidate_center,
    }
    configuration_hash, fingerprint_payload = (
        configuration_fingerprint_for_parameters(
            manifest_path,
            args.item_id,
            parameters,
        )
    )
    summary = {
        "pipeline_item_id": args.item_id,
        "relation_id": args.item_id,
        "relation_result_status": NO_VALID_DISTINCT_PAIR_STATUS,
        "terminal_result": True,
        "terminal_result_reason": fallback_error.reason_code,
        "data_level_terminal_result": True,
        "technical_failure": False,
        "duplicate_pair_fabricated": False,
        "caption": caption,
        "subject": subject_label,
        "relation": relation,
        "object": object_label,
        "relation_family": row.get("relation_family"),
        "caption_key_selected": caption_key,
        "manifest_row": row,
        "read_only_inputs": {
            key: str(path) if path is not None else None
            for key, path in input_artifacts.items()
        },
        "read_only_input_sha256": {
            key: sha256_file(path)
            for key, path in input_artifacts.items()
            if path is not None and path.is_file()
        },
        "generator_sha256": sha256_file(Path(__file__).resolve()),
        "configuration_fingerprint": configuration_hash,
        "fingerprint_payload": fingerprint_payload,
        "mask_loading_diagnostics": {
            "box_fallback_masks_created": 0,
        },
        "thresholds": parameters,
        "counts": counts,
        "outputs": {
            "glip_evidence": str(output_root / "glip_independent_evidence.jsonl"),
            "candidate_audit": str(output_root / "candidate_admission_audit.csv"),
            "subject_candidates": str(output_root / "retained_subject_candidates.jsonl"),
            "object_candidates": str(output_root / "retained_object_candidates.jsonl"),
            "all_pairs": str(output_root / "all_augmented_pair_metrics.csv"),
        },
    }
    (output_root / "recovery_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print("========== TERMINAL NO-PAIR RESULT ==========")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def legacy_main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument("--manifest", required=True)
    parser.add_argument("--item_id", required=True)
    parser.add_argument("--output_root", required=True)
    parser.add_argument(
        "--repo_root",
        default=os.environ.get("ORIGINAL_HIFI_ROOT", str(Path(__file__).resolve().parents[3] / "src" / "hifi_runtime")),
    )

    parser.add_argument(
        "--top_per_box",
        type=int,
        default=6,
    )
    parser.add_argument(
        "--fallback_per_box",
        type=int,
        default=3,
    )
    parser.add_argument(
        "--max_candidates_per_role",
        type=int,
        default=12,
    )
    parser.add_argument(
        "--min_glip_score",
        type=float,
        default=0.0,
    )
    parser.add_argument(
        "--min_mask_inside_box",
        type=float,
        default=0.35,
    )
    parser.add_argument(
        "--min_mask_bbox_iou",
        type=float,
        default=0.12,
    )
    parser.add_argument(
        "--min_box_fill",
        type=float,
        default=0.08,
    )

    parser.add_argument(
        "--min_role_margin",
        type=float,
        default=0.02,
    )
    parser.add_argument(
        "--cross_role_candidate_iou",
        type=float,
        default=0.85,
    )
    parser.add_argument(
        "--cross_role_candidate_containment",
        type=float,
        default=0.94,
    )
    parser.add_argument(
        "--cross_role_candidate_area_ratio",
        type=float,
        default=0.75,
    )
    parser.add_argument(
        "--cross_role_candidate_center",
        type=float,
        default=0.015,
    )

    parser.add_argument(
        "--empty_role_fallback_candidates",
        type=int,
        default=12,
    )

    parser.add_argument(
        "--allow_missing_depth",
        action="store_true",
    )
    parser.add_argument(
        "--force",
        action="store_true",
    )

    args = parser.parse_args()

    manifest_path = Path(args.manifest).resolve()
    repo_root = Path(args.repo_root).resolve()
    output_root = Path(args.output_root).resolve()

    row = select_manifest_row(
        manifest_path,
        args.item_id,
    )

    required_fields = (
        "image_path",
        "caption",
        "subject",
        "relation",
        "object",
        "glip_with_sam_path",
        "sam_path",
        "oneformer_path",
    )

    for field in required_fields:
        if not row.get(field):
            raise KeyError(
                f"Manifest row is missing required field: {field}"
            )

    image_path = Path(str(row["image_path"])).resolve()
    glip_path = Path(
        str(row["glip_with_sam_path"])
    ).resolve()
    sam_path = Path(str(row["sam_path"])).resolve()
    oneformer_path = Path(
        str(row["oneformer_path"])
    ).resolve()

    depth_path: Optional[Path] = None

    if row.get("depth_path"):
        candidate = Path(
            str(row["depth_path"])
        ).resolve()

        if candidate.exists():
            depth_path = candidate
        else:
            raise FileNotFoundError(candidate)

    for path in (
        manifest_path,
        image_path,
        glip_path,
        sam_path,
        oneformer_path,
    ):
        if not path.exists():
            raise FileNotFoundError(path)

    if depth_path is None and not args.allow_missing_depth:
        raise RuntimeError(
            "No depth_path was supplied. Add a real depth artifact "
            "to the manifest or pass --allow_missing_depth for the "
            "smoke test. Missing depth makes all depth differences 0."
        )

    protected_directories = {
        image_path.parent,
        glip_path.parent,
        sam_path.parent,
        oneformer_path.parent,
    }

    if depth_path:
        protected_directories.add(depth_path.parent)

    for source_directory in protected_directories:
        if (
            output_root == source_directory
            or is_within(output_root, source_directory)
        ):
            raise RuntimeError(
                "Refusing to write into a read-only artifact "
                f"directory: {source_directory}"
            )

    if output_root.exists():
        if not args.force:
            raise FileExistsError(
                f"Output exists: {output_root}; use --force"
            )
        shutil.rmtree(output_root)

    output_root.mkdir(parents=True, exist_ok=True)

    image = cv2.imread(str(image_path))

    if image is None:
        raise FileNotFoundError(image_path)

    height, width = image.shape[:2]

    caption = str(row["caption"])
    subject_label = str(row["subject"])
    relation = str(row["relation"])
    object_label = str(row["object"])

    subject_aliases = [
        str(value)
        for value in row.get(
            "subject_entity_aliases",
            [subject_label],
        )
    ]
    object_aliases = [
        str(value)
        for value in row.get(
            "object_entity_aliases",
            [object_label],
        )
    ]
    subject_phrase_hints = [
        str(value)
        for value in row.get(
            "subject_grounding_phrases",
            [subject_label],
        )
    ]
    object_phrase_hints = [
        str(value)
        for value in row.get(
            "object_grounding_phrases",
            [object_label],
        )
    ]

    print("========== GLIP INDEPENDENT EVIDENCE ==========")

    (
        evidence,
        phrase_inventory,
        caption_key,
        caption_audit,
    ) = extract_independent_glip_evidence(
        glip_path=glip_path,
        caption=caption,
        subject=subject_label,
        obj=object_label,
        subject_entity_aliases=subject_aliases,
        object_entity_aliases=object_aliases,
        subject_phrase_hints=subject_phrase_hints,
        object_phrase_hints=object_phrase_hints,
        min_glip_score=args.min_glip_score,
    )

    print("Caption key:", caption_key)
    print(
        "Independent subject boxes:",
        len(evidence["subject"]),
    )
    print(
        "Independent object boxes:",
        len(evidence["object"]),
    )

    if not evidence["subject"]:
        raise RuntimeError(
            "No independent subject GLIP evidence was found."
        )

    if not evidence["object"]:
        raise RuntimeError(
            "No independent object GLIP evidence was found."
        )

    write_jsonl(
        output_root / "glip_independent_evidence.jsonl",
        evidence["subject"] + evidence["object"],
    )
    write_csv(
        output_root / "glip_phrase_inventory.csv",
        phrase_inventory,
    )
    write_csv(
        output_root / "caption_key_audit.csv",
        caption_audit,
    )

    print()
    print("========== REAL MASK PROPOSALS ==========")

    sam_proposals = load_sam_proposals(
        sam_path,
        image_path,
        height,
        width,
    )
    oneformer_proposals = load_oneformer_proposals(
        oneformer_path,
        image_path,
        height,
        width,
    )
    proposals = sam_proposals + oneformer_proposals

    print("SAM proposals:", len(sam_proposals))
    print(
        "OneFormer proposals:",
        len(oneformer_proposals),
    )
    print("Combined proposals:", len(proposals))

    if not proposals:
        raise RuntimeError("No real mask proposals were loaded")

    print()
    print("========== ROLE CANDIDATE ADMISSION ==========")

    expanded_candidate_limit = max(
        args.max_candidates_per_role * 4,
        args.max_candidates_per_role,
    )

    subject_candidates_before_role, subject_audit = (
        build_role_candidates(
            role="subject",
            proposals=proposals,
            evidence=evidence["subject"],
            output_root=output_root,
            top_per_box=args.top_per_box,
            fallback_per_box=args.fallback_per_box,
            max_candidates=expanded_candidate_limit,
            min_mask_inside_box=args.min_mask_inside_box,
            min_mask_bbox_iou=args.min_mask_bbox_iou,
            min_box_fill=args.min_box_fill,
        )
    )
    object_candidates_before_role, object_audit = (
        build_role_candidates(
            role="object",
            proposals=proposals,
            evidence=evidence["object"],
            output_root=output_root,
            top_per_box=args.top_per_box,
            fallback_per_box=args.fallback_per_box,
            max_candidates=expanded_candidate_limit,
            min_mask_inside_box=args.min_mask_inside_box,
            min_mask_bbox_iou=args.min_mask_bbox_iou,
            min_box_fill=args.min_box_fill,
        )
    )

    (
        subjects,
        objects,
        role_assignment_audit,
        ambiguous_role_rows,
        cross_role_conflicts,
        role_stats,
    ) = reconcile_exclusive_roles(
        subject_candidates=subject_candidates_before_role,
        object_candidates=object_candidates_before_role,
        subject_audit=subject_audit,
        object_audit=object_audit,
        min_role_margin=args.min_role_margin,
        duplicate_iou=args.cross_role_candidate_iou,
        duplicate_containment=(
            args.cross_role_candidate_containment
        ),
        duplicate_area_ratio=(
            args.cross_role_candidate_area_ratio
        ),
        duplicate_center=args.cross_role_candidate_center,
        max_candidates_per_role=(
            args.max_candidates_per_role
        ),
    )


    normal_exclusive_subject_count = len(subjects)
    normal_exclusive_object_count = len(objects)

    empty_role_fallback_audit: List[Dict[str, Any]] = []
    empty_role_fallback_stats: Dict[str, Any] = {
        "empty_role_balanced_fallback_used": 0,
        "normal_exclusive_subject_candidates": (
            normal_exclusive_subject_count
        ),
        "normal_exclusive_object_candidates": (
            normal_exclusive_object_count
        ),
    }

    if not subjects or not objects:
        print(
            "Normal exclusivity emptied a role; "
            "activating balanced distinct-role fallback."
        )

        try:
            (
                subjects,
                objects,
                empty_role_fallback_audit,
                fallback_stats,
            ) = balanced_empty_role_fallback(
                subject_candidates=(
                    subject_candidates_before_role
                ),
                object_candidates=(
                    object_candidates_before_role
                ),
                duplicate_iou=(
                    args.cross_role_candidate_iou
                ),
                duplicate_containment=(
                    args.cross_role_candidate_containment
                ),
                duplicate_area_ratio=(
                    args.cross_role_candidate_area_ratio
                ),
                duplicate_center=(
                    args.cross_role_candidate_center
                ),
                max_candidates_per_role=min(
                    args.max_candidates_per_role,
                    max(
                        1,
                        args.empty_role_fallback_candidates,
                    ),
                ),
            )
        except NoValidDistinctSubjectObjectPair as exc:
            write_no_valid_distinct_pair_result(
                output_root=output_root,
                args=args,
                manifest_path=manifest_path,
                image_path=image_path,
                glip_path=glip_path,
                sam_path=sam_path,
                oneformer_path=oneformer_path,
                depth_path=depth_path,
                row=row,
                caption=caption,
                caption_key=caption_key,
                subject_label=subject_label,
                relation=relation,
                object_label=object_label,
                evidence=evidence,
                subject_candidates_before_role=(
                    subject_candidates_before_role
                ),
                object_candidates_before_role=(
                    object_candidates_before_role
                ),
                subject_audit=subject_audit,
                object_audit=object_audit,
                role_assignment_audit=role_assignment_audit,
                ambiguous_role_rows=ambiguous_role_rows,
                cross_role_conflicts=cross_role_conflicts,
                role_stats={
                    **role_stats,
                    **empty_role_fallback_stats,
                },
                fallback_error=exc,
            )
            return

        empty_role_fallback_stats.update(
            fallback_stats
        )

        role_stats[
            "subject_candidates_after_cap"
        ] = len(subjects)
        role_stats[
            "object_candidates_after_cap"
        ] = len(objects)

    role_stats.update(empty_role_fallback_stats)

    for candidate in subjects:
        candidate["requested_label"] = subject_label

    for candidate in objects:
        candidate["requested_label"] = object_label

    print(
        "Pre-reconciliation subject candidates:",
        len(subject_candidates_before_role),
    )
    print(
        "Pre-reconciliation object candidates:",
        len(object_candidates_before_role),
    )
    print(
        "Role-exclusive subject candidates:",
        len(subjects),
    )
    print(
        "Role-exclusive object candidates:",
        len(objects),
    )
    print(
        "Ambiguous proposals removed:",
        role_stats[
            "ambiguous_role_proposals_removed"
        ],
    )
    print(
        "Strict cross-role conflicts resolved:",
        role_stats[
            "strict_cross_role_conflicts_resolved"
        ],
    )

    write_csv(
        output_root / "empty_role_fallback_audit.csv",
        empty_role_fallback_audit,
    )

    if not subjects or not objects:
        raise RuntimeError(
            "Role assignment and balanced fallback both produced "
            "an empty role pool"
        )

    write_csv(
        output_root / "role_assignment_audit.csv",
        role_assignment_audit,
    )
    write_jsonl(
        output_root / "ambiguous_role_candidates.jsonl",
        ambiguous_role_rows,
    )
    write_csv(
        output_root / "cross_role_candidate_conflicts.csv",
        cross_role_conflicts,
    )

    write_jsonl(
        output_root / "retained_subject_candidates.jsonl",
        subjects,
    )
    write_jsonl(
        output_root / "retained_object_candidates.jsonl",
        objects,
    )
    write_csv(
        output_root / "candidate_admission_audit.csv",
        subject_audit + object_audit,
    )

    make_candidate_contact_sheet(
        image_path,
        subjects,
        output_root
        / "subject_candidates_contact_sheet.jpg",
        "subject",
    )
    make_candidate_contact_sheet(
        image_path,
        objects,
        output_root
        / "object_candidates_contact_sheet.jpg",
        "object",
    )

    print()
    print("========== CANONICAL RAW PAIR METRICS ==========")

    canonical = import_canonical_module(repo_root)

    pair_rows = build_raw_pairs(
        canonical=canonical,
        subjects=subjects,
        objects=objects,
        image_path=image_path,
        caption=caption,
        subject_label=subject_label,
        relation=relation,
        object_label=object_label,
        pipeline_item_id=args.item_id,
        depth_path=depth_path,
    )

    write_csv(
        output_root / "all_augmented_pair_metrics.csv",
        pair_rows,
    )

    summary = {
        "pipeline_item_id": args.item_id,
        "architecture": (
            "independent GLIP subject/object boxes -> "
            "real SAM + OneFormer mask admission -> "
            "competitive exclusive role assignment -> "
            "balanced distinct-role fallback only when a role is empty -> "
            "strict cross-role candidate reconciliation -> "
            "canonical relcf_113 cleaning and ranking"
        ),
        "important": (
            "Relation-phrase detections and saved GLIP->SAM "
            "phrase masks were not used as candidate masks. "
            "Original artifacts were read-only."
        ),
        "caption": caption,
        "subject": subject_label,
        "relation": relation,
        "object": object_label,
        "caption_key_selected": caption_key,
        "read_only_inputs": {
            "manifest": str(manifest_path),
            "image_path": str(image_path),
            "glip_with_sam_path": str(glip_path),
            "sam_path": str(sam_path),
            "oneformer_path": str(oneformer_path),
            "depth_path": (
                str(depth_path) if depth_path else None
            ),
        },
        "mask_loading_diagnostics": {
            "box_fallback_masks_created": 0,
            "sam_real_masks_loaded": len(sam_proposals),
            "oneformer_real_masks_loaded": len(
                oneformer_proposals
            ),
        },
        "thresholds": {
            "min_glip_score": args.min_glip_score,
            "top_per_box": args.top_per_box,
            "fallback_per_box": args.fallback_per_box,
            "max_candidates_per_role": (
                args.max_candidates_per_role
            ),
            "min_mask_inside_box": (
                args.min_mask_inside_box
            ),
            "min_mask_bbox_iou": (
                args.min_mask_bbox_iou
            ),
            "min_box_fill": args.min_box_fill,
            "min_role_margin": args.min_role_margin,
            "empty_role_fallback_candidates": (
                args.empty_role_fallback_candidates
            ),
            "cross_role_candidate_iou": (
                args.cross_role_candidate_iou
            ),
            "cross_role_candidate_containment": (
                args.cross_role_candidate_containment
            ),
            "cross_role_candidate_area_ratio": (
                args.cross_role_candidate_area_ratio
            ),
            "cross_role_candidate_center": (
                args.cross_role_candidate_center
            ),
            "entity_score_formula": (
                "0.80 * spatial_support + "
                "0.20 * GLIP confidence"
            ),
            "spatial_support_formula": (
                "0.50 * mask-inside-box + "
                "0.25 * mask-bbox/GLIP-box IoU + "
                "0.15 * box-filled-by-mask + "
                "0.10 * mask-centre-inside-box"
            ),
        },
        "counts": {
            "independent_subject_glip_boxes": len(
                evidence["subject"]
            ),
            "independent_object_glip_boxes": len(
                evidence["object"]
            ),
            "sam_proposals": len(sam_proposals),
            "oneformer_proposals": len(
                oneformer_proposals
            ),
            "combined_proposals": len(proposals),
            "pre_role_subject_candidates": len(
                subject_candidates_before_role
            ),
            "pre_role_object_candidates": len(
                object_candidates_before_role
            ),
            "raw_subject_candidates": len(subjects),
            "raw_object_candidates": len(objects),
            "raw_subject_x_object_pairs": len(pair_rows),
            **role_stats,
        },
        "depth_ranking_active": depth_path is not None,
        "ranking_method": (
            "unchanged canonical edge gap -> "
            "centre distance -> depth difference -> "
            "entity score"
        ),
        "outputs": {
            "glip_evidence": str(
                output_root
                / "glip_independent_evidence.jsonl"
            ),
            "phrase_inventory": str(
                output_root
                / "glip_phrase_inventory.csv"
            ),
            "candidate_audit": str(
                output_root
                / "candidate_admission_audit.csv"
            ),
            "role_assignment_audit": str(
                output_root
                / "role_assignment_audit.csv"
            ),
            "empty_role_fallback_audit": str(
                output_root
                / "empty_role_fallback_audit.csv"
            ),
            "ambiguous_role_candidates": str(
                output_root
                / "ambiguous_role_candidates.jsonl"
            ),
            "cross_role_candidate_conflicts": str(
                output_root
                / "cross_role_candidate_conflicts.csv"
            ),
            "subject_candidates": str(
                output_root
                / "retained_subject_candidates.jsonl"
            ),
            "object_candidates": str(
                output_root
                / "retained_object_candidates.jsonl"
            ),
            "all_pairs": str(
                output_root
                / "all_augmented_pair_metrics.csv"
            ),
        },
    }

    (
        output_root / "recovery_summary.json"
    ).write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    print()
    print("========== COMPLETE ==========")
    print(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        )
    )



# ---------------------------------------------------------------------------
# Locked Stage 03 v2 patch layer.
# The historical relcf_115 body above is preserved for provenance.  The
# functions below replace only the behaviours audited as unsafe/incomplete.
# ---------------------------------------------------------------------------
RELATION_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
LOCAL_CANONICAL_NAME = "relcf_113_clean_real_mask_recovery_pairs.py"
LOCAL_CANONICAL_SHA256 = (
    "5dddb0fa855bd36624ee97a2065c287c2cc5ceb2ffb27e23f8d29b719e4ad5ac"
)
_DIRECT_PROPOSALS: Dict[str, List[Dict[str, Any]]] = {
    "subject": [],
    "object": [],
}
_PATCH_CONTEXT: Dict[str, Any] = {}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_relation_id(value: str) -> str:
    value = str(value).strip()
    if not RELATION_ID_PATTERN.fullmatch(value):
        raise ValueError(
            "Unsafe relation ID. Allowed pattern: "
            "^[A-Za-z0-9][A-Za-z0-9._-]*$; received "
            f"{value!r}"
        )
    return value


def _token_sequence_contains(container: Sequence[str], child: Sequence[str]) -> bool:
    if not child or len(child) > len(container):
        return False
    width = len(child)
    return any(list(container[i:i + width]) == list(child) for i in range(len(container) - width + 1))


def label_matches(entity: Any, target: Any) -> bool:
    entity_norm = norm_text(entity)
    target_norm = norm_text(target)
    if not entity_norm or not target_norm:
        return False
    if entity_norm == target_norm:
        return True
    if compact_text(entity) == compact_text(target):
        return True
    entity_tokens = entity_norm.split()
    target_tokens = target_norm.split()
    if _token_sequence_contains(target_tokens, entity_tokens):
        return True
    if _token_sequence_contains(entity_tokens, target_tokens):
        return True
    # Conservative head-noun agreement is permitted only when at least one
    # side is multiword.  This keeps "young child" <-> "child" while
    # preventing single-token substrings such as man <-> woman or car <-> cart.
    return bool(
        entity_tokens
        and target_tokens
        and entity_tokens[-1] == target_tokens[-1]
        and (len(entity_tokens) > 1 or len(target_tokens) > 1)
    )


def phrase_matches_any(phrase: str, hints: Sequence[str]) -> bool:
    phrase_tokens = norm_text(phrase).split()
    for hint in hints:
        hint_tokens = norm_text(hint).split()
        if not hint_tokens:
            continue
        if phrase_tokens == hint_tokens:
            return True
        if _token_sequence_contains(phrase_tokens, hint_tokens):
            return True
        if _token_sequence_contains(hint_tokens, phrase_tokens):
            return True
    return False


def phrase_contains_role_alias(
    phrase: str,
    aliases: Sequence[str],
) -> bool:
    """Return True only when a complete alias token sequence occurs in phrase."""

    phrase_tokens = norm_text(phrase).split()

    if not phrase_tokens:
        return False

    for alias in aliases:
        alias_tokens = norm_text(alias).split()

        if alias_tokens and _token_sequence_contains(
            phrase_tokens,
            alias_tokens,
        ):
            return True

    return False


def is_target_relation_phrase(
    phrase: str,
    subject_aliases: Sequence[str],
    object_aliases: Sequence[str],
) -> bool:
    """Detect target relation phrases independently of grounded entities."""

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


def _normalize_direct_masks(
    value: Any,
    height: int,
    width: int,
) -> List[np.ndarray]:
    """Normalize full-image masks without descending into scalar pixels.

    Mask tensors may have arbitrary leading detection dimensions, including
    [H, W], [N, H, W], [1, 1, H, W], and [N, 1, H, W]. Any array whose final
    two dimensions equal the image dimensions is flattened into individual
    masks across all leading dimensions.
    """

    value = unwrap(value)

    if value is None:
        return []

    try:
        array = np.asarray(value)
    except Exception:
        array = None

    if array is not None:
        if (
            array.ndim >= 2
            and tuple(array.shape[-2:]) == (height, width)
        ):
            try:
                flattened = np.asarray(
                    array,
                    dtype=bool,
                ).reshape(
                    -1,
                    height,
                    width,
                )
            except (TypeError, ValueError):
                flattened = None

            if flattened is not None:
                return [
                    normalize_mask(
                        flattened[index],
                        height,
                        width,
                    )
                    for index in range(
                        flattened.shape[0]
                    )
                ]

        if (
            array.ndim >= 3
            and tuple(array.shape[:2]) == (height, width)
            and int(np.prod(array.shape[2:])) == 1
        ):
            return [
                normalize_mask(
                    np.asarray(
                        array,
                        dtype=bool,
                    ).reshape(
                        height,
                        width,
                    ),
                    height,
                    width,
                )
            ]

    if isinstance(value, np.ndarray):
        if value.ndim == 0 or value.dtype != object:
            return []

        children = list(value.reshape(-1))

    elif isinstance(value, (list, tuple)):
        children = list(value)

    else:
        return []

    result: List[np.ndarray] = []

    for child in children:
        if isinstance(
            child,
            (np.ndarray, list, tuple),
        ):
            result.extend(
                _normalize_direct_masks(
                    child,
                    height,
                    width,
                )
            )

    return result


def extract_independent_glip_evidence(
    glip_path: Path,
    caption: str,
    subject: str,
    obj: str,
    subject_entity_aliases: Sequence[str],
    object_entity_aliases: Sequence[str],
    subject_phrase_hints: Sequence[str],
    object_phrase_hints: Sequence[str],
    min_glip_score: float,
) -> Tuple[
    Dict[str, List[Dict[str, Any]]],
    List[Dict[str, Any]],
    str,
    List[Dict[str, Any]],
]:
    height, width = _PATCH_CONTEXT["image_shape"]
    payload = load_npy_value(glip_path)
    if not isinstance(payload, dict):
        raise TypeError(f"GLIP artifact must contain a dict: {glip_path}")
    caption_key, entry, caption_audit = select_caption_entry(payload, caption)
    phrases = as_list(entry.get("grounded_phrases"))
    entities_all = entry.get("grounded_phrase_entities")
    bboxes_all = entry.get("grounded_bboxes")
    scores_all = entry.get("grounded_scores")
    masks_all = entry.get("grounded_phrase_masks")
    evidence: Dict[str, List[Dict[str, Any]]] = {"subject": [], "object": []}
    inventory: List[Dict[str, Any]] = []
    _DIRECT_PROPOSALS["subject"] = []
    _DIRECT_PROPOSALS["object"] = []
    same_role_label = (
        norm_text(subject) == norm_text(obj)
        or compact_text(subject) == compact_text(obj)
    )
    for phrase_index, phrase_value in enumerate(phrases):
        phrase = str(phrase_value)
        entities = [
            str(value)
            for value in as_list(nested_get(entities_all, phrase_index))
        ]
        subject_entity_hit = any(
            any(label_matches(entity, alias) for alias in subject_entity_aliases)
            for entity in entities
        )
        object_entity_hit = any(
            any(label_matches(entity, alias) for alias in object_entity_aliases)
            for entity in entities
        )
        subject_phrase_hit = phrase_matches_any(phrase, subject_phrase_hints)
        object_phrase_hit = phrase_matches_any(phrase, object_phrase_hints)
        subject_alias_in_phrase = phrase_contains_role_alias(
            phrase,
            subject_entity_aliases,
        )
        object_alias_in_phrase = phrase_contains_role_alias(
            phrase,
            object_entity_aliases,
        )
        target_relation_phrase = (
            not same_role_label
            and subject_alias_in_phrase
            and object_alias_in_phrase
        )
        if same_role_label:
            if subject_phrase_hit and not object_phrase_hit:
                phrase_kind = "independent_subject"
            elif object_phrase_hit and not subject_phrase_hit:
                phrase_kind = "independent_object"
            else:
                phrase_kind = "ambiguous_same_label"
        elif target_relation_phrase:
            phrase_kind = "relation_phrase"
        elif subject_entity_hit:
            phrase_kind = "independent_subject"
        elif object_entity_hit:
            phrase_kind = "independent_object"
        else:
            phrase_kind = "other"
        phrase_detection_count = 0
        phrase_direct_mask_count = 0
        for entity_index, entity in enumerate(entities):
            role = ""
            aliases: Sequence[str] = []
            if phrase_kind == "independent_subject":
                role, aliases = "subject", subject_entity_aliases
            elif phrase_kind == "independent_object":
                role, aliases = "object", object_entity_aliases
            if not role or not any(label_matches(entity, alias) for alias in aliases):
                continue
            boxes = normalize_boxes(nested_get(bboxes_all, phrase_index, entity_index))
            scores = normalize_scores(nested_get(scores_all, phrase_index, entity_index))
            masks = _normalize_direct_masks(
                nested_get(masks_all, phrase_index, entity_index),
                height,
                width,
            )
            detection_count = max(len(boxes), len(scores), len(masks))
            for detection_index in range(detection_count):
                if detection_index >= len(boxes):
                    continue
                box = boxes[detection_index]
                score = scores[detection_index] if detection_index < len(scores) else 0.0
                if score < min_glip_score:
                    continue
                evidence_id = (
                    f"{role}_p{phrase_index:03d}_e{entity_index:02d}"
                    f"_b{detection_index:03d}"
                )
                direct_proposal_id: Optional[str] = None
                if detection_index < len(masks):
                    mask = masks[detection_index]
                    if mask.shape != (height, width):
                        raise ValueError(
                            f"Direct GLIP+SAM mask shape mismatch: {mask.shape} "
                            f"expected={(height, width)}"
                        )
                    if mask.any():
                        direct_proposal_id = (
                            f"glip_direct_{role}_p{phrase_index:03d}"
                            f"_e{entity_index:02d}_d{detection_index:03d}"
                        )
                        _DIRECT_PROPOSALS[role].append({
                            "proposal_id": direct_proposal_id,
                            "source": "glip_with_sam_independent",
                            "source_kind": "direct_independent_glip_sam_mask",
                            "source_index": detection_index,
                            "direct_role": role,
                            "direct_evidence_id": evidence_id,
                            "phrase_index": phrase_index,
                            "entity_index": entity_index,
                            "detection_index": detection_index,
                            "phrase": phrase,
                            "entity": entity,
                            "phrase_kind": phrase_kind,
                            "glip_score": float(score),
                            "grounding_box": box,
                            "semantic_category": entity,
                            "mask": mask.astype(bool),
                            "area": int(mask.sum()),
                            "bbox": mask_bbox(mask),
                            "original_artifact": str(glip_path),
                        })
                        phrase_direct_mask_count += 1
                evidence[role].append({
                    "evidence_id": evidence_id,
                    "role": role,
                    "phrase_index": phrase_index,
                    "entity_index": entity_index,
                    "box_index": detection_index,
                    "phrase": phrase,
                    "entity": entity,
                    "box": box,
                    "glip_score": float(score),
                    "phrase_kind": phrase_kind,
                    "direct_mask_available": direct_proposal_id is not None,
                    "direct_proposal_id": direct_proposal_id,
                })
                phrase_detection_count += 1
        inventory.append({
            "phrase_index": phrase_index,
            "phrase": phrase,
            "entities": " | ".join(entities),
            "phrase_kind": phrase_kind,
            "subject_alias_in_phrase": subject_alias_in_phrase,
            "object_alias_in_phrase": object_alias_in_phrase,
            "target_relation_phrase_by_aliases": target_relation_phrase,
            "independent_evidence_detections": phrase_detection_count,
            "direct_independent_masks": phrase_direct_mask_count,
            "used_for_candidate_admission": phrase_kind in {
                "independent_subject", "independent_object"
            },
        })
    # A role with no direct GLIP evidence remains recoverable from the broad
    # SAM/OneFormer pool.  The sentinel is consumed only by the patched
    # candidate builder and is never presented as genuine GLIP evidence.
    for role in ("subject", "object"):
        if not evidence[role]:
            evidence[role].append({
                "evidence_id": f"{role}_zero_glip_fallback",
                "role": role,
                "phrase_index": -1,
                "entity_index": -1,
                "box_index": -1,
                "phrase": "",
                "entity": "",
                "box": [0.0, 0.0, float(width), float(height)],
                "glip_score": 0.0,
                "phrase_kind": "zero_glip_role_fallback",
                "zero_glip_fallback": True,
                "direct_mask_available": False,
                "direct_proposal_id": None,
            })
    return evidence, inventory, caption_key, caption_audit


def _materialize_role_candidates(
    role: str,
    rows: Sequence[Dict[str, Any]],
    output_root: Path,
) -> List[Dict[str, Any]]:
    role_code = "s" if role == "subject" else "o"
    mask_dir = output_root / "raw_candidate_masks" / role
    mask_dir.mkdir(parents=True, exist_ok=True)
    retained: List[Dict[str, Any]] = []
    for rank, candidate in enumerate(rows):
        candidate_id = f"raw_{role_code}{rank:03d}"
        mask_path = mask_dir / f"{candidate_id}.npy"
        np.save(mask_path, candidate["mask"].astype(bool))
        retained.append({
            "candidate_id": candidate_id,
            "role": role,
            "requested_label": "",
            "proposal_id": candidate["proposal_id"],
            "source": candidate["source"],
            "source_kind": candidate["source_kind"],
            "source_index": candidate.get("source_index", -1),
            "semantic_category": candidate.get("semantic_category"),
            "mask_path": str(mask_path),
            "original_mask_path": (
                f"{candidate['original_artifact']}::proposal={candidate['proposal_id']}"
            ),
            "area": candidate["area"],
            "bbox": candidate["bbox"],
            "entity_score": float(candidate.get("entity_score", 0.0)),
            "recovery_score": float(candidate.get("recovery_score", 0.0)),
            "glip_score": float(candidate.get("glip_score", 0.0)),
            "support_count": len(candidate.get("supports", [])),
            "supports": candidate.get("supports", []),
            "direct_independent_mask": candidate.get("source") == "glip_with_sam_independent",
        })
    return retained


def build_role_candidates(
    role: str,
    proposals: Sequence[Dict[str, Any]],
    evidence: Sequence[Dict[str, Any]],
    output_root: Path,
    top_per_box: int,
    fallback_per_box: int,
    max_candidates: int,
    min_mask_inside_box: float,
    min_mask_bbox_iou: float,
    min_box_fill: float,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    direct = [dict(row) for row in _DIRECT_PROPOSALS[role]]
    shared = [row for row in proposals if row.get("source") != "glip_with_sam_independent"]
    fallback_only = bool(evidence) and all(row.get("zero_glip_fallback") for row in evidence)
    audit: List[Dict[str, Any]] = []
    if fallback_only:
        source_priority = {"oneformer": 0, "sam": 1}
        ordered_shared = sorted(
            shared,
            key=lambda row: (
                source_priority.get(str(row.get("source")), 9),
                -int(row.get("area", 0)),
                str(row.get("proposal_id")),
            ),
        )[:max_candidates]
        rows: List[Dict[str, Any]] = []
        for proposal in direct + ordered_shared:
            candidate = dict(proposal)
            candidate.update({
                "role": role,
                "supports": [{
                    "evidence_id": f"{role}_zero_glip_fallback",
                    "phrase_kind": "zero_glip_role_fallback",
                    "fallback_used": True,
                }],
                "entity_score": float(proposal.get("glip_score", 0.0)),
                "recovery_score": 0.0,
                "glip_score": float(proposal.get("glip_score", 0.0)),
            })
            rows.append(candidate)
            audit.append({
                "role": role,
                "evidence_id": f"{role}_zero_glip_fallback",
                "phrase_kind": "zero_glip_role_fallback",
                "proposal_id": proposal["proposal_id"],
                "proposal_source": proposal["source"],
                "proposal_source_index": proposal.get("source_index", -1),
                "combined_entity_score": candidate["entity_score"],
                "passed_admission_rule": True,
                "selected_for_grounding_box": True,
                "fallback_used_for_grounding_box": True,
                "direct_independent_mask": proposal.get("source") == "glip_with_sam_independent",
            })
        retained = _materialize_role_candidates(role, rows, output_root)
        retained_ids = {row["proposal_id"] for row in retained}
        for row in audit:
            row["retained_as_role_candidate"] = row["proposal_id"] in retained_ids
        return retained, audit

    aggregated: Dict[str, Dict[str, Any]] = {}
    role_proposals = direct + shared
    for evidence_row in evidence:
        scored: List[Tuple[float, Dict[str, Any], Dict[str, float], bool, bool]] = []
        for proposal in role_proposals:
            features = mask_box_features(proposal, evidence_row["box"])
            is_direct = bool(
                proposal.get("source") == "glip_with_sam_independent"
                and proposal.get("direct_role") == role
                and proposal.get("direct_evidence_id") == evidence_row.get("evidence_id")
            )
            admitted = bool(
                is_direct
                or features["mask_inside_box_ratio"] >= min_mask_inside_box
                or features["mask_bbox_box_iou"] >= min_mask_bbox_iou
                or (
                    features["mask_center_inside_box"] > 0
                    and features["box_filled_by_mask_ratio"] >= min_box_fill
                )
            )
            combined_score = (
                2.0 + float(evidence_row["glip_score"])
                if is_direct
                else 0.80 * features["spatial_support_score"]
                + 0.20 * float(evidence_row["glip_score"])
            )
            scored.append((combined_score, proposal, features, admitted, is_direct))
        admitted_rows = [row for row in scored if row[3]]
        admitted_rows.sort(key=lambda row: (-row[0], row[1]["proposal_id"]))
        direct_rows = [row for row in admitted_rows if row[4]]
        normal_rows = [row for row in admitted_rows if not row[4]]
        fallback_used = False
        if normal_rows:
            selected = direct_rows + normal_rows[:top_per_box]
        else:
            fallback_used = True
            normal_scored = [row for row in scored if not row[4]]
            normal_scored.sort(key=lambda row: (-row[0], row[1]["proposal_id"]))
            selected = direct_rows + normal_scored[:fallback_per_box]
        selected_ids = {row[1]["proposal_id"] for row in selected}
        for combined_score, proposal, features, admitted, is_direct in scored:
            audit.append({
                "role": role,
                "evidence_id": evidence_row["evidence_id"],
                "phrase": evidence_row["phrase"],
                "entity": evidence_row["entity"],
                "phrase_kind": evidence_row.get("phrase_kind"),
                "glip_score": evidence_row["glip_score"],
                "grounding_box": json.dumps(evidence_row["box"]),
                "proposal_id": proposal["proposal_id"],
                "proposal_source": proposal["source"],
                "proposal_source_index": proposal.get("source_index", -1),
                "semantic_category": proposal.get("semantic_category"),
                **features,
                "combined_entity_score": combined_score,
                "passed_admission_rule": admitted,
                "selected_for_grounding_box": proposal["proposal_id"] in selected_ids,
                "fallback_used_for_grounding_box": fallback_used,
                "direct_independent_mask": is_direct,
            })
        for combined_score, proposal, features, admitted, is_direct in selected:
            proposal_id = proposal["proposal_id"]
            support = {
                "evidence_id": evidence_row["evidence_id"],
                "phrase": evidence_row["phrase"],
                "entity": evidence_row["entity"],
                "phrase_kind": evidence_row.get("phrase_kind"),
                "grounding_box": evidence_row["box"],
                "glip_score": evidence_row["glip_score"],
                "admission_rule_passed": admitted,
                "fallback_used": fallback_used,
                "direct_independent_mask": is_direct,
                **features,
                "combined_entity_score": combined_score,
            }
            if proposal_id not in aggregated:
                aggregated[proposal_id] = {
                    **proposal,
                    "role": role,
                    "supports": [support],
                    "entity_score": float(combined_score),
                    "recovery_score": float(features["spatial_support_score"]),
                    "glip_score": float(evidence_row["glip_score"]),
                }
            else:
                current = aggregated[proposal_id]
                current["supports"].append(support)
                if combined_score > current["entity_score"]:
                    current["entity_score"] = float(combined_score)
                    current["recovery_score"] = float(features["spatial_support_score"])
                    current["glip_score"] = float(evidence_row["glip_score"])
    ordered_all = sorted(
        aggregated.values(),
        key=lambda row: (-as_float(row["entity_score"]), row["proposal_id"]),
    )
    direct_ordered = [row for row in ordered_all if row.get("source") == "glip_with_sam_independent"]
    normal_ordered = [row for row in ordered_all if row.get("source") != "glip_with_sam_independent"]
    ordered = direct_ordered + normal_ordered[:max(0, max_candidates - len(direct_ordered))]
    retained = _materialize_role_candidates(role, ordered, output_root)
    retained_ids = {row["proposal_id"] for row in retained}
    for row in audit:
        row["retained_as_role_candidate"] = row["proposal_id"] in retained_ids
    return retained, audit


def import_canonical_module(repo_root: Path) -> Any:
    del repo_root
    script = Path(__file__).resolve().with_name(LOCAL_CANONICAL_NAME)
    if not script.is_file():
        raise FileNotFoundError(script)
    actual = sha256_file(script)
    if actual != LOCAL_CANONICAL_SHA256:
        raise RuntimeError(
            f"Locked relcf_113 hash mismatch: expected={LOCAL_CANONICAL_SHA256} actual={actual}"
        )
    spec = importlib.util.spec_from_file_location("relcf_113_canonical_locked", script)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not import {script}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _cli_value(flag: str, default: Optional[str] = None) -> Optional[str]:
    try:
        index = sys.argv.index(flag)
    except ValueError:
        return default
    if index + 1 >= len(sys.argv):
        raise ValueError(f"Missing value after {flag}")
    return sys.argv[index + 1]


def _cli_float(flag: str, default: float) -> float:
    return float(_cli_value(flag, str(default)))


def _cli_int(flag: str, default: int) -> int:
    return int(_cli_value(flag, str(default)))


def _fingerprint_payload(manifest_path: Path, item_id: str) -> Dict[str, Any]:
    row = select_manifest_row(manifest_path, item_id)
    input_fields = [
        "image_path", "raw_glip_path", "glip_with_sam_path", "sam_path",
        "oneformer_path", "depth_path",
    ]
    inputs: Dict[str, Any] = {}
    for field in input_fields:
        raw = row.get(field)
        if not raw:
            inputs[field] = None
            continue
        path = Path(str(raw)).resolve()
        inputs[field] = {
            "path": str(path),
            "sha256": sha256_file(path) if path.is_file() else None,
        }
    parameters = {
        "top_per_box": _cli_int("--top_per_box", 6),
        "fallback_per_box": _cli_int("--fallback_per_box", 3),
        "max_candidates_per_role": _cli_int("--max_candidates_per_role", 12),
        "min_glip_score": _cli_float("--min_glip_score", 0.0),
        "min_mask_inside_box": _cli_float("--min_mask_inside_box", 0.35),
        "min_mask_bbox_iou": _cli_float("--min_mask_bbox_iou", 0.12),
        "min_box_fill": _cli_float("--min_box_fill", 0.08),
        "min_role_margin": _cli_float("--min_role_margin", 0.02),
        "empty_role_fallback_candidates": _cli_int("--empty_role_fallback_candidates", 12),
        "cross_role_candidate_iou": _cli_float("--cross_role_candidate_iou", 0.85),
        "cross_role_candidate_containment": _cli_float("--cross_role_candidate_containment", 0.94),
        "cross_role_candidate_area_ratio": _cli_float("--cross_role_candidate_area_ratio", 0.75),
        "cross_role_candidate_center": _cli_float("--cross_role_candidate_center", 0.015),
    }
    return {
        "schema_version": 2,
        "pipeline_item_id": item_id,
        "manifest_path": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "manifest_row": row,
        "inputs": inputs,
        "parameters": parameters,
        "generator_sha256": sha256_file(Path(__file__).resolve()),
        "canonical_dependency_sha256": LOCAL_CANONICAL_SHA256,
    }


def configuration_fingerprint(manifest_path: Path, item_id: str) -> Tuple[str, Dict[str, Any]]:
    payload = _fingerprint_payload(manifest_path, item_id)
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest(), payload


def configuration_fingerprint_for_parameters(
    manifest_path: Path,
    item_id: str,
    parameters: Dict[str, Any],
) -> Tuple[str, Dict[str, Any]]:
    payload = _fingerprint_payload(manifest_path, item_id)
    payload["parameters"] = dict(parameters)
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest(), payload


def patched_main() -> None:
    started = time.time()
    started_utc = datetime.now(timezone.utc).isoformat()
    manifest_value = _cli_value("--manifest")
    item_value = _cli_value("--item_id")
    output_value = _cli_value("--output_root")
    if not manifest_value or not item_value or not output_value:
        raise ValueError("--manifest, --item_id, and --output_root are required")
    item_id = validate_relation_id(item_value)
    manifest_path = Path(manifest_value).resolve()
    output_root = Path(output_value).resolve()
    stage_root_raw = os.environ.get("STAGE03_OUTPUT_ROOT", "").strip()
    if not stage_root_raw:
        raise RuntimeError("STAGE03_OUTPUT_ROOT must be set to the configured candidate-mask output root")
    stage_root = Path(stage_root_raw).resolve()
    expected_output = (stage_root / "relations" / item_id).resolve()
    if output_root != expected_output or not is_within(output_root, stage_root / "relations"):
        raise RuntimeError(
            f"Unsafe output path: expected exactly {expected_output}, received {output_root}"
        )
    row = select_manifest_row(manifest_path, item_id)
    image_path = Path(str(row["image_path"])).resolve()
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(image_path)
    _PATCH_CONTEXT["image_shape"] = image.shape[:2]
    fingerprint, fingerprint_payload = configuration_fingerprint(manifest_path, item_id)
    legacy_main()
    summary_path = output_root / "recovery_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    subjects = read_manifest(output_root / "retained_subject_candidates.jsonl")
    objects = read_manifest(output_root / "retained_object_candidates.jsonl")
    real_subject_evidence = [row for row in read_manifest(output_root / "glip_independent_evidence.jsonl") if row.get("role") == "subject" and not row.get("zero_glip_fallback")]
    real_object_evidence = [row for row in read_manifest(output_root / "glip_independent_evidence.jsonl") if row.get("role") == "object" and not row.get("zero_glip_fallback")]
    summary.update({
        "schema_version": 2,
        "architecture": (
            "direct independent GLIP+SAM masks retained -> real SAM + OneFormer "
            "proposal recovery -> exclusive role reconciliation -> locked local "
            "relcf_113 cleaning and ranking"
        ),
        "important": (
            "Direct masks are admitted only from independent subject/object phrases; "
            "relation-phrase masks are forbidden. Roles with zero GLIP evidence use "
            "the broad SAM/OneFormer fallback pool. Original artifacts are read-only."
        ),
        "configuration_fingerprint": fingerprint,
        "fingerprint_payload": fingerprint_payload,
        "provenance": {
            "generator_path": str(Path(__file__).resolve()),
            "generator_sha256": sha256_file(Path(__file__).resolve()),
            "canonical_dependency_path": str(Path(__file__).resolve().with_name(LOCAL_CANONICAL_NAME)),
            "canonical_dependency_sha256": LOCAL_CANONICAL_SHA256,
        },
        "timing": {
            "started_at_utc": started_utc,
            "finished_at_utc": datetime.now(timezone.utc).isoformat(),
            "wall_clock_seconds": round(time.time() - started, 6),
        },
    })
    summary.setdefault("read_only_inputs", {})["raw_glip_path"] = row.get("raw_glip_path")
    summary["counts"].update({
        "independent_subject_glip_boxes": len(real_subject_evidence),
        "independent_object_glip_boxes": len(real_object_evidence),
        "direct_subject_glip_sam_masks": len(_DIRECT_PROPOSALS["subject"]),
        "direct_object_glip_sam_masks": len(_DIRECT_PROPOSALS["object"]),
        "retained_direct_subject_masks": sum(row.get("source") == "glip_with_sam_independent" for row in subjects),
        "retained_direct_object_masks": sum(row.get("source") == "glip_with_sam_independent" for row in objects),
        "forbidden_relation_phrase_direct_masks": 0,
    })
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    patched_main()
