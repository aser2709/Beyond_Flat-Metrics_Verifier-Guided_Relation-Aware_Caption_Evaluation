#!/usr/bin/env python3
"""Validate locked benchmark manifests and their provenance."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import tempfile
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image

SUPPORTED_DATASETS = {"flickr8k_exp", "pascal50s", "aro_visual_genome"}
FLICKR_SPECIAL_IMAGE = "dfb4dded9ea53d8d.jpg"
FLICKR_INVENTORY_CONTRACT = "original_hifi_matching_result_order_v1"
ARO_CROP_CONTRACT = "official_pil_crop_unclamped_xyxy_v1"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def normalize_text(value: Any) -> str:
    return " ".join(str(value).strip().split())


def rating_is_nan(value: Any) -> bool:
    try:
        return math.isnan(float(value))
    except (TypeError, ValueError):
        return False


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}: {exc}") from exc
            if not isinstance(value, dict):
                raise TypeError(f"Expected JSON object at {path}:{line_number}")
            rows.append(value)
    return rows


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def atomic_write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, ensure_ascii=False, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def require_fields(rows: list[dict[str, Any]], fields: tuple[str, ...], label: str) -> None:
    for index, row in enumerate(rows):
        missing = [field for field in fields if field not in row]
        if missing:
            raise ValueError(f"{label} row {index} lacks fields: {missing}")


def math_isclose(a: float, b: float) -> bool:
    return abs(a - b) <= 1e-12 * max(1.0, abs(a), abs(b))


def records_from_container(value: Any) -> list[tuple[str, dict[str, Any]]]:
    if isinstance(value, list):
        return [(str(index), item) for index, item in enumerate(value)]
    if isinstance(value, dict):
        return [(str(key), item) for key, item in value.items()]
    raise TypeError("Source JSON must be a list or mapping")


def result_records(value: Any) -> list[dict[str, Any]]:
    if isinstance(value, list) and all(isinstance(item, dict) for item in value):
        return list(value)
    if isinstance(value, dict):
        for key in ("records", "results", "items", "data", "predictions", "outputs"):
            child = value.get(key)
            if isinstance(child, list) and all(isinstance(item, dict) for item in child):
                return list(child)
            if isinstance(child, dict) and all(isinstance(item, dict) for item in child.values()):
                return list(child.values())
        if value and all(isinstance(item, dict) for item in value.values()):
            return list(value.values())
    raise TypeError("Could not locate ordered Flickr result records")


def validate_common(captions: list[dict[str, Any]], images: list[dict[str, Any]]) -> dict[str, Any]:
    require_fields(captions, ("source_key", "caption", "image_path", "dataset"), "caption")
    require_fields(images, ("source_key", "image_path", "dataset"), "image")
    caption_keys = [str(row["source_key"]) for row in captions]
    image_keys = [str(row["source_key"]) for row in images]
    duplicate_caption_keys = [key for key, count in Counter(caption_keys).items() if count > 1]
    duplicate_image_keys = [key for key, count in Counter(image_keys).items() if count > 1]
    if duplicate_caption_keys:
        raise ValueError(f"Duplicate caption source_key values: {duplicate_caption_keys[:10]}")
    if duplicate_image_keys:
        raise ValueError(f"Duplicate image source_key values: {duplicate_image_keys[:10]}")
    for index, row in enumerate(captions):
        if not str(row["caption"]).strip():
            raise ValueError(f"Caption row {index} has empty caption")
        if not Path(str(row["image_path"])).is_file():
            raise FileNotFoundError(f"Caption row {index} image missing: {row['image_path']}")
        if row.get("synthetic") is not False:
            raise ValueError(f"Caption row {index} is not marked as real benchmark data")
    for index, row in enumerate(images):
        if not Path(str(row["image_path"])).is_file():
            raise FileNotFoundError(f"Image row {index} missing: {row['image_path']}")
        if row.get("synthetic") is not False:
            raise ValueError(f"Image row {index} is not marked as real benchmark data")
    return {
        "caption_source_keys_unique": True,
        "image_source_keys_unique": True,
        "all_referenced_images_exist": True,
        "synthetic_rows_rejected": True,
    }


def independent_flickr_loader(source: Path) -> list[dict[str, Any]]:
    value = load_json(source)
    stream: list[dict[str, Any]] = []
    for record_index, (_, record) in enumerate(records_from_container(value)):
        image_reference = normalize_text(record["image_path"])
        if image_reference == FLICKR_SPECIAL_IMAGE or Path(image_reference).name == FLICKR_SPECIAL_IMAGE:
            continue
        references = [normalize_text(item) for item in record["ground_truth"]]
        for judgement_index, judgement in enumerate(record["human_judgement"]):
            rating = judgement["rating"]
            if rating_is_nan(rating):
                continue
            stream.append(
                {
                    "source_record_index": record_index,
                    "source_judgement_index": judgement_index,
                    "image_basename": Path(image_reference).name,
                    "caption": normalize_text(judgement["caption"]),
                    "references": references,
                    "rating": float(rating),
                }
            )
    if len(stream) % 3:
        raise ValueError("Independent Flickr loader stream is not divisible by three")
    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for loader_index in range(len(stream) // 3):
        triple = stream[loader_index * 3 : loader_index * 3 + 3]
        captions = [item["caption"] for item in triple]
        references = [item["references"] for item in triple]
        images = [item["image_basename"] for item in triple]
        if not (captions[0] == captions[1] == captions[2]):
            raise ValueError(f"Independent Flickr candidate mismatch at triple {loader_index}")
        if not (references[0] == references[1] == references[2]):
            raise ValueError(f"Independent Flickr reference mismatch at triple {loader_index}")
        if not (images[0] == images[1] == images[2]):
            raise ValueError(f"Independent Flickr image mismatch at triple {loader_index}")
        identity = (images[0], captions[0])
        if identity in seen:
            raise ValueError(f"Independent Flickr loader identity is ambiguous: {identity!r}")
        seen.add(identity)
        rows.append(
            {
                "official_loader_index": loader_index,
                "identity": identity,
                "ratings": [float(item["rating"]) for item in triple],
                "references": references[0],
            }
        )
    return rows


def validate_flickr(
    captions: list[dict[str, Any]],
    images: list[dict[str, Any]],
    source_json: Path,
    inventory_path: Path,
    inventory_sha256: str,
) -> dict[str, Any]:
    require_fields(
        captions,
        (
            "ratings",
            "rating_count",
            "mean_rating",
            "ground_truth",
            "candidate_index",
            "official_loader_index",
            "original_result_index",
            "original_result_inventory_sha256",
            "inventory_contract",
        ),
        "Flickr caption",
    )
    actual_inventory_sha = sha256_file(inventory_path)
    if inventory_sha256 and actual_inventory_sha != inventory_sha256.lower():
        raise ValueError("Flickr inventory SHA mismatch")

    live_rows = independent_flickr_loader(source_json)
    live_by_identity = {row["identity"]: row for row in live_rows}
    if len(live_by_identity) != len(live_rows):
        raise ValueError("Independent Flickr loader identities are not unique")

    inventory = result_records(load_json(inventory_path))
    expected_identities = [
        (Path(str(record["image_path"])).name, normalize_text(record["candidate"]))
        for record in inventory
    ]
    if len(set(expected_identities)) != len(expected_identities):
        raise ValueError("Flickr result inventory identities are not unique")

    actual_identities = [(Path(str(row["image_path"])).name, normalize_text(row["caption"])) for row in captions]
    if actual_identities != expected_identities:
        raise ValueError("Flickr manifest order differs from original HiFi result inventory")

    if len(images) != len({Path(str(row["image_path"])).name for row in captions}):
        raise ValueError("Flickr image-manifest count differs from retained unique evaluation images")

    for index, row in enumerate(captions):
        ratings = row["ratings"]
        if not isinstance(ratings, list) or len(ratings) != 3:
            raise ValueError(f"Flickr caption row {index} must contain exactly three ratings")
        numeric = [float(value) for value in ratings]
        if int(row["rating_count"]) != 3:
            raise ValueError(f"Flickr caption row {index} rating_count is not 3")
        if not math_isclose(float(row["mean_rating"]), sum(numeric) / 3.0):
            raise ValueError(f"Flickr caption row {index} mean_rating mismatch")
        if not isinstance(row["ground_truth"], list):
            raise TypeError(f"Flickr caption row {index} ground_truth is not a list")
        if int(row["original_result_index"]) != index:
            raise ValueError(f"Flickr original_result_index mismatch at row {index}")
        if row["original_result_inventory_sha256"] != actual_inventory_sha:
            raise ValueError(f"Flickr inventory SHA field mismatch at row {index}")
        if row["inventory_contract"] != FLICKR_INVENTORY_CONTRACT:
            raise ValueError(f"Flickr inventory contract mismatch at row {index}")

        identity = actual_identities[index]
        live = live_by_identity.get(identity)
        if live is None:
            raise ValueError(f"Flickr row {index} is absent from the independent live loader")
        if numeric != live["ratings"]:
            raise ValueError(f"Flickr row {index} rating triple differs from independent loader")
        if row["ground_truth"] != live["references"]:
            raise ValueError(f"Flickr row {index} references differ from independent loader")
        if int(row["official_loader_index"]) != int(live["official_loader_index"]):
            raise ValueError(f"Flickr row {index} official loader index mismatch")

    return {
        "official_loader_behavior_reproduced": True,
        "special_image_rule_reproduced": True,
        "nan_rating_rule_reproduced": True,
        "consecutive_rating_triples_verified": True,
        "exactly_three_ratings_per_candidate": True,
        "candidate_and_reference_identity_verified": True,
        "original_result_inventory_order_verified": True,
        "original_result_inventory_sha256": actual_inventory_sha,
        "live_loader_rows_before_inventory_filter": len(live_rows),
        "final_candidate_rows": len(captions),
        "excluded_live_loader_rows": len(live_rows) - len(captions),
        "final_unique_evaluation_images": len(images),
        "paper_reported_rows": 5644,
        "released_original_result_rows": len(captions),
        "paper_vs_released_result_difference": len(captions) - 5644,
    }


def validate_pascal(captions: list[dict[str, Any]]) -> dict[str, Any]:
    require_fields(
        captions,
        ("pair_index", "member_index", "candidate_role", "caption", "references", "votes", "vote_counts"),
        "Pascal caption",
    )
    by_pair: dict[int, list[dict[str, Any]]] = {}
    for row in captions:
        by_pair.setdefault(int(row["pair_index"]), []).append(row)
    for pair_index, rows in by_pair.items():
        rows.sort(key=lambda item: int(item["member_index"]))
        if [int(row["member_index"]) for row in rows] != [0, 1]:
            raise ValueError(f"Pascal pair {pair_index} does not contain exactly members 0 and 1")
        if [row["candidate_role"] for row in rows] != ["caption_a", "caption_b"]:
            raise ValueError(f"Pascal pair {pair_index} member roles are not A then B")
    return {
        "official_pair_membership_preserved": True,
        "member_order_a_then_b": True,
        "pair_count": len(by_pair),
    }


def validate_aro(captions: list[dict[str, Any]], images: list[dict[str, Any]], deep_crop_check: bool) -> dict[str, Any]:
    required = (
        "pair_id",
        "pair_index",
        "annotation_index",
        "source_annotation_index",
        "member_index",
        "candidate_role",
        "correct_member_index",
        "source_image_path",
        "source_image_sha256",
        "original_bbox_xywh",
        "effective_crop_xyxy",
        "crop_width",
        "crop_height",
        "crop_sha256",
        "crop_contract",
    )
    require_fields(captions, required, "ARO caption")
    require_fields(images, tuple(field for field in required if field not in {"member_index", "candidate_role", "correct_member_index"}), "ARO image")

    by_pair: dict[int, list[dict[str, Any]]] = {}
    for row in captions:
        by_pair.setdefault(int(row["pair_index"]), []).append(row)
    for pair_index, rows in by_pair.items():
        rows.sort(key=lambda item: int(item["member_index"]))
        if [int(row["member_index"]) for row in rows] != [0, 1]:
            raise ValueError(f"ARO pair {pair_index} does not contain members 0 and 1")
        if [row["candidate_role"] for row in rows] != ["negative", "positive"]:
            raise ValueError(f"ARO pair {pair_index} is not negative-first, positive-second")
        if any(int(row["correct_member_index"]) != 1 for row in rows):
            raise ValueError(f"ARO pair {pair_index} correct member is not 1")
        shared_fields = (
            "image_path",
            "source_image_path",
            "source_image_sha256",
            "effective_crop_xyxy",
            "crop_width",
            "crop_height",
            "crop_sha256",
            "pair_id",
        )
        for field in shared_fields:
            if rows[0][field] != rows[1][field]:
                raise ValueError(f"ARO pair {pair_index} members differ in {field}")

    if len(images) != len(by_pair):
        raise ValueError(f"ARO image rows must equal pair count: {len(images)} != {len(by_pair)}")

    source_sha_cache: dict[str, str] = {}
    partial_outside = 0
    fully_inside = 0
    for index, row in enumerate(images):
        if int(row["pair_index"]) != index or int(row["annotation_index"]) != index:
            raise ValueError(f"ARO image row {index} pair/annotation index drift")
        if row["pair_id"] != f"aro_visual_genome:{index:06d}":
            raise ValueError(f"ARO image row {index} pair_id mismatch")
        if row["crop_contract"] != ARO_CROP_CONTRACT:
            raise ValueError(f"ARO image row {index} crop contract mismatch")

        xywh = row["original_bbox_xywh"]
        xyxy = row["effective_crop_xyxy"]
        if not isinstance(xywh, list) or len(xywh) != 4:
            raise ValueError(f"ARO image row {index} original_bbox_xywh is invalid")
        if not isinstance(xyxy, list) or len(xyxy) != 4:
            raise ValueError(f"ARO image row {index} effective_crop_xyxy is invalid")
        expected_xyxy = [int(xywh[0]), int(xywh[1]), int(xywh[0]) + int(xywh[2]), int(xywh[1]) + int(xywh[3])]
        if [int(value) for value in xyxy] != expected_xyxy:
            raise ValueError(f"ARO image row {index} is not using the official unclamped crop formula")
        if int(row["crop_width"]) != int(xywh[2]) or int(row["crop_height"]) != int(xywh[3]):
            raise ValueError(f"ARO image row {index} crop dimensions differ from bbox_w/bbox_h")

        source_path = Path(str(row["source_image_path"]))
        source_key = str(source_path)
        actual_source_sha = source_sha_cache.get(source_key)
        if actual_source_sha is None:
            actual_source_sha = sha256_file(source_path)
            source_sha_cache[source_key] = actual_source_sha
        if row["source_image_sha256"] != actual_source_sha:
            raise ValueError(f"ARO source image SHA mismatch at row {index}")

        with Image.open(source_path) as source_image:
            width, height = source_image.size
        left, top, right, bottom = expected_xyxy
        if left >= 0 and top >= 0 and right <= width and bottom <= height:
            fully_inside += 1
        else:
            partial_outside += 1

        if deep_crop_check:
            crop_path = Path(str(row["image_path"]))
            actual_crop_sha = sha256_file(crop_path)
            if actual_crop_sha != row["crop_sha256"]:
                raise ValueError(f"ARO crop SHA mismatch at row {index}")
            with Image.open(crop_path) as crop:
                expected_size = (int(row["crop_width"]), int(row["crop_height"]))
                if crop.size != expected_size:
                    raise ValueError(f"ARO crop size mismatch at row {index}: {crop.size} != {expected_size}")

    return {
        "negative_first_positive_second": True,
        "correct_member_index": 1,
        "pair_count": len(by_pair),
        "image_rows_equal_pair_count": True,
        "official_unclamped_pil_crop_formula_verified": True,
        "crop_provenance_fields_verified": True,
        "crop_hashes_and_dimensions_verified": bool(deep_crop_check),
        "unique_source_images_hashed": len(source_sha_cache),
        "boxes_fully_inside_image_bounds": fully_inside,
        "boxes_partially_outside_image_bounds": partial_outside,
        "clamping_applied": False,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=sorted(SUPPORTED_DATASETS))
    parser.add_argument("--source-json", required=True, type=Path)
    parser.add_argument("--caption-manifest", required=True, type=Path)
    parser.add_argument("--image-manifest", required=True, type=Path)
    parser.add_argument("--summary-json", type=Path)
    parser.add_argument("--report-json", required=True, type=Path)
    parser.add_argument("--flickr-evaluation-inventory", type=Path)
    parser.add_argument("--flickr-evaluation-inventory-sha256", default="")
    parser.add_argument("--expected-source-rows", type=int, default=0)
    parser.add_argument("--expected-caption-rows", type=int, default=0)
    parser.add_argument("--expected-image-rows", type=int, default=0)
    parser.add_argument("--deep-aro-crop-check", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    source_path = args.source_json.expanduser().resolve()
    caption_path = args.caption_manifest.expanduser().resolve()
    image_path = args.image_manifest.expanduser().resolve()
    for path in (source_path, caption_path, image_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    source_value = load_json(source_path)
    source_rows = len(source_value) if isinstance(source_value, (dict, list)) else -1
    if args.expected_source_rows and source_rows != args.expected_source_rows:
        raise ValueError(f"Source row count mismatch: {source_rows} != {args.expected_source_rows}")

    captions = load_jsonl(caption_path)
    images = load_jsonl(image_path)
    if args.expected_caption_rows and len(captions) != args.expected_caption_rows:
        raise ValueError(f"Caption row count mismatch: {len(captions)} != {args.expected_caption_rows}")
    if args.expected_image_rows and len(images) != args.expected_image_rows:
        raise ValueError(f"Image row count mismatch: {len(images)} != {args.expected_image_rows}")
    if any(row.get("dataset") != args.dataset for row in captions + images):
        raise ValueError("One or more rows have the wrong dataset identifier")

    checks = validate_common(captions, images)
    if args.dataset == "flickr8k_exp":
        if args.flickr_evaluation_inventory is None:
            raise ValueError("--flickr-evaluation-inventory is required for Flickr validation")
        inventory = args.flickr_evaluation_inventory.expanduser().resolve()
        if not inventory.is_file():
            raise FileNotFoundError(inventory)
        checks.update(
            validate_flickr(
                captions,
                images,
                source_path,
                inventory,
                args.flickr_evaluation_inventory_sha256,
            )
        )
    elif args.dataset == "pascal50s":
        checks.update(validate_pascal(captions))
    else:
        checks.update(validate_aro(captions, images, args.deep_aro_crop_check))

    if args.summary_json is not None:
        summary_path = args.summary_json.expanduser().resolve()
        if not summary_path.is_file():
            raise FileNotFoundError(summary_path)
        summary = load_json(summary_path)
        if summary.get("dataset") != args.dataset:
            raise ValueError("Builder summary dataset mismatch")
        if int(summary.get("source_records", -1)) != source_rows:
            raise ValueError("Builder summary source row count mismatch")
        if int(summary.get("caption_rows", -1)) != len(captions):
            raise ValueError("Builder summary caption row count mismatch")
        if int(summary.get("image_rows", -1)) != len(images):
            raise ValueError("Builder summary image row count mismatch")
        if summary.get("caption_manifest_sha256") != sha256_file(caption_path):
            raise ValueError("Builder summary caption manifest hash mismatch")
        if summary.get("image_manifest_sha256") != sha256_file(image_path):
            raise ValueError("Builder summary image manifest hash mismatch")
        checks["builder_summary_hashes_match"] = True

    report = {
        "schema_version": 2,
        "stage": "benchmark_manifest_validation",
        "status": "passed",
        "dataset": args.dataset,
        "source_json": str(source_path),
        "source_sha256": sha256_file(source_path),
        "source_rows": source_rows,
        "caption_manifest": str(caption_path),
        "caption_manifest_sha256": sha256_file(caption_path),
        "caption_rows": len(captions),
        "image_manifest": str(image_path),
        "image_manifest_sha256": sha256_file(image_path),
        "image_rows": len(images),
        "validator": str(Path(__file__).resolve()),
        "validator_sha256": sha256_file(Path(__file__).resolve()),
        "checks": checks,
        "wall_clock_seconds": round(time.perf_counter() - started, 6),
        "completed_utc": utc_now(),
    }
    atomic_write_json(args.report_json.expanduser().resolve(), report)
    print(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
