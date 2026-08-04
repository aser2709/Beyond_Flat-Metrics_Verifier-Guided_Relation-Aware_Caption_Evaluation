#!/usr/bin/env python3
"""Build canonical manifests for the locked Flickr, Pascal and ARO inputs.

This implementation intentionally separates source annotations from the exact
ordered evaluation inventory used by the released original HiFi Flickr run.
It also preserves the official, unclamped ARO PIL crop operation and records
cryptographic crop provenance.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import tempfile
import time
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

from PIL import Image

SUPPORTED_DATASETS = {"flickr8k_exp", "pascal50s", "aro_visual_genome"}
SCHEMA_VERSION = 2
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


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def atomic_write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def atomic_write_json(path: Path, value: Any) -> None:
    atomic_write_text(path, json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n")


def atomic_write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(temporary_name)
    count = 0
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
                count += 1
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        return count
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def normalize_text(value: Any) -> str:
    return " ".join(str(value).strip().split())


def rating_is_nan(value: Any) -> bool:
    try:
        return math.isnan(float(value))
    except (TypeError, ValueError):
        return False


def split_roots(values: Sequence[str]) -> list[Path]:
    roots: list[Path] = []
    seen: set[str] = set()
    for raw in values:
        for item in raw.replace(";", os.pathsep).replace(",", os.pathsep).split(os.pathsep):
            item = item.strip()
            if not item:
                continue
            resolved = str(Path(item).expanduser().resolve(strict=False))
            if resolved not in seen:
                roots.append(Path(resolved))
                seen.add(resolved)
    return roots


def resolve_image(reference: str, roots: Sequence[Path]) -> Path:
    candidate = Path(reference).expanduser()
    attempts: list[Path] = []
    if candidate.is_absolute():
        attempts.append(candidate)
    for root in roots:
        attempts.append(root / candidate)
        attempts.append(root / candidate.name)
        if not candidate.suffix:
            for suffix in (".jpg", ".jpeg", ".png", ".webp"):
                attempts.append(root / f"{candidate}{suffix}")
                attempts.append(root / f"{candidate.name}{suffix}")
    for path in attempts:
        if path.is_file():
            return path.resolve()
    raise FileNotFoundError(
        f"Unable to resolve image reference {reference!r}; tried: "
        + ", ".join(str(path) for path in attempts[:30])
    )


class Progress:
    """RTPT-backed progress with a dependency-free fallback."""

    def __init__(self, experiment: str, total: int) -> None:
        self.total = max(1, int(total))
        self.current = 0
        self.started = time.perf_counter()
        self._rtpt = None
        try:
            from rtpt.rtpt import RTPT  # type: ignore

            self._rtpt = RTPT(name_initials="AH", experiment_name=experiment, max_iterations=self.total)
            self._rtpt.start()
        except Exception:
            print(f"[RTPT] {experiment} | 0/{self.total} | elapsed=0.0s", flush=True)

    def step(self, subtitle: str = "") -> None:
        self.current += 1
        if self._rtpt is not None:
            self._rtpt.step(subtitle=subtitle)
            return
        interval = max(1, self.total // 20)
        if self.current == 1 or self.current == self.total or self.current % interval == 0:
            elapsed = time.perf_counter() - self.started
            rate = self.current / elapsed if elapsed > 0 else 0.0
            remaining = (self.total - self.current) / rate if rate > 0 else 0.0
            print(
                f"[RTPT] {self.current}/{self.total} | {subtitle} | "
                f"elapsed={elapsed:.1f}s | eta={remaining:.1f}s",
                flush=True,
            )


@dataclass
class BuildResult:
    captions: list[dict[str, Any]]
    images: list[dict[str, Any]]
    source_records: int
    benchmark_pairs: int
    extra: dict[str, Any]


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def records_from_container(value: Any) -> list[tuple[str, dict[str, Any]]]:
    if isinstance(value, list):
        result = []
        for index, item in enumerate(value):
            if not isinstance(item, dict):
                raise TypeError(f"Source item {index} is not an object")
            result.append((str(index), item))
        return result
    if isinstance(value, dict):
        result = []
        for key, item in value.items():
            if not isinstance(item, dict):
                raise TypeError(f"Source mapping value {key!r} is not an object")
            result.append((str(key), item))
        return result
    raise TypeError("Benchmark source JSON must be a list or object mapping")


def result_records(value: Any) -> list[dict[str, Any]]:
    if isinstance(value, list):
        if not all(isinstance(item, dict) for item in value):
            raise TypeError("Flickr inventory list contains a non-object")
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
    raise TypeError("Unable to locate ordered records in Flickr result inventory")


def flickr_live_loader_rows(value: Any, roots: Sequence[Path]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    source_records = records_from_container(value)
    stream: list[dict[str, Any]] = []
    special_skips = 0
    nan_skips = 0
    progress = Progress("flickr8k_exp_official_loader", len(source_records))

    for record_index, (mapping_key, record) in enumerate(source_records):
        image_reference = normalize_text(record.get("image_path") or mapping_key)
        if not image_reference:
            raise ValueError(f"Flickr record {record_index} has no image path")
        if image_reference == FLICKR_SPECIAL_IMAGE or Path(image_reference).name == FLICKR_SPECIAL_IMAGE:
            special_skips += 1
            progress.step(f"skip:{Path(image_reference).name}")
            continue

        image_path = resolve_image(image_reference, roots)
        references_value = record.get("ground_truth", [])
        if not isinstance(references_value, list):
            raise TypeError(f"Flickr record {record_index} ground_truth must be a list")
        references = [normalize_text(item) for item in references_value]

        judgements = record.get("human_judgement", [])
        if not isinstance(judgements, list):
            raise TypeError(f"Flickr record {record_index} human_judgement must be a list")

        for judgement_index, judgement in enumerate(judgements):
            if not isinstance(judgement, dict):
                raise TypeError(
                    f"Flickr record {record_index} judgement {judgement_index} is not an object"
                )
            caption = normalize_text(judgement.get("caption", ""))
            if not caption:
                raise ValueError(
                    f"Flickr record {record_index} judgement {judgement_index} has empty caption"
                )
            rating = judgement.get("rating")
            if rating_is_nan(rating):
                nan_skips += 1
                continue
            try:
                numeric_rating = float(rating)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Flickr record {record_index} judgement {judgement_index} has invalid rating"
                ) from exc

            stream.append(
                {
                    "source_record_index": record_index,
                    "source_mapping_key": mapping_key,
                    "source_judgement_index": judgement_index,
                    "image_reference": image_reference,
                    "image_path": str(image_path),
                    "image_basename": image_path.name,
                    "caption": caption,
                    "references": references,
                    "rating": numeric_rating,
                }
            )
        progress.step(image_path.name)

    if len(stream) % 3:
        raise ValueError(
            "Official Flickr retained judgement stream is not divisible by three: "
            f"{len(stream)}"
        )

    rows: list[dict[str, Any]] = []
    candidate_index_by_image: dict[str, int] = {}
    seen_identity: set[tuple[str, str]] = set()

    for loader_index in range(len(stream) // 3):
        offset = loader_index * 3
        triple = stream[offset : offset + 3]
        captions = [item["caption"] for item in triple]
        references = [item["references"] for item in triple]
        images = [item["image_path"] for item in triple]
        if not (captions[0] == captions[1] == captions[2]):
            raise ValueError(f"Flickr candidate differs within official triple {loader_index}")
        if not (references[0] == references[1] == references[2]):
            raise ValueError(f"Flickr references differ within official triple {loader_index}")
        if not (images[0] == images[1] == images[2]):
            raise ValueError(f"Flickr image differs within official triple {loader_index}")

        identity = (triple[0]["image_basename"], captions[0])
        if identity in seen_identity:
            raise ValueError(f"Duplicate Flickr image/candidate identity: {identity!r}")
        seen_identity.add(identity)

        candidate_index = candidate_index_by_image.get(triple[0]["image_path"], 0)
        candidate_index_by_image[triple[0]["image_path"]] = candidate_index + 1
        ratings = [float(item["rating"]) for item in triple]

        rows.append(
            {
                "official_loader_index": loader_index,
                "source_record_index": triple[0]["source_record_index"],
                "source_mapping_key": triple[0]["source_mapping_key"],
                "source_judgement_indices": [item["source_judgement_index"] for item in triple],
                "image_reference": triple[0]["image_reference"],
                "image_path": triple[0]["image_path"],
                "image_basename": triple[0]["image_basename"],
                "caption": captions[0],
                "candidate_index": candidate_index,
                "ratings": ratings,
                "references": references[0],
                "mean_rating": sum(ratings) / 3.0,
                "identity": identity,
            }
        )

    return rows, {
        "source_images_before_filtering": len(source_records),
        "special_image_skip_count": special_skips,
        "nan_judgement_count": nan_skips,
        "remaining_raw_judgement_rows": len(stream),
        "candidate_groups": len(rows),
        "groups_with_exactly_3_ratings": len(rows),
        "groups_not_containing_exactly_3_ratings": 0,
    }


def build_flickr(
    value: Any,
    roots: Sequence[Path],
    inventory_path: Path,
    expected_inventory_sha256: str,
) -> BuildResult:
    actual_inventory_sha256 = sha256_file(inventory_path)
    if expected_inventory_sha256 and actual_inventory_sha256 != expected_inventory_sha256.lower():
        raise ValueError(
            "Flickr evaluation inventory SHA mismatch: "
            f"{actual_inventory_sha256} != {expected_inventory_sha256.lower()}"
        )

    live_rows, loader_stats = flickr_live_loader_rows(value, roots)
    live_by_identity = {row["identity"]: row for row in live_rows}
    if len(live_by_identity) != len(live_rows):
        raise ValueError("Flickr live-loader identities are not unique")

    inventory_records = result_records(load_json(inventory_path))
    inventory_identities: list[tuple[str, str]] = []
    inventory_human_scores: list[list[float] | None] = []
    seen_inventory: set[tuple[str, str]] = set()

    for inventory_index, record in enumerate(inventory_records):
        image_reference = normalize_text(record.get("image_path", ""))
        caption = normalize_text(record.get("candidate", ""))
        if not image_reference or not caption:
            raise ValueError(f"Flickr inventory row {inventory_index} lacks image_path/candidate")
        identity = (Path(image_reference).name, caption)
        if identity in seen_inventory:
            raise ValueError(f"Duplicate Flickr inventory identity: {identity!r}")
        seen_inventory.add(identity)
        inventory_identities.append(identity)

        human_score = record.get("human_score")
        if human_score is None:
            inventory_human_scores.append(None)
        else:
            if not isinstance(human_score, list) or len(human_score) != 3:
                raise ValueError(f"Flickr inventory row {inventory_index} human_score is not a triple")
            inventory_human_scores.append([float(value) for value in human_score])

    missing = [identity for identity in inventory_identities if identity not in live_by_identity]
    if missing:
        raise ValueError(f"Flickr inventory has {len(missing)} rows absent from live loader: {missing[:10]}")

    captions: list[dict[str, Any]] = []
    images_by_path: OrderedDict[str, dict[str, Any]] = OrderedDict()

    for inventory_index, identity in enumerate(inventory_identities):
        live = live_by_identity[identity]
        inventory_scores = inventory_human_scores[inventory_index]
        if inventory_scores is not None and inventory_scores != live["ratings"]:
            raise ValueError(
                f"Flickr rating triple differs from original result inventory at row {inventory_index}"
            )

        row = {
            "schema_version": SCHEMA_VERSION,
            "dataset": "flickr8k_exp",
            "benchmark": "Flickr8k-Expert",
            "source_key": f"flickr8k_exp:{inventory_index:06d}",
            "source_record_index": live["source_record_index"],
            "source_mapping_key": live["source_mapping_key"],
            "source_judgement_indices": live["source_judgement_indices"],
            "official_loader_index": live["official_loader_index"],
            "original_result_index": inventory_index,
            "original_result_inventory_path": str(inventory_path),
            "original_result_inventory_sha256": actual_inventory_sha256,
            "inventory_contract": FLICKR_INVENTORY_CONTRACT,
            "image_id": live["image_basename"],
            "image_path": live["image_path"],
            "caption": live["caption"],
            "candidate_index": live["candidate_index"],
            "candidate_role": "human_judged_candidate",
            "ratings": live["ratings"],
            "rating_count": 3,
            "mean_rating": live["mean_rating"],
            "ground_truth": live["references"],
            "synthetic": False,
        }
        captions.append(row)

        images_by_path.setdefault(
            live["image_path"],
            {
                "schema_version": SCHEMA_VERSION,
                "dataset": "flickr8k_exp",
                "source_key": f"flickr8k_exp:image:{live['image_basename']}",
                "image_id": live["image_basename"],
                "image_path": live["image_path"],
                "inventory_contract": FLICKR_INVENTORY_CONTRACT,
                "synthetic": False,
            },
        )

    selected_set = set(inventory_identities)
    excluded = [row for row in live_rows if row["identity"] not in selected_set]
    ordered_identity_sha256 = sha256_bytes(
        "".join(
            canonical_json({"image_basename": identity[0], "caption": identity[1]}) + "\n"
            for identity in inventory_identities
        ).encode("utf-8")
    )

    return BuildResult(
        captions=captions,
        images=list(images_by_path.values()),
        source_records=loader_stats["source_images_before_filtering"],
        benchmark_pairs=0,
        extra={
            **loader_stats,
            "live_loader_candidate_rows_before_inventory_filter": len(live_rows),
            "original_result_inventory_rows": len(inventory_records),
            "excluded_live_loader_rows": len(excluded),
            "final_candidate_caption_rows": len(captions),
            "final_unique_evaluation_image_rows": len(images_by_path),
            "ratings_preserved": sum(len(row["ratings"]) for row in captions),
            "ground_truth_reference_count": sum(len(row["ground_truth"]) for row in captions),
            "original_result_inventory_path": str(inventory_path),
            "original_result_inventory_sha256": actual_inventory_sha256,
            "ordered_inventory_identity_sha256": ordered_identity_sha256,
            "inventory_contract": FLICKR_INVENTORY_CONTRACT,
            "paper_reported_candidate_rows": 5644,
            "released_original_result_candidate_rows": len(inventory_records),
            "paper_vs_released_result_difference": len(inventory_records) - 5644,
        },
    )


def pascal_correct_member(record: dict[str, Any]) -> int | None:
    winner = normalize_text(record.get("winner", "")).lower()
    if winner in {"sent1", "sentence1", "caption_a", "a", "1"}:
        return 0
    if winner in {"sent2", "sentence2", "caption_b", "b", "2"}:
        return 1
    label = record.get("label")
    if label in (0, "0"):
        return 0
    if label in (1, "1"):
        return 1
    return None


def build_pascal(value: Any, roots: Sequence[Path]) -> BuildResult:
    pairs = records_from_container(value)
    captions: list[dict[str, Any]] = []
    images_by_path: OrderedDict[str, dict[str, Any]] = OrderedDict()
    progress = Progress("pascal50s_manifest", len(pairs))

    for position, (_, record) in enumerate(pairs):
        pair_index = int(record.get("pair_index", position))
        image_reference = normalize_text(record.get("image_path") or record.get("image_id", ""))
        if not image_reference:
            raise ValueError(f"Pascal pair {pair_index} has no image reference")
        image_path = resolve_image(image_reference, roots)
        image_id = Path(image_reference).name
        caption_a = normalize_text(record.get("caption_a", ""))
        caption_b = normalize_text(record.get("caption_b", ""))
        if not caption_a or not caption_b:
            raise ValueError(f"Pascal pair {pair_index} has an empty pair member")
        correct_member_index = pascal_correct_member(record)

        shared = {
            "schema_version": SCHEMA_VERSION,
            "dataset": "pascal50s",
            "benchmark": "Pascal-50S",
            "pair_index": pair_index,
            "image_id": image_id,
            "image_path": str(image_path),
            "category": record.get("category"),
            "category_id": record.get("category_id"),
            "label": record.get("label"),
            "winner": record.get("winner"),
            "votes": record.get("votes", []),
            "vote_counts": record.get("vote_counts", {}),
            "references": record.get("references", []),
            "correct_member_index": correct_member_index,
            "synthetic": False,
        }
        captions.extend(
            [
                {
                    **shared,
                    "source_key": f"pascal50s:{pair_index:04d}:0",
                    "member_index": 0,
                    "candidate_role": "caption_a",
                    "caption": caption_a,
                },
                {
                    **shared,
                    "source_key": f"pascal50s:{pair_index:04d}:1",
                    "member_index": 1,
                    "candidate_role": "caption_b",
                    "caption": caption_b,
                },
            ]
        )
        images_by_path.setdefault(
            str(image_path),
            {
                "schema_version": SCHEMA_VERSION,
                "dataset": "pascal50s",
                "source_key": f"pascal50s:image:{image_id}",
                "image_id": image_id,
                "image_path": str(image_path),
                "synthetic": False,
            },
        )
        progress.step(f"pair_{pair_index}")

    return BuildResult(
        captions=captions,
        images=list(images_by_path.values()),
        source_records=len(pairs),
        benchmark_pairs=len(pairs),
        extra={"pair_member_rows": len(captions), "official_pair_order_preserved": True},
    )


def official_aro_crop_box(record: dict[str, Any]) -> tuple[int, int, int, int]:
    try:
        x = int(record["bbox_x"])
        y = int(record["bbox_y"])
        w = int(record["bbox_w"])
        h = int(record["bbox_h"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("ARO record has invalid bbox_x/bbox_y/bbox_w/bbox_h") from exc
    if w <= 0 or h <= 0:
        raise ValueError(f"ARO crop has non-positive size: {(x, y, w, h)}")
    return x, y, x + w, y + h


def render_aro_crop(source: Path, box: tuple[int, int, int, int]) -> tuple[bytes, tuple[int, int], tuple[int, int]]:
    with Image.open(source) as image:
        source_size = image.size
        crop = image.convert("RGB").crop(box)
        crop_size = crop.size
        buffer = io.BytesIO()
        crop.save(buffer, format="PNG")
    return buffer.getvalue(), source_size, crop_size


def build_aro(value: Any, roots: Sequence[Path], crop_root: Path, dry_run: bool) -> BuildResult:
    pairs = records_from_container(value)
    captions: list[dict[str, Any]] = []
    images: list[dict[str, Any]] = []
    source_sha_cache: dict[str, str] = {}
    progress = Progress("aro_visual_genome_manifest", len(pairs))
    fully_inside = 0
    partially_outside = 0
    invalid = 0

    for annotation_index, (source_mapping_key, record) in enumerate(pairs):
        source_reference = normalize_text(record.get("image_path") or record.get("image_id", ""))
        if not source_reference:
            raise ValueError(f"ARO record {annotation_index} has no image reference")
        source_image = resolve_image(source_reference, roots)
        crop_box = official_aro_crop_box(record)
        crop_bytes, source_size, crop_size = render_aro_crop(source_image, crop_box)
        width, height = source_size
        left, top, right, bottom = crop_box
        if right <= left or bottom <= top:
            invalid += 1
            raise ValueError(f"ARO crop is completely invalid at annotation {annotation_index}")
        if left >= 0 and top >= 0 and right <= width and bottom <= height:
            fully_inside += 1
        else:
            partially_outside += 1

        source_key = str(source_image)
        source_image_sha256 = source_sha_cache.get(source_key)
        if source_image_sha256 is None:
            source_image_sha256 = sha256_file(source_image)
            source_sha_cache[source_key] = source_image_sha256

        crop_sha256 = sha256_bytes(crop_bytes)
        crop_path = (crop_root / f"aro_vg_{annotation_index:06d}.png").resolve()
        if not dry_run:
            if not crop_path.is_file() or sha256_file(crop_path) != crop_sha256:
                atomic_write_bytes(crop_path, crop_bytes)

        false_caption = normalize_text(record.get("false_caption", ""))
        true_caption = normalize_text(record.get("true_caption", ""))
        if not false_caption or not true_caption:
            raise ValueError(f"ARO record {annotation_index} has an empty caption member")

        relation_info = record.get("relation_info", {})
        if not isinstance(relation_info, dict):
            raise TypeError(f"ARO record {annotation_index} relation_info is not an object")

        pair_id = f"aro_visual_genome:{annotation_index:06d}"
        original_bbox = [
            int(record["bbox_x"]),
            int(record["bbox_y"]),
            int(record["bbox_w"]),
            int(record["bbox_h"]),
        ]
        provenance = {
            "pair_id": pair_id,
            "pair_index": annotation_index,
            "annotation_index": annotation_index,
            "source_annotation_index": annotation_index,
            "source_mapping_key": source_mapping_key,
            "source_image_path": str(source_image),
            "source_image_sha256": source_image_sha256,
            "original_bbox_xywh": original_bbox,
            "effective_crop_xyxy": list(crop_box),
            "crop_width": crop_size[0],
            "crop_height": crop_size[1],
            "crop_sha256": crop_sha256,
            "crop_contract": ARO_CROP_CONTRACT,
        }

        shared = {
            "schema_version": SCHEMA_VERSION,
            "dataset": "aro_visual_genome",
            "benchmark": "ARO Visual Genome Relations",
            **provenance,
            "source_image_id": str(record.get("image_id", Path(source_reference).stem)),
            "image_id": f"aro_vg_{annotation_index:06d}",
            "image_path": str(crop_path),
            "crop_box_xyxy": list(crop_box),
            "crop_box_xywh": original_bbox,
            "primary_object_id": str(record.get("primary_object_id", "")),
            "primary_object_name": normalize_text(record.get("primary_object_name", "")),
            "relation_name": normalize_text(record.get("relation_name", relation_info.get("name", ""))),
            "relation_info": relation_info,
            "correct_member_index": 1,
            "synthetic": False,
        }
        captions.extend(
            [
                {
                    **shared,
                    "source_key": f"{pair_id}:0",
                    "member_index": 0,
                    "candidate_role": "negative",
                    "caption": false_caption,
                },
                {
                    **shared,
                    "source_key": f"{pair_id}:1",
                    "member_index": 1,
                    "candidate_role": "positive",
                    "caption": true_caption,
                },
            ]
        )
        images.append(
            {
                "schema_version": SCHEMA_VERSION,
                "dataset": "aro_visual_genome",
                "source_key": f"aro_visual_genome:image:{annotation_index:06d}",
                **provenance,
                "image_id": f"aro_vg_{annotation_index:06d}",
                "image_path": str(crop_path),
                "crop_box_xyxy": list(crop_box),
                "crop_box_xywh": original_bbox,
                "synthetic": False,
            }
        )
        progress.step(f"pair_{annotation_index}")

    return BuildResult(
        captions=captions,
        images=images,
        source_records=len(pairs),
        benchmark_pairs=len(pairs),
        extra={
            "negative_first_positive_second": True,
            "correct_member_index": 1,
            "official_crop_formula": "(bbox_x,bbox_y,bbox_x+bbox_w,bbox_y+bbox_h)",
            "crop_contract": ARO_CROP_CONTRACT,
            "crop_root": str(crop_root.resolve()),
            "unique_source_images": len(source_sha_cache),
            "official_relation_crop_units": len(images),
            "boxes_fully_inside_image_bounds": fully_inside,
            "boxes_partially_outside_image_bounds": partially_outside,
            "boxes_completely_invalid": invalid,
            "boxes_changed_by_clamping": partially_outside,
            "clamping_applied": False,
        },
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=sorted(SUPPORTED_DATASETS))
    parser.add_argument("--source-json", required=True, type=Path)
    parser.add_argument("--image-root", action="append", default=[])
    parser.add_argument("--caption-manifest", required=True, type=Path)
    parser.add_argument("--image-manifest", required=True, type=Path)
    parser.add_argument("--summary-json", required=True, type=Path)
    parser.add_argument("--aro-crop-root", type=Path)
    parser.add_argument("--flickr-evaluation-inventory", type=Path)
    parser.add_argument("--flickr-evaluation-inventory-sha256", default="")
    parser.add_argument("--expected-source-rows", type=int, default=0)
    parser.add_argument("--expected-caption-rows", type=int, default=0)
    parser.add_argument("--expected-image-rows", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    source = args.source_json.expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    roots = split_roots(args.image_root)
    if not roots:
        raise ValueError("At least one --image-root is required")
    for root in roots:
        if not root.is_dir():
            raise NotADirectoryError(root)

    value = load_json(source)
    if args.dataset == "flickr8k_exp":
        if args.flickr_evaluation_inventory is None:
            raise ValueError("--flickr-evaluation-inventory is required for flickr8k_exp")
        inventory = args.flickr_evaluation_inventory.expanduser().resolve()
        if not inventory.is_file():
            raise FileNotFoundError(inventory)
        result = build_flickr(value, roots, inventory, args.flickr_evaluation_inventory_sha256)
    elif args.dataset == "pascal50s":
        result = build_pascal(value, roots)
    else:
        if args.aro_crop_root is None:
            raise ValueError("--aro-crop-root is required for aro_visual_genome")
        result = build_aro(value, roots, args.aro_crop_root.expanduser().resolve(), args.dry_run)

    if args.expected_source_rows and result.source_records != args.expected_source_rows:
        raise ValueError(
            f"Source row count mismatch: {result.source_records} != {args.expected_source_rows}"
        )
    if args.expected_caption_rows and len(result.captions) != args.expected_caption_rows:
        raise ValueError(
            f"Caption row count mismatch: {len(result.captions)} != {args.expected_caption_rows}"
        )
    if args.expected_image_rows and len(result.images) != args.expected_image_rows:
        raise ValueError(f"Image row count mismatch: {len(result.images)} != {args.expected_image_rows}")

    summary = {
        "schema_version": SCHEMA_VERSION,
        "stage": "benchmark_manifest",
        "status": "dry_run_passed" if args.dry_run else "passed",
        "dataset": args.dataset,
        "source_json": str(source),
        "source_sha256": sha256_file(source),
        "builder": str(Path(__file__).resolve()),
        "builder_sha256": sha256_file(Path(__file__).resolve()),
        "image_roots": [str(path) for path in roots],
        "caption_manifest": str(args.caption_manifest.expanduser().resolve()),
        "image_manifest": str(args.image_manifest.expanduser().resolve()),
        "source_records": result.source_records,
        "benchmark_pairs": result.benchmark_pairs,
        "caption_rows": len(result.captions),
        "image_rows": len(result.images),
        "caption_dependent_deduplication": False,
        "dry_run": bool(args.dry_run),
        "generated_outputs": 0 if args.dry_run else 2,
        "model_imported": False,
        "model_initialized": False,
        "inference_started": False,
        "wall_clock_seconds": round(time.perf_counter() - started, 6),
        "completed_utc": utc_now(),
        **result.extra,
    }

    if args.dry_run:
        print(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True))
        return

    caption_path = args.caption_manifest.expanduser().resolve()
    image_path = args.image_manifest.expanduser().resolve()
    caption_count = atomic_write_jsonl(caption_path, result.captions)
    image_count = atomic_write_jsonl(image_path, result.images)
    if caption_count != len(result.captions) or image_count != len(result.images):
        raise RuntimeError("Atomic JSONL write count mismatch")
    summary["caption_manifest_sha256"] = sha256_file(caption_path)
    summary["image_manifest_sha256"] = sha256_file(image_path)
    atomic_write_json(args.summary_json.expanduser().resolve(), summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
