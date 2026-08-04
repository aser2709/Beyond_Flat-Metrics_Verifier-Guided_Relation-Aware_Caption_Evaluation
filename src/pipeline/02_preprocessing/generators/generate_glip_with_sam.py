#!/usr/bin/env python3
from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import re
import sys
import tempfile
import time
import traceback
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[4]
EXTRA_PYTHONPATHS = [
    os.environ.get("HIFI_RUNTIME_ROOT", str(REPO_ROOT / "src" / "hifi_runtime")),
    os.environ.get("MODIFIED_LAVIS_ROOT", str(REPO_ROOT / "third_party" / "lavis_patch")),
]

REQUIRED_OUTPUT_KEYS = (
    "grounded_bboxes",
    "grounded_scores",
    "grounded_phrase_masks",
    "grounded_phrases",
    "grounded_phrase_entities",
)

HISTORICAL_SOURCE_SHA256 = "a9e157df572acd9426f69f48aa8a3e22438a1e21b4b51143c603c635258db779"

SUPPORTED_IMAGE_SUFFIXES = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
    ".tif",
    ".tiff",
}


def env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    value = raw.strip().lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off", ""}:
        return False
    raise ValueError(f"{name} must be a boolean value, got {raw!r}")


def env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return int(raw)


def env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    value = float(raw)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {raw!r}")
    return value


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=str(path.parent),
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def atomic_save_npy(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".npy",
        dir=str(path.parent),
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            np.save(handle, payload, allow_pickle=True)
            handle.flush()
            os.fsync(handle.fileno())
        validate_glip_with_sam_file(temporary)
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


class Progress:
    def __init__(self, total: int, label: str) -> None:
        self.total = max(0, int(total))
        self.label = label
        self.started = time.perf_counter()
        self.done = 0
        self._rtpt = None
        if self.total > 0:
            try:
                from rtpt.rtpt import RTPT
                initials = os.environ.get("RTPT_INITIALS", "AH")[:4] or "AH"
                self._rtpt = RTPT(
                    name_initials=initials,
                    experiment_name=label[:32],
                    max_iterations=self.total,
                )
                self._rtpt.start()
            except Exception:
                self._rtpt = None

    def step(self, subtitle: str = "") -> None:
        self.done += 1
        if self._rtpt is not None:
            try:
                self._rtpt.step(subtitle=subtitle[:80])
            except Exception:
                self._rtpt = None
        elapsed = time.perf_counter() - self.started
        remaining = (
            elapsed / self.done * max(0, self.total - self.done)
            if self.done
            else 0.0
        )
        if (
            self.done == 1
            or self.done == self.total
            or self.done % 25 == 0
        ):
            print(
                f"[RTPT] {self.label} {self.done}/{self.total} "
                f"elapsed={elapsed:.2f}s remaining={remaining:.2f}s "
                f"item={subtitle}",
                flush=True,
            )


@dataclass(frozen=True)
class Config:
    dataset: str
    glip_raw_dir: Path
    image_dir: Path
    output_dir: Path
    sam_checkpoint: Path
    summary_path: Path
    only_image: str
    limit_images: int
    glip_thr: float
    total_parts: int
    cur_part: int
    dry_run: bool
    fail_fast: bool
    force: bool
    require_complete_inputs: bool
    run_id: str


@dataclass
class Runtime:
    torch: Any
    bboxes2masks: Any
    sam_predictor: Any
    device: str


def derive_shard_id(image_dir: Path) -> str:
    match = re.fullmatch(r"part(\d+)_of_(\d+)", image_dir.name)
    if match:
        return f"part{int(match.group(1)):03d}_of_{int(match.group(2)):03d}"
    for key in (
        "PREPROCESS_SHARD_INDEX",
        "SHARD_INDEX",
        "CUR_PART",
    ):
        raw = os.environ.get(key, "").strip()
        if raw:
            try:
                return f"part{int(raw):03d}"
            except ValueError:
                return re.sub(r"[^A-Za-z0-9_.-]+", "_", raw)
    return f"pid{os.getpid()}"


def build_config() -> Config:
    glip_raw_dir = Path(
        os.environ.get(
            "GLIP_RAW_DIR",
            str(Path(os.environ.get("HIFI_OUTPUT_ROOT", "outputs")) / "pascal50s" / "GLIP"),
        )
    ).expanduser()
    image_dir = Path(
        os.environ.get(
            "PASCAL_IMAGES_DIR",
            str(Path(os.environ.get("HIFI_DATA_ROOT", "datasets")) / "pascal50s" / "images"),
        )
    ).expanduser()
    output_dir = Path(
        os.environ.get(
            "GLIP_WITH_SAM_OUT_DIR",
            str(Path(os.environ.get("HIFI_OUTPUT_ROOT", "outputs")) / "pascal50s" / "GLIP_with_SAM"),
        )
    ).expanduser()
    sam_checkpoint = Path(
        os.environ.get(
            "SAM_CHECKPOINT",
            str(
                Path(os.environ.get("HIFI_CHECKPOINT_ROOT", "checkpoints"))
                / "sam_vit_h_4b8939.pth"
            ),
        )
    ).expanduser()

    run_id = (
        os.environ.get("PREPROCESS_RUN_ID")
        or os.environ.get("RUN_ID")
        or "manual"
    )
    safe_run_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", run_id)
    shard_id = derive_shard_id(image_dir)

    explicit_summary = (
        os.environ.get("GLIP_WITH_SAM_GENERATOR_SUMMARY_JSON")
        or os.environ.get("PREPROCESS_GENERATOR_SUMMARY_JSON")
    )
    if explicit_summary:
        summary_path = Path(explicit_summary).expanduser()
    else:
        summary_path = (
            output_dir
            / "_generator_summaries"
            / f"glip_with_sam_{safe_run_id}_{shard_id}.json"
        )

    config = Config(
        dataset=os.environ.get("DATASET", "unknown"),
        glip_raw_dir=glip_raw_dir,
        image_dir=image_dir,
        output_dir=output_dir,
        sam_checkpoint=sam_checkpoint,
        summary_path=summary_path,
        only_image=os.environ.get("ONLY_IMAGE", "").strip(),
        limit_images=env_int("LIMIT_IMAGES", 0),
        glip_thr=env_float("GLIP_THR", 0.0),
        total_parts=env_int("TOTAL_PARTS", 1),
        cur_part=env_int("CUR_PART", 0),
        dry_run=env_bool("PREPROCESS_GENERATOR_DRY_RUN", False),
        fail_fast=env_bool("PREPROCESS_FAIL_FAST", True),
        force=env_bool("PREPROCESS_FORCE", False),
        require_complete_inputs=env_bool(
            "PREPROCESS_REQUIRE_COMPLETE_INPUTS",
            True,
        ),
        run_id=run_id,
    )

    if config.limit_images < 0:
        raise ValueError("LIMIT_IMAGES must be >= 0")
    if config.total_parts < 1:
        raise ValueError("TOTAL_PARTS must be >= 1")
    if config.cur_part < 0 or config.cur_part >= config.total_parts:
        raise ValueError("CUR_PART must be in [0, TOTAL_PARTS)")
    return config


def list_images(image_dir: Path) -> list[Path]:
    if not image_dir.is_dir():
        raise NotADirectoryError(f"Image directory not found: {image_dir}")
    images = sorted(
        (
            path
            for path in image_dir.iterdir()
            if (path.is_file() or path.is_symlink())
            and path.suffix.lower() in SUPPORTED_IMAGE_SUFFIXES
        ),
        key=lambda path: path.name,
    )
    if not images:
        raise RuntimeError(f"No supported images found in: {image_dir}")
    stems = [path.stem for path in images]
    duplicates = sorted({stem for stem in stems if stems.count(stem) > 1})
    if duplicates:
        raise RuntimeError(
            "Duplicate image stems would collide in output naming: "
            + ", ".join(duplicates[:20])
        )
    return images


def select_images(config: Config) -> tuple[list[Path], bool]:
    images = list_images(config.image_dir)

    if config.only_image:
        only_basename = Path(config.only_image).name
        images = [path for path in images if path.name == only_basename]
        if not images:
            raise ValueError(
                f"ONLY_IMAGE={config.only_image!r} not found in {config.image_dir}"
            )

    if config.limit_images > 0:
        images = images[: config.limit_images]

    already_physical_shard = bool(
        re.fullmatch(r"part\d+_of_\d+", config.image_dir.name)
    )

    if config.total_parts > 1 and not already_physical_shard:
        count = len(images)
        part_size = count // config.total_parts
        begin = part_size * config.cur_part
        end = (
            count
            if config.cur_part == config.total_parts - 1
            else part_size * (config.cur_part + 1)
        )
        images = images[begin:end]
    return images, already_physical_shard


def load_scalar_dict(path: Path, label: str) -> dict[str, Any]:
    value = np.load(path, allow_pickle=True)
    if getattr(value, "shape", None) != ():
        raise TypeError(
            f"{label} must be a scalar object array, got shape={value.shape}"
        )
    obj = value.item()
    if not isinstance(obj, dict):
        raise TypeError(f"{label} root must be dict, got {type(obj).__name__}")
    return obj


def validate_raw_object(obj: dict[str, Any], path: Path | None = None) -> dict[str, int]:
    phrase_records = 0
    detections = 0
    for candidate, records in obj.items():
        if not isinstance(candidate, str):
            raise TypeError("Raw GLIP candidate key must be a string")
        if not isinstance(records, (list, tuple)):
            raise TypeError(
                f"Raw GLIP candidate {candidate!r} must map to list/tuple"
            )
        for record_index, record in enumerate(records):
            phrase_records += 1
            if not isinstance(record, dict):
                raise TypeError(
                    f"Raw GLIP phrase record {record_index} for {candidate!r} "
                    "must be a dict"
                )
            required = {"caption", "entities", "bboxes", "labels", "scores"}
            missing = sorted(required - set(record))
            if missing:
                raise KeyError(
                    f"Raw GLIP phrase record missing keys: {', '.join(missing)}"
                )
            if not isinstance(record["caption"], str):
                raise TypeError("Raw GLIP caption must be a string")
            if not isinstance(record["entities"], (list, tuple)):
                raise TypeError("Raw GLIP entities must be list/tuple")
            if not all(isinstance(entity, str) for entity in record["entities"]):
                raise TypeError("Raw GLIP entities must contain strings")

            boxes = np.asarray(record["bboxes"])
            labels = np.asarray(record["labels"])
            scores = np.asarray(record["scores"])
            if boxes.ndim != 2 or boxes.shape[1] != 4:
                raise ValueError(f"Raw GLIP bboxes shape must be (N,4), got {boxes.shape}")
            if labels.ndim != 1:
                raise ValueError(f"Raw GLIP labels must be 1-D, got {labels.shape}")
            if scores.ndim != 1:
                raise ValueError(f"Raw GLIP scores must be 1-D, got {scores.shape}")
            if not (len(boxes) == len(labels) == len(scores)):
                raise ValueError("Raw GLIP bboxes/labels/scores lengths differ")
            if boxes.size and not np.isfinite(boxes.astype(np.float64)).all():
                raise ValueError("Raw GLIP bboxes contain non-finite values")
            if scores.size and not np.isfinite(scores.astype(np.float64)).all():
                raise ValueError("Raw GLIP scores contain non-finite values")
            detections += len(boxes)
    return {
        "candidates": len(obj),
        "phrase_records": phrase_records,
        "detections": detections,
    }


def validate_raw_file(path: Path) -> tuple[dict[str, Any], dict[str, int]]:
    obj = load_scalar_dict(path, "Raw GLIP artifact")
    return obj, validate_raw_object(obj, path)


def validate_glip_with_sam_object(
    obj: dict[str, Any],
    expected_candidate_keys: Iterable[str] | None = None,
) -> dict[str, int]:
    if expected_candidate_keys is not None:
        expected = set(expected_candidate_keys)
        actual = set(obj)
        if actual != expected:
            raise ValueError(
                "GLIP+SAM candidate keys differ from raw GLIP: "
                f"missing={sorted(expected - actual)[:10]}, "
                f"extra={sorted(actual - expected)[:10]}"
            )

    phrases = 0
    entities = 0
    masks = 0

    for candidate, result in obj.items():
        if not isinstance(candidate, str):
            raise TypeError("GLIP+SAM candidate key must be a string")
        if not isinstance(result, dict):
            raise TypeError(f"GLIP+SAM candidate {candidate!r} must map to dict")
        missing = sorted(set(REQUIRED_OUTPUT_KEYS) - set(result))
        if missing:
            raise KeyError(
                f"GLIP+SAM candidate missing keys: {', '.join(missing)}"
            )
        lengths = {key: len(result[key]) for key in REQUIRED_OUTPUT_KEYS}
        if len(set(lengths.values())) != 1:
            raise ValueError(
                f"GLIP+SAM phrase-level lengths differ for {candidate!r}: {lengths}"
            )

        phrase_count = lengths["grounded_phrases"]
        phrases += phrase_count
        for phrase_index in range(phrase_count):
            phrase = result["grounded_phrases"][phrase_index]
            phrase_entities = result["grounded_phrase_entities"][phrase_index]
            phrase_bboxes = result["grounded_bboxes"][phrase_index]
            phrase_scores = result["grounded_scores"][phrase_index]
            phrase_masks = result["grounded_phrase_masks"][phrase_index]

            if not isinstance(phrase, str):
                raise TypeError("GLIP+SAM grounded phrase must be a string")
            if not all(
                isinstance(value, (list, tuple))
                for value in (
                    phrase_entities,
                    phrase_bboxes,
                    phrase_scores,
                    phrase_masks,
                )
            ):
                raise TypeError(
                    "GLIP+SAM phrase entities/bboxes/scores/masks must be lists"
                )
            entity_lengths = (
                len(phrase_entities),
                len(phrase_bboxes),
                len(phrase_scores),
                len(phrase_masks),
            )
            if len(set(entity_lengths)) != 1:
                raise ValueError(
                    "GLIP+SAM entity-level lengths differ: "
                    f"{entity_lengths}"
                )

            for entity, boxes_value, scores_value, masks_value in zip(
                phrase_entities,
                phrase_bboxes,
                phrase_scores,
                phrase_masks,
            ):
                entities += 1
                if not isinstance(entity, str):
                    raise TypeError("GLIP+SAM entity must be a string")
                boxes = np.asarray(boxes_value)
                scores = np.asarray(scores_value)
                mask_array = np.asarray(masks_value)
                if boxes.ndim != 2 or boxes.shape[1] != 4:
                    raise ValueError(
                        f"GLIP+SAM entity bboxes must have shape (N,4), got {boxes.shape}"
                    )
                if scores.ndim != 1:
                    raise ValueError(
                        f"GLIP+SAM entity scores must be 1-D, got {scores.shape}"
                    )
                if mask_array.ndim not in (3, 4):
                    raise ValueError(
                        f"GLIP+SAM entity masks must be 3-D or 4-D, got {mask_array.shape}"
                    )
                if not (
                    len(boxes) == len(scores) == int(mask_array.shape[0])
                ):
                    raise ValueError(
                        "GLIP+SAM entity bboxes/scores/masks lengths differ"
                    )
                masks += int(mask_array.shape[0])
    return {
        "candidates": len(obj),
        "phrases": phrases,
        "entities": entities,
        "masks": masks,
    }


def validate_glip_with_sam_file(
    path: Path,
    expected_candidate_keys: Iterable[str] | None = None,
) -> tuple[dict[str, Any], dict[str, int]]:
    obj = load_scalar_dict(path, "GLIP+SAM artifact")
    return obj, validate_glip_with_sam_object(obj, expected_candidate_keys)


def load_runtime(config: Config) -> Runtime:
    for path_value in reversed(EXTRA_PYTHONPATHS):
        path = Path(path_value)
        if path.exists() and path_value not in sys.path:
            sys.path.insert(0, path_value)

    import torch
    from mask_utils import bboxes2masks
    from segment_anything import SamPredictor, sam_model_registry

    if not config.sam_checkpoint.is_file():
        raise FileNotFoundError(f"SAM checkpoint not found: {config.sam_checkpoint}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = sam_model_registry["vit_h"](
        checkpoint=str(config.sam_checkpoint)
    ).to(device)
    predictor = SamPredictor(model)
    return Runtime(
        torch=torch,
        bboxes2masks=bboxes2masks,
        sam_predictor=predictor,
        device=device,
    )


def process_one_candidate(
    glip_gpt_result_one_cand: list[dict[str, Any]] | tuple[dict[str, Any], ...],
    runtime: Runtime,
    image_path: str,
    glip_thr: float,
) -> dict[str, Any]:
    if len(glip_gpt_result_one_cand) == 0:
        return {key: [] for key in REQUIRED_OUTPUT_KEYS}

    grounded_phrases = []
    grounded_bboxes = []
    grounded_scores = []
    grounded_phrase_entities = []
    grounded_phrase_masks = []

    for phrase_result in glip_gpt_result_one_cand:
        phrase = phrase_result["caption"]
        entities = phrase_result["entities"]
        bboxes = np.asarray(phrase_result["bboxes"]).tolist()
        labels = np.asarray(phrase_result["labels"]).tolist()
        scores = np.asarray(phrase_result["scores"]).tolist()

        phrase_bboxes = []
        phrase_entities = []
        phrase_masks = []
        phrase_scores = []

        for entity_index, entity in enumerate(entities):
            label_index = entity_index + 1
            selected_positions = [
                index
                for index in range(len(labels))
                if labels[index] == label_index and scores[index] > glip_thr
            ]
            entity_bboxes = [bboxes[index] for index in selected_positions]
            entity_scores = [scores[index] for index in selected_positions]

            if entity_bboxes:
                entity_masks = runtime.bboxes2masks(
                    runtime.sam_predictor,
                    image_path,
                    runtime.torch.as_tensor(entity_bboxes),
                    runtime.device,
                ).cpu().numpy()

                phrase_bboxes.append(entity_bboxes)
                phrase_masks.append(entity_masks)
                phrase_entities.append(entity)
                phrase_scores.append(entity_scores)

        grounded_bboxes.append(phrase_bboxes)
        grounded_scores.append(phrase_scores)
        grounded_phrase_masks.append(phrase_masks)
        grounded_phrases.append(phrase)
        grounded_phrase_entities.append(phrase_entities)

    return {
        "grounded_bboxes": grounded_bboxes,
        "grounded_scores": grounded_scores,
        "grounded_phrase_masks": grounded_phrase_masks,
        "grounded_phrases": grounded_phrases,
        "grounded_phrase_entities": grounded_phrase_entities,
    }


def generate_one(
    raw_obj: dict[str, Any],
    runtime: Runtime,
    image_path: Path,
    glip_thr: float,
) -> dict[str, Any]:
    output = {}
    for candidate, records in raw_obj.items():
        output[candidate] = process_one_candidate(
            records,
            runtime,
            str(image_path),
            glip_thr,
        )
    validate_glip_with_sam_object(output, raw_obj.keys())
    return output


def make_summary_base(config: Config, selected_images: list[Path], physical_shard: bool) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "stage": "glip_with_sam",
        "dataset": config.dataset,
        "status": "running",
        "generator_path": str(Path(__file__).resolve()),
        "generator_sha256": sha256_file(Path(__file__).resolve()),
        "historical_source_sha256": HISTORICAL_SOURCE_SHA256,
        "created_at_utc": utc_now(),
        "run_id": config.run_id,
        "dry_run": config.dry_run,
        "runtime_initialized": False,
        "glip_raw_dir": str(config.glip_raw_dir),
        "image_dir": str(config.image_dir),
        "output_dir": str(config.output_dir),
        "sam_checkpoint": str(config.sam_checkpoint),
        "summary_path": str(config.summary_path),
        "glip_threshold": config.glip_thr,
        "total_parts": config.total_parts,
        "cur_part": config.cur_part,
        "physical_shard": physical_shard,
        "only_image": config.only_image or None,
        "limit_images": config.limit_images,
        "selected_images": len(selected_images),
        "valid_raw_inputs": 0,
        "missing_raw_inputs": 0,
        "invalid_raw_inputs": 0,
        "valid_existing_outputs": 0,
        "invalid_existing_outputs": 0,
        "missing_outputs": 0,
        "needs_generation": 0,
        "would_generate_outputs": 0,
        "blocked_missing_raw": 0,
        "blocked_invalid_raw": 0,
        "generated_outputs": 0,
        "regenerated_invalid_outputs": 0,
        "failed_images": 0,
        "skipped_valid_outputs": 0,
        "force": config.force,
        "fail_fast": config.fail_fast,
        "require_complete_inputs": config.require_complete_inputs,
        "images": [],
    }


def main() -> int:
    started = time.perf_counter()
    config = build_config()
    selected_images, physical_shard = select_images(config)
    summary = make_summary_base(config, selected_images, physical_shard)
    runtime: Runtime | None = None
    exit_code = 0

    try:
        if not config.glip_raw_dir.is_dir():
            raise NotADirectoryError(f"GLIP raw directory not found: {config.glip_raw_dir}")
        config.output_dir.mkdir(parents=True, exist_ok=True)
        if not config.dry_run and not config.sam_checkpoint.is_file():
            raise FileNotFoundError(f"SAM checkpoint not found: {config.sam_checkpoint}")

        scan_progress = Progress(len(selected_images), "glip_with_sam_scan")
        plans: list[dict[str, Any]] = []

        for image_path in selected_images:
            stem = image_path.stem
            raw_path = config.glip_raw_dir / f"{stem}.npy"
            output_path = config.output_dir / f"{stem}.npy"
            record: dict[str, Any] = {
                "image_name": image_path.name,
                "image_path": str(image_path),
                "raw_path": str(raw_path),
                "output_path": str(output_path),
                "raw_status": None,
                "output_status": None,
                "action": None,
            }

            raw_obj: dict[str, Any] | None = None
            raw_error: dict[str, str] | None = None
            if not raw_path.is_file():
                record["raw_status"] = "missing"
                summary["missing_raw_inputs"] += 1
            else:
                try:
                    raw_obj, raw_stats = validate_raw_file(raw_path)
                    record["raw_status"] = "valid"
                    record["raw_stats"] = raw_stats
                    summary["valid_raw_inputs"] += 1
                except Exception as exc:
                    record["raw_status"] = "invalid"
                    raw_error = {
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    }
                    record["raw_error"] = raw_error
                    summary["invalid_raw_inputs"] += 1

            output_valid = False
            if output_path.is_file() and not config.force:
                try:
                    expected_keys = raw_obj.keys() if raw_obj is not None else None
                    _, output_stats = validate_glip_with_sam_file(
                        output_path,
                        expected_keys,
                    )
                    record["output_status"] = "valid"
                    record["output_stats"] = output_stats
                    output_valid = True
                    summary["valid_existing_outputs"] += 1
                    summary["skipped_valid_outputs"] += 1
                    record["action"] = "skip_valid_output"
                except Exception as exc:
                    record["output_status"] = "invalid"
                    record["output_error"] = {
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    }
                    summary["invalid_existing_outputs"] += 1
            elif output_path.is_file() and config.force:
                record["output_status"] = "valid_or_invalid_forced"
            else:
                record["output_status"] = "missing"
                summary["missing_outputs"] += 1

            if not output_valid:
                summary["needs_generation"] += 1
                if raw_obj is None:
                    if record["raw_status"] == "missing":
                        summary["blocked_missing_raw"] += 1
                        record["action"] = "blocked_missing_raw"
                    else:
                        summary["blocked_invalid_raw"] += 1
                        record["action"] = "blocked_invalid_raw"
                else:
                    summary["would_generate_outputs"] += 1
                    record["action"] = (
                        "would_regenerate_invalid_output"
                        if record["output_status"] == "invalid"
                        else "would_generate"
                    )
                    plans.append(
                        {
                            "image_path": image_path,
                            "raw_path": raw_path,
                            "output_path": output_path,
                            "raw_obj": raw_obj,
                            "record": record,
                            "was_invalid": record["output_status"] == "invalid",
                        }
                    )

            summary["images"].append(record)
            scan_progress.step(image_path.name)

        incomplete_inputs = (
            summary["blocked_missing_raw"] + summary["blocked_invalid_raw"]
        )

        if config.dry_run:
            if incomplete_inputs and config.require_complete_inputs:
                summary["status"] = "dry_run_incomplete"
                exit_code = 1
            else:
                summary["status"] = "dry_run_passed"
            return exit_code

        if incomplete_inputs and config.require_complete_inputs:
            summary["status"] = "failed_incomplete_inputs"
            exit_code = 1
            return exit_code

        if plans:
            runtime = load_runtime(config)
            summary["runtime_initialized"] = True
            generation_progress = Progress(len(plans), "glip_with_sam_generate")

            for plan in plans:
                record = plan["record"]
                try:
                    output = generate_one(
                        plan["raw_obj"],
                        runtime,
                        plan["image_path"],
                        config.glip_thr,
                    )
                    atomic_save_npy(plan["output_path"], output)
                    validate_glip_with_sam_file(
                        plan["output_path"],
                        plan["raw_obj"].keys(),
                    )
                    record["action"] = "generated"
                    record["output_status"] = "valid_generated"
                    summary["generated_outputs"] += 1
                    if plan["was_invalid"]:
                        summary["regenerated_invalid_outputs"] += 1
                except Exception as exc:
                    summary["failed_images"] += 1
                    record["action"] = "failed_generation"
                    record["generation_error"] = {
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                        "traceback": traceback.format_exc(),
                    }
                    if config.fail_fast:
                        raise
                finally:
                    generation_progress.step(plan["image_path"].name)
                    gc.collect()

        if summary["failed_images"]:
            summary["status"] = "failed"
            exit_code = 1
        elif incomplete_inputs:
            summary["status"] = "completed_with_blocked_inputs"
            exit_code = 1
        else:
            summary["status"] = "passed"
        return exit_code

    except Exception as exc:
        summary["status"] = "failed"
        summary["error_type"] = type(exc).__name__
        summary["error"] = str(exc)
        summary["traceback"] = traceback.format_exc()
        return 1
    finally:
        summary["completed_at_utc"] = utc_now()
        summary["wall_clock_seconds"] = round(
            time.perf_counter() - started,
            6,
        )
        summary["runtime_initialized"] = runtime is not None
        atomic_write_json(config.summary_path, summary)
        print(
            f"Status: {summary['status']}\n"
            f"Selected images: {summary['selected_images']}\n"
            f"Valid raw inputs: {summary['valid_raw_inputs']}\n"
            f"Missing raw inputs: {summary['missing_raw_inputs']}\n"
            f"Invalid raw inputs: {summary['invalid_raw_inputs']}\n"
            f"Valid existing outputs: {summary['valid_existing_outputs']}\n"
            f"Invalid existing outputs: {summary['invalid_existing_outputs']}\n"
            f"Would generate outputs: {summary['would_generate_outputs']}\n"
            f"Generated outputs: {summary['generated_outputs']}\n"
            f"Runtime initialized: {summary['runtime_initialized']}\n"
            f"Summary JSON: {config.summary_path}",
            flush=True,
        )


if __name__ == "__main__":
    raise SystemExit(main())
