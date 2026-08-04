#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import re
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from rtpt.rtpt import RTPT


IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
}

SAM_MODEL_TYPE = os.environ.get(
    "SAM_MODEL_TYPE",
    "vit_h",
).strip()

SAM_CHECKPOINT = Path(
    os.environ.get(
        "SAM_CHECKPOINT",
        (
            str(
                Path(os.environ.get("HIFI_CHECKPOINT_ROOT", "checkpoints"))
                / "sam_vit_h_4b8939.pth"
            )
        ),
    )
).expanduser()

IMAGES_DIR = Path(
    os.environ.get(
        "PREPROCESS_IMAGE_DIR",
        os.environ.get(
            "IMAGE_DIR",
            os.environ.get(
                "PASCAL_IMAGES_DIR",
                str(Path(os.environ.get("HIFI_DATA_ROOT", "datasets")) / "pascal50s" / "images"),
            ),
        ),
    )
).expanduser()

OUT_DIR = Path(
    os.environ.get(
        "SAM_OUT_DIR",
        str(Path(os.environ.get("HIFI_OUTPUT_ROOT", "outputs")) / "pascal50s" / "SAM"),
    )
).expanduser()

ONLY_IMAGE = os.environ.get(
    "ONLY_IMAGE",
    "",
).strip()

LIMIT_IMAGES = int(
    os.environ.get(
        "LIMIT_IMAGES",
        "0",
    )
)

DATASET = os.environ.get(
    "DATASET",
    "unknown_dataset",
).strip()

RTPT_INITIALS = os.environ.get(
    "RTPT_INITIALS",
    "AH",
).strip()

DRY_RUN = os.environ.get(
    "PREPROCESS_GENERATOR_DRY_RUN",
    "0",
).strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}

FAIL_FAST = os.environ.get(
    "PREPROCESS_FAIL_FAST",
    "1",
).strip().lower() not in {
    "0",
    "false",
    "no",
    "off",
}

RUN_ID = os.environ.get(
    "PREPROCESS_RUN_ID",
    os.environ.get(
        "RUN_ID",
        "manual",
    ),
).strip()

SHARD_INDEX = int(
    os.environ.get(
        "PREPROCESS_SHARD_INDEX",
        os.environ.get(
            "CUR_PART",
            "0",
        ),
    )
)

SHARD_COUNT = int(
    os.environ.get(
        "PREPROCESS_SHARD_COUNT",
        os.environ.get(
            "TOTAL_PARTS",
            "1",
        ),
    )
)


def sanitize_component(value: str) -> str:
    cleaned = re.sub(
        r"[^A-Za-z0-9_.-]+",
        "_",
        value.strip(),
    ).strip("._")

    return cleaned or "manual"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_write_json(
    path: Path,
    value: dict[str, Any],
) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )

    temporary_path = Path(temporary_name)

    try:
        with os.fdopen(
            fd,
            "w",
            encoding="utf-8",
        ) as handle:
            json.dump(
                value,
                handle,
                indent=2,
                ensure_ascii=False,
            )
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())

        os.replace(
            temporary_path,
            path,
        )

    except Exception:
        temporary_path.unlink(
            missing_ok=True,
        )
        raise


def atomic_save_numpy(
    path: Path,
    value: Any,
) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )

    temporary_path = Path(temporary_name)

    try:
        with os.fdopen(
            fd,
            "wb",
        ) as handle:
            np.save(
                handle,
                value,
                allow_pickle=True,
            )
            handle.flush()
            os.fsync(handle.fileno())

        os.replace(
            temporary_path,
            path,
        )

    except Exception:
        temporary_path.unlink(
            missing_ok=True,
        )
        raise


def unwrap_numpy_object(value: Any) -> Any:
    if (
        isinstance(value, np.ndarray)
        and value.shape == ()
    ):
        return value.item()

    return value


def validate_mask(
    mask: Any,
    mask_index: int,
    expected_shape: tuple[int, int] | None,
) -> None:
    if not isinstance(mask, dict):
        raise TypeError(
            f"Mask {mask_index} is not a dictionary"
        )

    if "segmentation" not in mask:
        raise KeyError(
            f"Mask {mask_index} has no segmentation"
        )

    segmentation = np.asarray(
        mask["segmentation"]
    )

    if segmentation.ndim != 2:
        raise ValueError(
            f"Mask {mask_index} segmentation must be 2-D; "
            f"got shape {segmentation.shape}"
        )

    if expected_shape is not None:
        if tuple(segmentation.shape) != expected_shape:
            raise ValueError(
                f"Mask {mask_index} shape "
                f"{tuple(segmentation.shape)} does not match "
                f"image shape {expected_shape}"
            )

    if "area" not in mask:
        raise KeyError(
            f"Mask {mask_index} has no area"
        )

    area = mask["area"]

    if not isinstance(
        area,
        (
            int,
            float,
            np.integer,
            np.floating,
        ),
    ):
        raise TypeError(
            f"Mask {mask_index} area is not numeric"
        )

    if float(area) < 0:
        raise ValueError(
            f"Mask {mask_index} area is negative"
        )


def validate_sam_artifact(
    path: Path,
    image_name: str,
    expected_shape: tuple[int, int] | None = None,
) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(
            f"SAM artifact does not exist: {path}"
        )

    try:
        raw = np.load(
            path,
            allow_pickle=True,
        )
    except Exception as exc:
        raise RuntimeError(
            f"Could not load SAM artifact: {path}: {exc}"
        ) from exc

    value = unwrap_numpy_object(raw)

    if not isinstance(value, dict):
        raise TypeError(
            "SAM artifact root must be a dictionary"
        )

    if image_name not in value:
        raise KeyError(
            f"SAM artifact has no key {image_name!r}"
        )

    masks = value[image_name]

    if not isinstance(masks, list):
        raise TypeError(
            "SAM artifact image value must be a list"
        )

    for mask_index, mask in enumerate(masks):
        validate_mask(
            mask,
            mask_index,
            expected_shape,
        )

    return {
        "num_masks": len(masks),
        "image_key": image_name,
    }


def collect_images(
    image_dir: Path,
) -> list[Path]:
    if not image_dir.is_dir():
        raise FileNotFoundError(
            f"Images directory not found: {image_dir}"
        )

    image_paths = sorted(
        path
        for path in image_dir.iterdir()
        if (
            path.is_file()
            and path.suffix.lower() in IMAGE_EXTENSIONS
        )
    )

    if ONLY_IMAGE:
        only_name = Path(ONLY_IMAGE).name

        image_paths = [
            path
            for path in image_paths
            if path.name == only_name
        ]

        if not image_paths:
            raise ValueError(
                f"ONLY_IMAGE={ONLY_IMAGE!r} was not found "
                f"in {image_dir}"
            )

    if LIMIT_IMAGES > 0:
        image_paths = image_paths[:LIMIT_IMAGES]

    if not image_paths:
        raise RuntimeError(
            f"No supported images found in {image_dir}"
        )

    return image_paths


def read_image(
    image_path: Path,
) -> tuple[Any, tuple[int, int]]:
    import cv2

    image_bgr = cv2.imread(
        str(image_path)
    )

    if image_bgr is None:
        raise FileNotFoundError(
            f"Could not read image: {image_path}"
        )

    image_rgb = cv2.cvtColor(
        image_bgr,
        cv2.COLOR_BGR2RGB,
    )

    image_shape = (
        int(image_rgb.shape[0]),
        int(image_rgb.shape[1]),
    )

    return image_rgb, image_shape


def build_model() -> tuple[Any, str]:
    import torch
    from segment_anything import (
        SamAutomaticMaskGenerator,
        sam_model_registry,
    )

    if SAM_MODEL_TYPE not in sam_model_registry:
        raise KeyError(
            f"Unknown SAM model type: {SAM_MODEL_TYPE}"
        )

    if not SAM_CHECKPOINT.is_file():
        raise FileNotFoundError(
            f"SAM checkpoint not found: {SAM_CHECKPOINT}"
        )

    device = (
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    model = sam_model_registry[
        SAM_MODEL_TYPE
    ](
        checkpoint=str(SAM_CHECKPOINT)
    )

    model.to(
        device=device
    )

    generator = SamAutomaticMaskGenerator(
        model=model,
    )

    return generator, device


def summarize_mask(
    mask: dict[str, Any],
) -> dict[str, Any]:
    result: dict[str, Any] = {}

    for key, value in mask.items():
        if isinstance(value, np.ndarray):
            result[key] = {
                "type": "ndarray",
                "shape": list(value.shape),
                "dtype": str(value.dtype),
                "sum": (
                    int(value.sum())
                    if (
                        value.dtype == bool
                        or np.issubdtype(
                            value.dtype,
                            np.integer,
                        )
                    )
                    else None
                ),
            }

        elif isinstance(
            value,
            (
                np.integer,
                np.floating,
            ),
        ):
            result[key] = value.item()

        else:
            result[key] = value

    return result


def generator_summary_path() -> Path:
    explicit = os.environ.get(
        "SAM_GENERATOR_SUMMARY_JSON",
        os.environ.get(
            "GENERATOR_SUMMARY_JSON",
            "",
        ),
    ).strip()

    if explicit:
        return Path(
            explicit
        ).expanduser()

    safe_run_id = sanitize_component(
        RUN_ID
    )

    filename = (
        f"sam_{safe_run_id}_"
        f"part{SHARD_INDEX:04d}_of_"
        f"{SHARD_COUNT:04d}.json"
    )

    log_dir = os.environ.get(
        "LOG_DIR",
        "",
    ).strip()

    if log_dir:
        return (
            Path(log_dir).expanduser()
            / "generator_summaries"
            / filename
        )

    return (
        OUT_DIR
        / "_generator_summaries"
        / filename
    )


def main() -> None:
    started_at = utc_now()
    start_clock = time.perf_counter()

    OUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary_path = generator_summary_path()

    summary: dict[str, Any] = {
        "schema_version": 1,
        "status": "running",
        "stage": "sam",
        "dataset": DATASET,
        "run_id": RUN_ID,
        "shard_index": SHARD_INDEX,
        "shard_count": SHARD_COUNT,
        "dry_run": DRY_RUN,
        "fail_fast": FAIL_FAST,
        "model_type": SAM_MODEL_TYPE,
        "checkpoint": str(
            SAM_CHECKPOINT.resolve(
                strict=False
            )
        ),
        "images_dir": str(
            IMAGES_DIR.resolve(
                strict=False
            )
        ),
        "output_dir": str(
            OUT_DIR.resolve(
                strict=False
            )
        ),
        "summary_path": str(
            summary_path.resolve(
                strict=False
            )
        ),
        "started_at_utc": started_at,
        "selected_images": 0,
        "generated_outputs": 0,
        "valid_existing_outputs": 0,
        "invalid_existing_outputs": 0,
        "missing_outputs": 0,
        "would_generate_outputs": 0,
        "failed_images": 0,
        "images": [],
    }

    failures: list[dict[str, Any]] = []
    mask_generator = None
    device = "not_initialized"

    try:
        image_paths = collect_images(
            IMAGES_DIR
        )

        summary["selected_images"] = len(
            image_paths
        )

        print(
            f"Images to process: {len(image_paths)}"
        )
        print(
            f"Images dir       : {IMAGES_DIR}"
        )
        print(
            f"Output dir       : {OUT_DIR}"
        )
        print(
            f"Checkpoint       : {SAM_CHECKPOINT}"
        )
        print(
            f"Model type       : {SAM_MODEL_TYPE}"
        )
        print(
            f"Dry run          : {DRY_RUN}"
        )

        rtpt = RTPT(
            name_initials=RTPT_INITIALS,
            experiment_name=(
                f"SAM_{sanitize_component(DATASET)}"
            ),
            max_iterations=max(
                1,
                len(image_paths),
            ),
        )

        rtpt.start()

        for image_index, image_path in enumerate(
            image_paths,
            start=1,
        ):
            item_start = time.perf_counter()
            image_name = image_path.name
            image_prefix = image_path.stem

            output_path = (
                OUT_DIR
                / f"{image_name}_sam_result.npy"
            )

            image_summary_path = (
                OUT_DIR
                / f"{image_prefix}_sam_summary.json"
            )

            item: dict[str, Any] = {
                "index": image_index,
                "image_path": str(
                    image_path.resolve()
                ),
                "image_name": image_name,
                "output_path": str(
                    output_path.resolve(
                        strict=False
                    )
                ),
                "status": "running",
            }

            try:
                existing_valid = False
                existing_validation = None

                if output_path.exists():
                    try:
                        existing_validation = (
                            validate_sam_artifact(
                                output_path,
                                image_name,
                            )
                        )
                        existing_valid = True

                    except Exception as exc:
                        summary[
                            "invalid_existing_outputs"
                        ] += 1

                        item[
                            "existing_validation_error"
                        ] = (
                            f"{type(exc).__name__}: "
                            f"{exc}"
                        )

                else:
                    summary[
                        "missing_outputs"
                    ] += 1

                if existing_valid:
                    summary[
                        "valid_existing_outputs"
                    ] += 1

                    item["status"] = (
                        "skipped_valid_existing"
                    )
                    item["artifact"] = (
                        existing_validation
                    )

                    print(
                        f"[{image_index}/"
                        f"{len(image_paths)}] "
                        f"SKIP valid existing "
                        f"{image_name}",
                        flush=True,
                    )

                elif DRY_RUN:
                    summary[
                        "would_generate_outputs"
                    ] += 1

                    item["status"] = (
                        "dry_run_would_generate"
                    )

                    print(
                        f"[{image_index}/"
                        f"{len(image_paths)}] "
                        f"DRY RUN would generate "
                        f"{image_name}",
                        flush=True,
                    )

                else:
                    image_rgb, image_shape = (
                        read_image(image_path)
                    )

                    if mask_generator is None:
                        (
                            mask_generator,
                            device,
                        ) = build_model()

                        summary["device"] = device

                        print(
                            f"Device           : {device}",
                            flush=True,
                        )

                    print(
                        f"[{image_index}/"
                        f"{len(image_paths)}] "
                        f"Processing {image_name}",
                        flush=True,
                    )

                    masks = mask_generator.generate(
                        image_rgb
                    )

                    save_object = {
                        image_name: masks
                    }

                    atomic_save_numpy(
                        output_path,
                        save_object,
                    )

                    artifact_validation = (
                        validate_sam_artifact(
                            output_path,
                            image_name,
                            expected_shape=image_shape,
                        )
                    )

                    per_image_summary = {
                        "schema_version": 1,
                        "stage": "sam",
                        "dataset": DATASET,
                        "run_id": RUN_ID,
                        "shard_index": SHARD_INDEX,
                        "shard_count": SHARD_COUNT,
                        "image_path": str(
                            image_path.resolve()
                        ),
                        "image_name": image_name,
                        "image_prefix": image_prefix,
                        "checkpoint": str(
                            SAM_CHECKPOINT.resolve()
                        ),
                        "model_type": SAM_MODEL_TYPE,
                        "device": device,
                        "num_masks": len(masks),
                        "first_mask_keys": (
                            list(masks[0].keys())
                            if masks
                            else []
                        ),
                        "first_mask_summary": (
                            summarize_mask(masks[0])
                            if masks
                            else None
                        ),
                        "artifact_validation": (
                            artifact_validation
                        ),
                        "generated_at_utc": utc_now(),
                    }

                    atomic_write_json(
                        image_summary_path,
                        per_image_summary,
                    )

                    summary[
                        "generated_outputs"
                    ] += 1

                    item["status"] = "generated"
                    item["artifact"] = (
                        artifact_validation
                    )
                    item["image_shape"] = list(
                        image_shape
                    )

                    print(
                        f"Saved: {output_path}",
                        flush=True,
                    )
                    print(
                        f"Saved: {image_summary_path}",
                        flush=True,
                    )

            except Exception as exc:
                summary["failed_images"] += 1

                item["status"] = "failed"
                item["error_type"] = (
                    type(exc).__name__
                )
                item["error"] = str(exc)

                failures.append(
                    {
                        "image_name": image_name,
                        "error_type": (
                            type(exc).__name__
                        ),
                        "error": str(exc),
                    }
                )

                print(
                    f"[ERROR] {image_name}: "
                    f"{type(exc).__name__}: {exc}",
                    flush=True,
                )

                if FAIL_FAST:
                    raise

            finally:
                item["wall_clock_seconds"] = round(
                    time.perf_counter()
                    - item_start,
                    6,
                )

                summary["images"].append(item)

                rtpt.step(
                    subtitle=(
                        f"{image_index}/"
                        f"{len(image_paths)} "
                        f"{image_name}"
                    )
                )

        if failures:
            raise RuntimeError(
                f"SAM generation failed for "
                f"{len(failures)} image(s)"
            )

        summary["status"] = (
            "dry_run_passed"
            if DRY_RUN
            else "passed"
        )

    except Exception as exc:
        summary["status"] = "failed"
        summary["error_type"] = (
            type(exc).__name__
        )
        summary["error"] = str(exc)
        raise

    finally:
        summary.setdefault(
            "device",
            device,
        )

        summary["finished_at_utc"] = utc_now()
        summary["wall_clock_seconds"] = round(
            time.perf_counter()
            - start_clock,
            6,
        )

        atomic_write_json(
            summary_path,
            summary,
        )

        print()
        print(
            f"SAM generator status: "
            f"{summary['status']}",
            flush=True,
        )
        print(
            f"Generator summary: {summary_path}",
            flush=True,
        )


if __name__ == "__main__":
    main()
