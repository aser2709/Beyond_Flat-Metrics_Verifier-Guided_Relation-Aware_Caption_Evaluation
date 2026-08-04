#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import re
import sys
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

CONFIG_PATH = Path(
    os.environ.get(
        "ONEFORMER_CONFIG",
        (
            "/workspace/OneFormer/configs/coco/dinat/"
            "oneformer_dinat_large_bs16_100ep.yaml"
        ),
    )
).expanduser()

WEIGHTS_PATH = Path(
    os.environ.get(
        "ONEFORMER_WEIGHTS",
        (
            "/workspace/OneFormer/weights/"
            "150_16_dinat_l_oneformer_coco_100ep.pth"
        ),
    )
).expanduser()

ONEFORMER_REPO = Path(
    os.environ.get(
        "ONEFORMER_REPO",
        "/workspace/OneFormer",
    )
).expanduser()

OUT_DIR = Path(
    os.environ.get(
        "ONEFORMER_OUT_DIR",
        str(Path(os.environ.get("HIFI_OUTPUT_ROOT", "outputs")) / "pascal50s" / "OneFormer"),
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

USE_INTERNAL_SHARDING = os.environ.get(
    "PREPROCESS_USE_INTERNAL_SHARDING",
    "0",
).strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}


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


def tensor_to_numpy(value: Any) -> np.ndarray:
    if (
        hasattr(value, "detach")
        and hasattr(value, "cpu")
    ):
        value = value.detach().cpu()

    if hasattr(value, "numpy"):
        try:
            return np.asarray(value.numpy())
        except Exception:
            pass

    return np.asarray(value)


def to_jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            str(key): to_jsonable(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [
            to_jsonable(item)
            for item in value
        ]

    if isinstance(value, np.ndarray):
        return value.tolist()

    if (
        hasattr(value, "detach")
        and hasattr(value, "cpu")
    ):
        return tensor_to_numpy(value).tolist()

    if isinstance(
        value,
        (
            np.integer,
            np.floating,
            np.bool_,
        ),
    ):
        return value.item()

    return value


def validate_oneformer_artifact(
    path: Path,
    image_prefix: str,
    expected_shape: tuple[int, int] | None = None,
) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(
            f"OneFormer artifact does not exist: {path}"
        )

    try:
        raw = np.load(
            path,
            allow_pickle=True,
        )
    except Exception as exc:
        raise RuntimeError(
            "Could not load OneFormer artifact "
            f"{path}: {exc}"
        ) from exc

    value = unwrap_numpy_object(raw)

    if not isinstance(value, dict):
        raise TypeError(
            "OneFormer artifact root must be a dictionary"
        )

    if image_prefix not in value:
        raise KeyError(
            "OneFormer artifact has no key "
            f"{image_prefix!r}"
        )

    prediction = value[image_prefix]

    if not isinstance(
        prediction,
        (
            tuple,
            list,
        ),
    ):
        raise TypeError(
            "OneFormer prediction must be a tuple or list"
        )

    if len(prediction) != 2:
        raise ValueError(
            "OneFormer prediction must contain "
            "(panoptic_seg, segments_info)"
        )

    panoptic_seg, segments_info = prediction

    panoptic_array = tensor_to_numpy(
        panoptic_seg
    )

    if panoptic_array.ndim != 2:
        raise ValueError(
            "OneFormer panoptic segmentation must be 2-D; "
            f"got {panoptic_array.shape}"
        )

    if (
        panoptic_array.shape[0] <= 0
        or panoptic_array.shape[1] <= 0
    ):
        raise ValueError(
            "OneFormer panoptic segmentation is empty"
        )

    if not np.issubdtype(
        panoptic_array.dtype,
        np.integer,
    ):
        raise TypeError(
            "OneFormer panoptic segmentation must use "
            f"an integer dtype; got {panoptic_array.dtype}"
        )

    if expected_shape is not None:
        if tuple(panoptic_array.shape) != expected_shape:
            raise ValueError(
                "OneFormer panoptic shape "
                f"{tuple(panoptic_array.shape)} does not "
                f"match image shape {expected_shape}"
            )

    if not isinstance(segments_info, list):
        raise TypeError(
            "OneFormer segments_info must be a list"
        )

    for index, segment in enumerate(
        segments_info
    ):
        if not isinstance(segment, dict):
            raise TypeError(
                f"segments_info[{index}] is not a dictionary"
            )

        if "id" in segment:
            segment_id = segment["id"]

            if not isinstance(
                segment_id,
                (
                    int,
                    np.integer,
                ),
            ):
                raise TypeError(
                    f"segments_info[{index}].id "
                    "must be an integer"
                )

    return {
        "image_key": image_prefix,
        "shape": list(
            panoptic_array.shape
        ),
        "dtype": str(
            panoptic_array.dtype
        ),
        "num_segments_info": len(
            segments_info
        ),
        "unique_panoptic_ids": int(
            np.unique(
                panoptic_array
            ).size
        ),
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
        only_name = Path(
            ONLY_IMAGE
        ).name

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
        image_paths = image_paths[
            :LIMIT_IMAGES
        ]

    if USE_INTERNAL_SHARDING:
        if SHARD_COUNT < 1:
            raise ValueError(
                "SHARD_COUNT must be at least 1"
            )

        if (
            SHARD_INDEX < 0
            or SHARD_INDEX >= SHARD_COUNT
        ):
            raise ValueError(
                "SHARD_INDEX must be in "
                "[0, SHARD_COUNT)"
            )

        image_paths = image_paths[
            SHARD_INDEX::SHARD_COUNT
        ]

    if not image_paths:
        raise RuntimeError(
            f"No supported images found in {image_dir}"
        )

    return image_paths


def build_model() -> tuple[Any, Any, str]:
    import torch
    from detectron2.config import get_cfg
    from detectron2.projects.deeplab import (
        add_deeplab_config,
    )

    repo = ONEFORMER_REPO.resolve(
        strict=False
    )
    demo_dir = repo / "demo"

    for candidate in (
        str(repo),
        str(demo_dir),
    ):
        if candidate not in sys.path:
            sys.path.insert(
                0,
                candidate,
            )

    from oneformer import (
        add_common_config,
        add_convnext_config,
        add_dinat_config,
        add_oneformer_config,
        add_swin_config,
    )
    from predictor import VisualizationDemo

    if not CONFIG_PATH.is_file():
        raise FileNotFoundError(
            f"OneFormer config not found: {CONFIG_PATH}"
        )

    if not WEIGHTS_PATH.is_file():
        raise FileNotFoundError(
            f"OneFormer weights not found: {WEIGHTS_PATH}"
        )

    cfg = get_cfg()

    add_deeplab_config(cfg)
    add_common_config(cfg)
    add_swin_config(cfg)
    add_dinat_config(cfg)
    add_convnext_config(cfg)
    add_oneformer_config(cfg)

    cfg.merge_from_file(
        str(CONFIG_PATH)
    )

    cfg.MODEL.WEIGHTS = str(
        WEIGHTS_PATH
    )

    device = (
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    cfg.MODEL.DEVICE = device
    cfg.freeze()

    demo = VisualizationDemo(
        cfg
    )

    return demo, torch, device


def read_oneformer_image(
    image_path: Path,
) -> tuple[Any, tuple[int, int]]:
    from detectron2.data.detection_utils import (
        read_image,
    )

    image = read_image(
        str(image_path),
        format="BGR",
    )

    if image is None:
        raise FileNotFoundError(
            f"Could not read image: {image_path}"
        )

    expected_shape = (
        int(image.shape[0]),
        int(image.shape[1]),
    )

    return image, expected_shape


def generator_summary_path() -> Path:
    explicit = os.environ.get(
        "ONEFORMER_GENERATOR_SUMMARY_JSON",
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
        f"oneformer_{safe_run_id}_"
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
        "stage": "oneformer",
        "dataset": DATASET,
        "run_id": RUN_ID,
        "shard_index": SHARD_INDEX,
        "shard_count": SHARD_COUNT,
        "internal_sharding": USE_INTERNAL_SHARDING,
        "dry_run": DRY_RUN,
        "fail_fast": FAIL_FAST,
        "config_path": str(
            CONFIG_PATH.resolve(
                strict=False
            )
        ),
        "weights_path": str(
            WEIGHTS_PATH.resolve(
                strict=False
            )
        ),
        "oneformer_repo": str(
            ONEFORMER_REPO.resolve(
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
    demo = None
    torch_module = None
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
            f"Config           : {CONFIG_PATH}"
        )
        print(
            f"Weights          : {WEIGHTS_PATH}"
        )
        print(
            f"Dry run          : {DRY_RUN}"
        )
        print(
            "Internal sharding: "
            f"{USE_INTERNAL_SHARDING}"
        )

        rtpt = RTPT(
            name_initials=RTPT_INITIALS,
            experiment_name=(
                "ONEFORMER_"
                f"{sanitize_component(DATASET)}"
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
            image_prefix = image_path.stem

            output_path = (
                OUT_DIR
                / f"{image_prefix}.npy"
            )

            image_summary_path = (
                OUT_DIR
                / f"{image_prefix}_summary.json"
            )

            item: dict[str, Any] = {
                "index": image_index,
                "image_path": str(
                    image_path.resolve()
                ),
                "image_name": image_path.name,
                "image_prefix": image_prefix,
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
                            validate_oneformer_artifact(
                                output_path,
                                image_prefix,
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
                        "SKIP valid existing "
                        f"{image_path.name}",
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
                        "DRY RUN would generate "
                        f"{image_path.name}",
                        flush=True,
                    )

                else:
                    image, expected_shape = (
                        read_oneformer_image(
                            image_path
                        )
                    )

                    if demo is None:
                        (
                            demo,
                            torch_module,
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
                        f"Processing {image_path.name}",
                        flush=True,
                    )

                    predictions, _ = (
                        demo.run_on_image(
                            image,
                            "panoptic",
                        )
                    )

                    if "panoptic_seg" not in predictions:
                        raise RuntimeError(
                            "panoptic_seg not found for "
                            f"{image_path.name}; keys="
                            f"{list(predictions.keys())}"
                        )

                    (
                        panoptic_seg,
                        segments_info,
                    ) = predictions[
                        "panoptic_seg"
                    ]

                    if torch_module.is_tensor(
                        panoptic_seg
                    ):
                        panoptic_seg_cpu = (
                            panoptic_seg.detach().cpu()
                        )
                    else:
                        panoptic_seg_cpu = (
                            panoptic_seg
                        )

                    raw_save = {
                        image_prefix: (
                            panoptic_seg_cpu,
                            segments_info,
                        )
                    }

                    atomic_save_numpy(
                        output_path,
                        raw_save,
                    )

                    artifact_validation = (
                        validate_oneformer_artifact(
                            output_path,
                            image_prefix,
                            expected_shape=expected_shape,
                        )
                    )

                    image_summary = {
                        "schema_version": 1,
                        "stage": "oneformer",
                        "dataset": DATASET,
                        "run_id": RUN_ID,
                        "shard_index": SHARD_INDEX,
                        "shard_count": SHARD_COUNT,
                        "image": str(
                            image_path.resolve()
                        ),
                        "image_prefix": image_prefix,
                        "shape": list(
                            tensor_to_numpy(
                                panoptic_seg_cpu
                            ).shape
                        ),
                        "num_segments_info": len(
                            segments_info
                        ),
                        "segments_info": to_jsonable(
                            segments_info
                        ),
                        "prediction_keys": list(
                            predictions.keys()
                        ),
                        "config_path": str(
                            CONFIG_PATH.resolve()
                        ),
                        "weights_path": str(
                            WEIGHTS_PATH.resolve()
                        ),
                        "device": device,
                        "artifact_validation": (
                            artifact_validation
                        ),
                        "generated_at_utc": utc_now(),
                    }

                    atomic_write_json(
                        image_summary_path,
                        image_summary,
                    )

                    summary[
                        "generated_outputs"
                    ] += 1

                    item["status"] = "generated"
                    item["artifact"] = (
                        artifact_validation
                    )
                    item["image_shape"] = list(
                        expected_shape
                    )

                    print(
                        f"Saved raw file: {output_path}",
                        flush=True,
                    )
                    print(
                        f"Saved summary : "
                        f"{image_summary_path}",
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
                        "image_name": image_path.name,
                        "error_type": (
                            type(exc).__name__
                        ),
                        "error": str(exc),
                    }
                )

                print(
                    f"[ERROR] {image_path.name}: "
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

                summary["images"].append(
                    item
                )

                rtpt.step(
                    subtitle=(
                        f"{image_index}/"
                        f"{len(image_paths)} "
                        f"{image_path.name}"
                    )
                )

        if failures:
            raise RuntimeError(
                "OneFormer generation failed for "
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
            "OneFormer generator status: "
            f"{summary['status']}",
            flush=True,
        )
        print(
            f"Generator summary: {summary_path}",
            flush=True,
        )


if __name__ == "__main__":
    main()
