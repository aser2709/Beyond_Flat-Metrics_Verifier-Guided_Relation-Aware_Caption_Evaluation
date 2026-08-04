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
    ".bmp",
    ".webp",
}

HIFI_LAVIS_PARENT = Path(
    os.environ.get(
        "HIFI_LAVIS_PARENT",
        os.environ.get("MODIFIED_LAVIS_ROOT", str(Path(__file__).resolve().parents[4] / "third_party" / "lavis_patch")),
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
        "GLOB_IMG_FEAT_DIR",
        os.environ.get(
            "GLOBAL_IMG_FEAT_OUT_DIR",
            str(Path(os.environ.get("HIFI_OUTPUT_ROOT", "outputs")) / "pascal50s" / "img_feats"),
        ),
    )
).expanduser()

MODEL_TYPE = os.environ.get(
    "BLIP2_GLOBAL_MODEL_TYPE",
    "pretrain",
).strip()

COMPAT_CHECKPOINT = Path(
    os.environ.get(
        "BLIP2_COMPAT_CHECKPOINT",
        (
            str(
                Path(os.environ.get("LAVIS_OUTPUT_ROOT", str(Path(os.environ.get("HIFI_OUTPUT_ROOT", "outputs")) / "lavis_output")))
                / "BLIP2"
                / "Pretrain_vgdense"
                / "20240211005"
                / "checkpoint_2.pth"
            )
        ),
    )
).expanduser()

REQUIRE_COMPAT_CHECKPOINT = os.environ.get(
    "BLIP2_REQUIRE_COMPAT_CHECKPOINT",
    "1",
).strip().lower() not in {
    "0",
    "false",
    "no",
    "off",
}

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

TOTAL_PARTS = int(
    os.environ.get(
        "PREPROCESS_SHARD_COUNT",
        os.environ.get(
            "TOTAL_PARTS",
            "1",
        ),
    )
)

CUR_PART = int(
    os.environ.get(
        "PREPROCESS_SHARD_INDEX",
        os.environ.get(
            "CUR_PART",
            "0",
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

DATASET = os.environ.get(
    "DATASET",
    "unknown_dataset",
).strip()

RUN_ID = os.environ.get(
    "PREPROCESS_RUN_ID",
    os.environ.get(
        "RUN_ID",
        "manual",
    ),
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
        with os.fdopen(fd, "wb") as handle:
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


def value_to_array(value: Any) -> np.ndarray | None:
    if isinstance(value, np.ndarray):
        return value

    if (
        hasattr(value, "detach")
        and hasattr(value, "cpu")
    ):
        detached = value.detach().cpu()

        if hasattr(detached, "numpy"):
            return np.asarray(
                detached.numpy()
            )

    return None


def inspect_feature_value(
    value: Any,
    name: str,
    arrays: list[dict[str, Any]],
) -> Any:
    array = value_to_array(value)

    if array is not None:
        if array.size == 0:
            raise ValueError(
                f"Feature {name!r} is empty"
            )

        if np.issubdtype(
            array.dtype,
            np.number,
        ):
            if not np.all(
                np.isfinite(array)
            ):
                raise ValueError(
                    f"Feature {name!r} contains "
                    "non-finite values"
                )

        record = {
            "name": name,
            "shape": list(array.shape),
            "dtype": str(array.dtype),
            "size": int(array.size),
        }

        arrays.append(record)
        return record

    if isinstance(value, dict):
        return {
            str(key): inspect_feature_value(
                nested,
                f"{name}.{key}",
                arrays,
            )
            for key, nested in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [
            inspect_feature_value(
                nested,
                f"{name}[{index}]",
                arrays,
            )
            for index, nested in enumerate(value)
        ]

    if isinstance(
        value,
        (
            str,
            int,
            float,
            bool,
            type(None),
            np.integer,
            np.floating,
            np.bool_,
        ),
    ):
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

    return {
        "type": type(value).__name__,
    }


def validate_feature_artifact(
    path: Path,
) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(
            f"Feature artifact missing: {path}"
        )

    try:
        raw = np.load(
            path,
            allow_pickle=True,
        )
    except Exception as exc:
        raise RuntimeError(
            f"Could not load feature artifact "
            f"{path}: {exc}"
        ) from exc

    value = unwrap_numpy_object(raw)

    if not isinstance(value, dict):
        raise TypeError(
            "Global image-feature artifact root "
            "must be a dictionary"
        )

    if not value:
        raise ValueError(
            "Global image-feature dictionary is empty"
        )

    arrays: list[dict[str, Any]] = []
    structure: dict[str, Any] = {}

    for key, feature_value in value.items():
        structure[str(key)] = inspect_feature_value(
            feature_value,
            str(key),
            arrays,
        )

    if not arrays:
        raise ValueError(
            "Feature dictionary contains no "
            "tensor or NumPy-array values"
        )

    return {
        "keys": [
            str(key)
            for key in value.keys()
        ],
        "num_keys": len(value),
        "num_array_values": len(arrays),
        "arrays": arrays,
        "structure": structure,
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
            and path.suffix.lower()
            in IMAGE_EXTENSIONS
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
                f"ONLY_IMAGE={ONLY_IMAGE!r} "
                f"not found in {image_dir}"
            )

    if LIMIT_IMAGES > 0:
        image_paths = image_paths[
            :LIMIT_IMAGES
        ]

    if not image_paths:
        raise RuntimeError(
            f"No supported images found in {image_dir}"
        )

    if USE_INTERNAL_SHARDING:
        if TOTAL_PARTS < 1:
            raise ValueError(
                "TOTAL_PARTS must be at least 1"
            )

        if (
            CUR_PART < 0
            or CUR_PART >= TOTAL_PARTS
        ):
            raise ValueError(
                "CUR_PART must be in "
                "[0, TOTAL_PARTS)"
            )

        number_of_images = len(
            image_paths
        )

        part_size = (
            number_of_images
            // TOTAL_PARTS
        )

        begin = (
            part_size
            * CUR_PART
        )

        end = (
            number_of_images
            if CUR_PART == TOTAL_PARTS - 1
            else part_size * (CUR_PART + 1)
        )

        print(
            "Applying internal part split: "
            f"CUR_PART={CUR_PART}, "
            f"TOTAL_PARTS={TOTAL_PARTS}, "
            f"begin={begin}, end={end}",
            flush=True,
        )

        image_paths = image_paths[
            begin:end
        ]

    return image_paths


def build_model() -> tuple[Any, Any, Any, str]:
    lavis_parent = HIFI_LAVIS_PARENT.resolve(
        strict=False
    )

    if not lavis_parent.is_dir():
        raise FileNotFoundError(
            "Modified HiFi LAVIS parent not found: "
            f"{lavis_parent}"
        )

    if str(lavis_parent) not in sys.path:
        sys.path.insert(
            0,
            str(lavis_parent),
        )

    if (
        REQUIRE_COMPAT_CHECKPOINT
        and not COMPAT_CHECKPOINT.is_file()
    ):
        raise FileNotFoundError(
            "BLIP-2 compatibility checkpoint link "
            f"is missing: {COMPAT_CHECKPOINT}. "
            "The scheduler must create the historical "
            "LAVIS checkpoint compatibility link first."
        )

    import torch
    from lavis.models import (
        load_model_and_preprocess,
    )

    device = (
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    model, visual_processors, _ = (
        load_model_and_preprocess(
            name="blip2",
            model_type=MODEL_TYPE,
            is_eval=True,
            device=device,
        )
    )

    if not hasattr(
        model,
        "extract_image_features_yzw",
    ):
        raise AttributeError(
            "Loaded BLIP-2 model does not provide "
            "extract_image_features_yzw"
        )

    if (
        not isinstance(
            visual_processors,
            dict,
        )
        or "eval" not in visual_processors
    ):
        raise RuntimeError(
            "BLIP-2 visual processor dictionary "
            "has no 'eval' processor"
        )

    return (
        model,
        visual_processors,
        torch,
        device,
    )


def to_cpu_feature_dict(
    features: Any,
    torch_module: Any,
) -> dict[str, Any]:
    if not isinstance(features, dict):
        raise TypeError(
            "extract_image_features_yzw must "
            "return a dictionary"
        )

    result: dict[str, Any] = {}

    for key, value in features.items():
        if torch_module.is_tensor(value):
            result[key] = (
                value.detach().cpu()
            )

        else:
            result[key] = value

    if not result:
        raise ValueError(
            "BLIP-2 returned an empty feature dictionary"
        )

    return result


def generator_summary_path() -> Path:
    explicit = os.environ.get(
        "GLOBAL_IMG_FEAT_GENERATOR_SUMMARY_JSON",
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
        f"img_feats_{safe_run_id}_"
        f"part{CUR_PART:04d}_of_"
        f"{TOTAL_PARTS:04d}.json"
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
        "stage": "img_feats",
        "dataset": DATASET,
        "run_id": RUN_ID,
        "shard_index": CUR_PART,
        "shard_count": TOTAL_PARTS,
        "internal_sharding": USE_INTERNAL_SHARDING,
        "dry_run": DRY_RUN,
        "fail_fast": FAIL_FAST,
        "model_name": "blip2",
        "model_type": MODEL_TYPE,
        "hifi_lavis_parent": str(
            HIFI_LAVIS_PARENT.resolve(
                strict=False
            )
        ),
        "compat_checkpoint": str(
            COMPAT_CHECKPOINT.resolve(
                strict=False
            )
        ),
        "compat_checkpoint_required": (
            REQUIRE_COMPAT_CHECKPOINT
        ),
        "compat_checkpoint_exists": (
            COMPAT_CHECKPOINT.is_file()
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

    model = None
    visual_processors = None
    torch_module = None
    device = "not_initialized"
    failures: list[dict[str, Any]] = []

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
            f"BLIP2 model_type : {MODEL_TYPE}"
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
                "IMGFEAT_"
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
            image_name = image_path.name

            output_path = (
                OUT_DIR
                / f"{image_name}.npy"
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
                            validate_feature_artifact(
                                output_path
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
                        f"{output_path.name}",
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
                        f"{image_name}",
                        flush=True,
                    )

                else:
                    if model is None:
                        (
                            model,
                            visual_processors,
                            torch_module,
                            device,
                        ) = build_model()

                        summary["device"] = device

                        print(
                            f"Device           : {device}",
                            flush=True,
                        )

                    from PIL import Image

                    with Image.open(
                        image_path
                    ) as opened_image:
                        raw_image = (
                            opened_image
                            .convert("RGB")
                        )

                        original_size = list(
                            raw_image.size
                        )

                        image_tensor = (
                            visual_processors[
                                "eval"
                            ](
                                raw_image
                            )
                            .unsqueeze(0)
                            .to(device)
                        )

                    sample = {
                        "image": image_tensor,
                        "text_input": [],
                    }

                    with torch_module.no_grad():
                        features = (
                            model
                            .extract_image_features_yzw(
                                sample
                            )
                        )

                    save_object = (
                        to_cpu_feature_dict(
                            features,
                            torch_module,
                        )
                    )

                    atomic_save_numpy(
                        output_path,
                        save_object,
                    )

                    artifact_validation = (
                        validate_feature_artifact(
                            output_path
                        )
                    )

                    summary[
                        "generated_outputs"
                    ] += 1

                    item["status"] = "generated"
                    item["original_image_size"] = (
                        original_size
                    )
                    item["artifact"] = (
                        artifact_validation
                    )

                    print(
                        f"[{image_index}/"
                        f"{len(image_paths)}] "
                        f"saved {output_path} "
                        f"keys="
                        f"{artifact_validation['keys']}",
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

                summary["images"].append(
                    item
                )

                rtpt.step(
                    subtitle=(
                        f"{image_index}/"
                        f"{len(image_paths)} "
                        f"{image_name}"
                    )
                )

        if failures:
            raise RuntimeError(
                "Global image-feature generation "
                f"failed for {len(failures)} image(s)"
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
            "Global image-feature generator status: "
            f"{summary['status']}",
            flush=True,
        )
        print(
            f"Generator summary: {summary_path}",
            flush=True,
        )


if __name__ == "__main__":
    main()
