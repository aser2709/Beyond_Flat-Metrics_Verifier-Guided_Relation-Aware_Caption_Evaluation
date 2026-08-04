#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
import time
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from rtpt.rtpt import RTPT

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="pascal50s")
    parser.add_argument(
        "--image_dir",
        default=None,
        help="Optional image folder override. When supplied, dataset.py is not imported.",
    )
    parser.add_argument(
        "--out_dir",
        default=str(Path(os.environ.get("HIFI_OUTPUT_ROOT", "outputs")) / "pascal50s" / "depth_maps"),
    )
    parser.add_argument("--model", default="Intel/dpt-large")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--total_parts", type=int, default=1)
    parser.add_argument("--cur_part", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0)
    return parser.parse_args()


def env_flag(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def sanitize_component(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip()).strip("._")
    return cleaned or "manual"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise


def atomic_save_numpy(path: Path, value: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            np.save(handle, value, allow_pickle=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise


def validate_depth_artifact(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Depth artifact missing: {path}")
    try:
        depth = np.load(path, allow_pickle=False)
    except Exception as exc:
        raise RuntimeError(f"Could not load depth artifact {path}: {exc}") from exc
    if not isinstance(depth, np.ndarray):
        raise TypeError("Depth artifact must be a NumPy array")
    if depth.ndim != 2:
        raise ValueError(f"Depth artifact must be 2-D; got shape {depth.shape}")
    if depth.size == 0 or depth.shape[0] <= 0 or depth.shape[1] <= 0:
        raise ValueError("Depth artifact is empty")
    if depth.dtype != np.float32:
        raise TypeError(f"Depth artifact must be float32; got {depth.dtype}")
    if not np.all(np.isfinite(depth)):
        raise ValueError("Depth artifact contains non-finite values")
    return {
        "shape": list(depth.shape),
        "dtype": str(depth.dtype),
        "minimum": float(depth.min()),
        "maximum": float(depth.max()),
        "mean": float(depth.mean()),
    }


def image_paths_from_directory(image_dir: Path) -> list[Path]:
    if not image_dir.is_dir():
        raise FileNotFoundError(f"Image directory not found: {image_dir}")
    return sorted(
        path.resolve()
        for path in image_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def image_paths_from_dataset(dataset_name: str) -> list[Path]:
    hifi_score_root = Path(
        os.environ.get("HIFI_SCORE_ROOT", os.environ.get("HIFI_RUNTIME_ROOT", str(Path(__file__).resolve().parents[4] / "src" / "hifi_runtime")))
    ).expanduser().resolve(strict=False)
    if not hifi_score_root.is_dir():
        raise FileNotFoundError(f"HiFi-Score root not found: {hifi_score_root}")
    root_text = str(hifi_score_root)
    while root_text in sys.path:
        sys.path.remove(root_text)
    sys.path.insert(0, root_text)
    if "dataset" in sys.modules:
        del sys.modules["dataset"]
    from dataset import annot_loader
    images, *_ = annot_loader(dataset_name)
    return [Path(value).expanduser().resolve(strict=False) for value in images]


def collect_images(args: argparse.Namespace) -> list[Path]:
    if args.image_dir:
        source_mode = "image_dir"
        images = image_paths_from_directory(Path(args.image_dir).expanduser())
    else:
        source_mode = "dataset"
        images = image_paths_from_dataset(args.dataset)
    unique: OrderedDict[str, Path] = OrderedDict()
    for path in sorted(images, key=lambda item: str(item)):
        unique.setdefault(str(path), path)
    selected = list(unique.values())
    only_image = os.environ.get("ONLY_IMAGE", "").strip()
    if only_image:
        only_name = Path(only_image).name
        selected = [path for path in selected if path.name == only_name]
        if not selected:
            raise ValueError(
                f"ONLY_IMAGE={only_image!r} was not found in the {source_mode} image list"
            )
    env_limit = int(os.environ.get("LIMIT_IMAGES", "0"))
    effective_limit = args.limit if args.limit > 0 else env_limit
    if effective_limit > 0:
        selected = selected[:effective_limit]
    if args.total_parts < 1:
        raise ValueError("--total_parts must be >= 1")
    if args.cur_part < 0 or args.cur_part >= args.total_parts:
        raise ValueError("--cur_part must be in [0, total_parts)")
    if args.total_parts > 1:
        number_of_images = len(selected)
        part_size = number_of_images // args.total_parts
        begin = part_size * args.cur_part
        end = (
            number_of_images
            if args.cur_part == args.total_parts - 1
            else part_size * (args.cur_part + 1)
        )
        print(
            "Applying legacy internal part split: "
            f"cur_part={args.cur_part}, total_parts={args.total_parts}, "
            f"begin={begin}, end={end}",
            flush=True,
        )
        selected = selected[begin:end]
    return selected


def build_pipeline(model_name: str, device: int) -> Any:
    from transformers import pipeline
    return pipeline(task="depth-estimation", model=model_name, device=device)


def predicted_depth_to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "squeeze"):
        value = value.squeeze()
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    depth = np.asarray(value).astype(np.float32, copy=False)
    if depth.ndim != 2:
        raise ValueError(f"DPT predicted_depth must become 2-D; got {depth.shape}")
    if depth.size == 0:
        raise ValueError("DPT predicted_depth is empty")
    if not np.all(np.isfinite(depth)):
        raise ValueError("DPT predicted_depth contains non-finite values")
    return depth


def generator_summary_path(
    out_dir: Path, run_id: str, shard_index: int, shard_count: int
) -> Path:
    explicit = os.environ.get(
        "DEPTH_GENERATOR_SUMMARY_JSON",
        os.environ.get("GENERATOR_SUMMARY_JSON", ""),
    ).strip()
    if explicit:
        return Path(explicit).expanduser()
    filename = (
        f"depth_{sanitize_component(run_id)}_"
        f"part{shard_index:04d}_of_{shard_count:04d}.json"
    )
    log_dir = os.environ.get("LOG_DIR", "").strip()
    if log_dir:
        return Path(log_dir).expanduser() / "generator_summaries" / filename
    return out_dir / "_generator_summaries" / filename


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    dataset = os.environ.get("DATASET", args.dataset).strip()
    run_id = os.environ.get(
        "PREPROCESS_RUN_ID", os.environ.get("RUN_ID", "manual")
    ).strip()
    dry_run = env_flag("PREPROCESS_GENERATOR_DRY_RUN", False)
    fail_fast = env_flag("PREPROCESS_FAIL_FAST", True)
    rtpt_initials = os.environ.get("RTPT_INITIALS", "AH").strip()
    physical_shard_index = int(
        os.environ.get("PREPROCESS_SHARD_INDEX", str(args.cur_part))
    )
    physical_shard_count = int(
        os.environ.get("PREPROCESS_SHARD_COUNT", str(args.total_parts))
    )
    summary_path = generator_summary_path(
        out_dir, run_id, physical_shard_index, physical_shard_count
    )
    started_at = utc_now()
    start_clock = time.perf_counter()
    source_mode = "image_dir" if args.image_dir else "dataset"
    summary: dict[str, Any] = {
        "schema_version": 1,
        "status": "running",
        "stage": "depth",
        "dataset": dataset,
        "run_id": run_id,
        "source_mode": source_mode,
        "image_dir": str(Path(args.image_dir).expanduser().resolve(strict=False))
        if args.image_dir
        else None,
        "output_dir": str(out_dir.resolve(strict=False)),
        "model": args.model,
        "requested_device": args.device,
        "shard_index": physical_shard_index,
        "shard_count": physical_shard_count,
        "internal_shard_index": args.cur_part,
        "internal_shard_count": args.total_parts,
        "dry_run": dry_run,
        "fail_fast": fail_fast,
        "summary_path": str(summary_path.resolve(strict=False)),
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
    depth_pipeline = None
    pipeline_status = "not_initialized"
    failures: list[dict[str, Any]] = []
    try:
        image_paths = collect_images(args)
        summary["selected_images"] = len(image_paths)
        print(f"Dataset          : {dataset}")
        print(f"Source mode      : {source_mode}")
        print(f"Images to process: {len(image_paths)}")
        print(f"Output dir       : {out_dir}")
        print(f"Depth model      : {args.model}")
        print(f"Pipeline device  : {args.device}")
        print(f"Dry run          : {dry_run}")
        rtpt = RTPT(
            name_initials=rtpt_initials,
            experiment_name=f"DEPTH_{sanitize_component(dataset)}",
            max_iterations=max(1, len(image_paths)),
        )
        rtpt.start()
        for image_index, image_path in enumerate(image_paths, start=1):
            item_start = time.perf_counter()
            output_path = out_dir / f"{image_path.stem}.npy"
            item: dict[str, Any] = {
                "index": image_index,
                "image_path": str(image_path.resolve(strict=False)),
                "image_name": image_path.name,
                "image_prefix": image_path.stem,
                "output_path": str(output_path.resolve(strict=False)),
                "status": "running",
            }
            try:
                existing_valid = False
                existing_validation = None
                if output_path.exists():
                    try:
                        existing_validation = validate_depth_artifact(output_path)
                        existing_valid = True
                    except Exception as exc:
                        summary["invalid_existing_outputs"] += 1
                        item["existing_validation_error"] = (
                            f"{type(exc).__name__}: {exc}"
                        )
                else:
                    summary["missing_outputs"] += 1
                if existing_valid:
                    summary["valid_existing_outputs"] += 1
                    item["status"] = "skipped_valid_existing"
                    item["artifact"] = existing_validation
                    print(
                        f"[{image_index}/{len(image_paths)}] "
                        f"SKIP valid existing {output_path.name}",
                        flush=True,
                    )
                elif dry_run:
                    summary["would_generate_outputs"] += 1
                    item["status"] = "dry_run_would_generate"
                    print(
                        f"[{image_index}/{len(image_paths)}] "
                        f"DRY RUN would generate {image_path.name}",
                        flush=True,
                    )
                else:
                    if not image_path.is_file():
                        raise FileNotFoundError(f"Image not found: {image_path}")
                    if depth_pipeline is None:
                        depth_pipeline = build_pipeline(args.model, args.device)
                        pipeline_status = "initialized"
                        summary["pipeline_status"] = pipeline_status
                    from PIL import Image
                    with Image.open(image_path) as opened_image:
                        image = opened_image.convert("RGB")
                        original_size = list(image.size)
                        result = depth_pipeline(image)
                    if not isinstance(result, dict) or "predicted_depth" not in result:
                        raise RuntimeError(
                            "Depth pipeline result must contain predicted_depth"
                        )
                    depth = predicted_depth_to_numpy(result["predicted_depth"])
                    atomic_save_numpy(output_path, depth)
                    artifact_validation = validate_depth_artifact(output_path)
                    summary["generated_outputs"] += 1
                    item["status"] = "generated"
                    item["original_image_size"] = original_size
                    item["artifact"] = artifact_validation
                    print(
                        f"[{image_index}/{len(image_paths)}] saved {output_path}",
                        flush=True,
                    )
            except Exception as exc:
                summary["failed_images"] += 1
                item["status"] = "failed"
                item["error_type"] = type(exc).__name__
                item["error"] = str(exc)
                failures.append(
                    {
                        "image_name": image_path.name,
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    }
                )
                print(
                    f"[ERROR] {image_path.name}: {type(exc).__name__}: {exc}",
                    flush=True,
                )
                if fail_fast:
                    raise
            finally:
                item["wall_clock_seconds"] = round(
                    time.perf_counter() - item_start, 6
                )
                summary["images"].append(item)
                rtpt.step(
                    subtitle=f"{image_index}/{len(image_paths)} {image_path.name}"
                )
        if failures:
            raise RuntimeError(
                f"Depth generation failed for {len(failures)} image(s)"
            )
        summary["status"] = "dry_run_passed" if dry_run else "passed"
    except Exception as exc:
        summary["status"] = "failed"
        summary["error_type"] = type(exc).__name__
        summary["error"] = str(exc)
        raise
    finally:
        summary.setdefault("pipeline_status", pipeline_status)
        summary["finished_at_utc"] = utc_now()
        summary["wall_clock_seconds"] = round(
            time.perf_counter() - start_clock, 6
        )
        atomic_write_json(summary_path, summary)
        print()
        print(f"Depth generator status: {summary['status']}", flush=True)
        print(f"Generator summary: {summary_path}", flush=True)


if __name__ == "__main__":
    main()
