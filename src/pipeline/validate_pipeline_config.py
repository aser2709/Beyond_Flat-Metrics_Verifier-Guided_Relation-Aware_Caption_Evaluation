#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SUPPORTED_DATASETS = (
    "flickr8k_exp",
    "pascal50s",
    "aro_visual_genome",
)

LOCKED_VALUES = {
    "TEXT_HSG_MODEL_NAME": "Qwen/Qwen3-32B",
    "TEXT_HSG_QWEN_NO_THINKING": "1",
    "TEXT_HSG_NORMALIZER_MODE": "off",
    "TEXT_HSG_TORCH_DTYPE": "bfloat16",
    "TEXT_HSG_DEVICE_MAP": "auto",
    "TEXT_HSG_GPU_GROUPS": "auto",
    "TEXT_HSG_GPUS_PER_WORKER": "4",
    "TEXT_HSG_MAX_WORKERS": "4",
    "CLEAN_RANK_TOP_PAIRS": "20",
    "CLEAN_RANK_RENDER_PAIR_LIMIT": "20",
    "STAGE05_MAX_RENDERED_CANDIDATES_PER_RELATION": "10",
    "STAGE05_MIN_CROP_SIDE_PX": "96",
    "STAGE06_MODEL_NAME": "Qwen/Qwen3-VL-32B-Instruct",
    "STAGE06_STRICT_RULE_VERSION": "strict_yes_gt_no_with_entity_identity_gate_and_full_image_fallback_v3",
    "STAGE06_MAX_CANDIDATES_PER_RELATION": "10",
    "STAGE06_STOP_AFTER_YES": "5",
}

EXPECTED_DATASET_COUNTS = {
    "flickr8k_exp": {
        "BENCHMARK_EXPECTED_SOURCE_ROWS": 1000,
        "BENCHMARK_EXPECTED_CAPTION_ROWS": 5664,
        "BENCHMARK_EXPECTED_IMAGE_ROWS": 1000,
    },
    "pascal50s": {
        "BENCHMARK_EXPECTED_SOURCE_ROWS": 4000,
        "BENCHMARK_EXPECTED_CAPTION_ROWS": 8000,
        "BENCHMARK_EXPECTED_IMAGE_ROWS": 1000,
    },
    "aro_visual_genome": {
        "BENCHMARK_EXPECTED_SOURCE_ROWS": 23937,
        "BENCHMARK_EXPECTED_CAPTION_ROWS": 47874,
        "BENCHMARK_EXPECTED_IMAGE_ROWS": 23937,
    },
}

FLICKR_LOCKED_INVENTORY_SHA256 = (
    "b4fb72f6f8e08c56f4b3080b326cb1cb839143a231818b49ef332ff4bd6c7c09"
)
ARO_LOCKED_CROP_CONTRACT = "official_pil_crop_unclamped_xyxy_v1"

REQUIRED_KEYS = (
    "DATASET",
    "BENCHMARK_SOURCE_JSON",
    "BENCHMARK_SOURCE_SHA256",
    "BENCHMARK_IMAGE_ROOTS",
    "BENCHMARK_EXPECTED_SOURCE_ROWS",
    "BENCHMARK_EXPECTED_CAPTION_ROWS",
    "BENCHMARK_EXPECTED_IMAGE_ROWS",
    "CAPTION_MANIFEST",
    "IMG_MANIFEST",
    "BENCHMARK_MANIFEST_SUMMARY",
    "BENCHMARK_MANIFEST_VALIDATION",
    "PIPELINE_DATASET_ROOT",
    "PIPELINE_LOG_DIR",
    "PIPELINE_SUMMARY_DIR",
    "PIPELINE_WORK_ROOT",
    "PIPELINE_SHARD_ROOT",
    "PIPELINE_RESUME_ROOT",
    "TEXT_HSG_STAGE_DIR",
    "TEXT_HSG_JSONL",
    "RELATION_OUTPUT_DIR",
    "OUT_ROOT",
    "IMG_FLAT_DIR",
    "LOG_DIR",
    "CANDIDATE_MASK_OUTPUT_DIR",
    "CLEAN_RANK_OUTPUT_DIR",
    "STAGE05_STAGE04_ROOT",
    "STAGE05_STAGE03_MANIFEST",
    "STAGE05_OUTPUT_ROOT",
    "STAGE05_RUN_LOG_DIR",
    "STAGE06_INPUT_JSONL",
    "STAGE06_OUTPUT_DIR",
    "HIFI_SCORE_ROOT",
    "HIFI_SCORE_SOURCE_ROOT",
    "HIFI_HPG_ROOT",
    "SAM_CHECKPOINT",
    "GLIP_REPO",
    "GLIP_CONFIG",
    "GLIP_WEIGHT",
    "SALIENCY_REPO",
    "SALIENCY_MODEL_PATH",
    "DOCKER_SAM",
    "DOCKER_ONEFORMER",
    "DOCKER_HIFI",
    "DOCKER_GLIP",
    "ONEFORMER_CONFIG",
    "ONEFORMER_WEIGHTS",
    "BLIP2_GLOBAL_MODEL_TYPE",
    "DEPTH_MODEL",
)

PRIMARY_WRITABLE_KEYS = (
    "PIPELINE_DATASET_ROOT",
    "PIPELINE_LOG_DIR",
    "PIPELINE_SUMMARY_DIR",
    "PIPELINE_WORK_ROOT",
    "PIPELINE_SHARD_ROOT",
    "PIPELINE_RESUME_ROOT",
)

STAGE_ROOT_KEYS = (
    "TEXT_HSG_STAGE_DIR",
    "RELATION_OUTPUT_DIR",
    "OUT_ROOT",
    "CANDIDATE_MASK_OUTPUT_DIR",
    "CLEAN_RANK_OUTPUT_DIR",
    "STAGE05_OUTPUT_ROOT",
    "STAGE06_OUTPUT_DIR",
)

HOST_ASSET_KEYS = (
    "HIFI_SCORE_ROOT",
    "HIFI_SCORE_SOURCE_ROOT",
    "HIFI_HPG_ROOT",
    "SAM_CHECKPOINT",
    "GLIP_REPO",
    "GLIP_CONFIG",
    "GLIP_WEIGHT",
    "SALIENCY_REPO",
    "SALIENCY_MODEL_PATH",
)

ASSIGNMENT_RE = re.compile(
    r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*?)\s*$"
)
VAR_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}|\$([A-Za-z_][A-Za-z0-9_]*)")
UNSAFE_RE = re.compile(r"`|\$\(|\bsource\b|\beval\b|\bexec\b|[;&|<>]")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def strip_quotes(value: str) -> str:
    value = value.strip()
    if (
        len(value) >= 2
        and value[0] == value[-1]
        and value[0] in {"'", '"'}
    ):
        return value[1:-1]
    return value


def expand_value(value: str, values: dict[str, str]) -> str:
    result = value
    for _ in range(20):
        previous = result

        def replacement(match: re.Match[str]) -> str:
            name = match.group(1) or match.group(2)
            return values.get(name, os.environ.get(name, match.group(0)))

        result = VAR_RE.sub(replacement, result)
        if result == previous:
            break
    return os.path.expanduser(result)


def parse_config(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for line_number, raw_line in enumerate(
        path.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        line = raw_line.strip()
        if not line or line.startswith("#") or line.startswith("#!"):
            continue
        if UNSAFE_RE.search(line):
            raise ValueError(
                f"{path}:{line_number}: unsupported shell syntax in deterministic config"
            )
        match = ASSIGNMENT_RE.match(raw_line)
        if not match:
            raise ValueError(
                f"{path}:{line_number}: expected a static NAME=value assignment"
            )
        name = match.group(1)
        raw_value = strip_quotes(match.group(2))
        values[name] = expand_value(raw_value, values)

    unresolved = {
        name: value
        for name, value in values.items()
        if "$" in value
    }
    if unresolved:
        raise ValueError(
            f"{path}: unresolved variables: "
            + ", ".join(f"{key}={value}" for key, value in sorted(unresolved.items()))
        )
    return values


def resolved_path(value: str) -> Path:
    return Path(value).expanduser().resolve(strict=False)


def nearest_existing_parent(path: Path) -> Path:
    current = path
    while not current.exists() and current != current.parent:
        current = current.parent
    return current


def count_nonempty_lines(path: Path) -> int:
    with path.open("r", encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def check_runtime_image(image: str) -> dict[str, Any]:
    if shutil.which("docker") is None:
        raise RuntimeError("docker executable was not found")
    result = subprocess.run(
        ["docker", "image", "inspect", image],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
        timeout=60,
    )
    if result.returncode != 0:
        raise RuntimeError(f"Docker image missing: {image}")
    return {"image": image, "status": "present"}


def validate_one(
    config_path: Path,
    *,
    phase: str,
    mode: str,
    resume: bool,
    check_runtime: bool,
) -> dict[str, Any]:
    values = parse_config(config_path)

    missing = [key for key in REQUIRED_KEYS if not values.get(key, "").strip()]
    if missing:
        raise ValueError(
            f"{config_path}: missing required variables: {', '.join(missing)}"
        )

    dataset = values["DATASET"]
    if dataset not in SUPPORTED_DATASETS:
        raise ValueError(
            f"{config_path}: unsupported DATASET={dataset!r}; "
            f"expected one of {SUPPORTED_DATASETS}"
        )

    expected_counts = EXPECTED_DATASET_COUNTS[dataset]
    for key, expected in expected_counts.items():
        try:
            actual = int(values.get(key, ""))
        except ValueError as exc:
            raise ValueError(f"{config_path}: {key} must be an integer") from exc
        if actual != expected:
            raise ValueError(
                f"{config_path}: {key} is locked to {expected}; found {actual}"
            )

    for key, expected in LOCKED_VALUES.items():
        actual = values.get(key, "")
        if actual != expected:
            raise ValueError(
                f"{config_path}: {key} is locked to {expected!r}; found {actual!r}"
            )

    source = resolved_path(values["BENCHMARK_SOURCE_JSON"])
    if not source.is_file():
        raise FileNotFoundError(f"{dataset}: benchmark source missing: {source}")

    source_sha = sha256_file(source)
    expected_source_sha = values["BENCHMARK_SOURCE_SHA256"].lower()
    if source_sha != expected_source_sha:
        raise RuntimeError(
            f"{dataset}: benchmark source SHA mismatch: "
            f"expected {expected_source_sha}, found {source_sha}"
        )

    source_value = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(source_value, (dict, list)):
        raise TypeError(f"{dataset}: benchmark source must be a list or mapping")
    source_rows = len(source_value)
    expected_source_rows = EXPECTED_DATASET_COUNTS[dataset][
        "BENCHMARK_EXPECTED_SOURCE_ROWS"
    ]
    if source_rows != expected_source_rows:
        raise RuntimeError(
            f"{dataset}: source rows {source_rows} != {expected_source_rows}"
        )

    dataset_contract: dict[str, Any] = {
        "expected_source_rows": expected_source_rows,
        "expected_caption_rows": EXPECTED_DATASET_COUNTS[dataset][
            "BENCHMARK_EXPECTED_CAPTION_ROWS"
        ],
        "expected_image_rows": EXPECTED_DATASET_COUNTS[dataset][
            "BENCHMARK_EXPECTED_IMAGE_ROWS"
        ],
        "stage00_gpu_group_contract": {
            "policy": values["TEXT_HSG_GPU_GROUPS"],
            "gpus_per_worker": int(values["TEXT_HSG_GPUS_PER_WORKER"]),
            "max_workers": int(values["TEXT_HSG_MAX_WORKERS"]),
            "torch_dtype": values["TEXT_HSG_TORCH_DTYPE"],
            "device_map": values["TEXT_HSG_DEVICE_MAP"],
        },
    }

    if dataset == "flickr8k_exp":
        inventory_raw = values.get("FLICKR_EVALUATION_INVENTORY_JSON", "")
        inventory_sha_expected = values.get(
            "FLICKR_EVALUATION_INVENTORY_SHA256", ""
        ).lower()
        if not inventory_raw or not inventory_sha_expected:
            raise ValueError(
                f"{config_path}: Flickr inventory path and SHA are required"
            )
        inventory = resolved_path(inventory_raw)
        if not inventory.is_file():
            raise FileNotFoundError(
                f"flickr8k_exp: evaluation inventory missing: {inventory}"
            )
        inventory_sha = sha256_file(inventory)
        if inventory_sha_expected != FLICKR_LOCKED_INVENTORY_SHA256:
            raise RuntimeError(
                "Flickr configured inventory SHA does not equal the locked original-result SHA"
            )
        if inventory_sha != inventory_sha_expected:
            raise RuntimeError(
                f"Flickr inventory SHA mismatch: {inventory_sha} != {inventory_sha_expected}"
            )
        inventory_value = json.loads(inventory.read_text(encoding="utf-8"))
        if isinstance(inventory_value, dict):
            inventory_rows = len(inventory_value)
        elif isinstance(inventory_value, list):
            inventory_rows = len(inventory_value)
        else:
            raise TypeError("Flickr inventory must be a list or mapping")
        if inventory_rows != 5664:
            raise RuntimeError(
                f"Flickr original-result inventory rows {inventory_rows} != 5664"
            )
        if values.get("FLICKR_LIVE_LOADER_ROWS_BEFORE_INVENTORY_FILTER") != "5822":
            raise RuntimeError("Flickr live-loader prefilter count must be 5822")
        if values.get("FLICKR_EXCLUDED_LIVE_ROWS") != "158":
            raise RuntimeError("Flickr excluded live-loader count must be 158")
        dataset_contract.update(
            {
                "evaluation_inventory": str(inventory),
                "evaluation_inventory_sha256": inventory_sha,
                "evaluation_inventory_rows": inventory_rows,
                "live_loader_rows_before_inventory_filter": 5822,
                "excluded_live_rows": 158,
                "paper_reported_rows": 5644,
                "released_original_result_rows": 5664,
            }
        )

    if dataset == "aro_visual_genome":
        if values.get("ARO_CROP_CONTRACT") != ARO_LOCKED_CROP_CONTRACT:
            raise RuntimeError(
                f"ARO_CROP_CONTRACT must be {ARO_LOCKED_CROP_CONTRACT}"
            )
        if values.get("ARO_UNIQUE_SOURCE_IMAGES") != "5316":
            raise RuntimeError("ARO_UNIQUE_SOURCE_IMAGES must be 5316")
        if values.get("ARO_OFFICIAL_RELATION_CROP_UNITS") != "23937":
            raise RuntimeError("ARO_OFFICIAL_RELATION_CROP_UNITS must be 23937")
        dataset_contract.update(
            {
                "crop_contract": ARO_LOCKED_CROP_CONTRACT,
                "unique_source_images": 5316,
                "official_relation_crop_units": 23937,
            }
        )

    image_roots = [
        resolved_path(item)
        for item in values["BENCHMARK_IMAGE_ROOTS"].split(":")
        if item.strip()
    ]
    if not image_roots:
        raise ValueError(f"{dataset}: BENCHMARK_IMAGE_ROOTS is empty")
    missing_roots = [str(path) for path in image_roots if not path.is_dir()]
    if missing_roots:
        raise FileNotFoundError(
            f"{dataset}: image roots missing: {', '.join(missing_roots)}"
        )

    host_assets: dict[str, str] = {}
    for key in HOST_ASSET_KEYS:
        path = resolved_path(values[key])
        should_be_dir = key.endswith("_ROOT") or key.endswith("_REPO")
        exists = path.is_dir() if should_be_dir else path.is_file()
        if not exists:
            kind = "directory" if should_be_dir else "file"
            raise FileNotFoundError(
                f"{dataset}: required {kind} missing for {key}: {path}"
            )
        host_assets[key] = str(path)

    dataset_root = resolved_path(values["PIPELINE_DATASET_ROOT"])

    writable_paths: dict[str, Path] = {}
    for key in (*PRIMARY_WRITABLE_KEYS, *STAGE_ROOT_KEYS):
        path = resolved_path(values[key])
        writable_paths[key] = path
        try:
            path.relative_to(dataset_root)
        except ValueError as exc:
            raise ValueError(
                f"{dataset}: {key} must be inside PIPELINE_DATASET_ROOT: {path}"
            ) from exc

    primary_values = [writable_paths[key] for key in PRIMARY_WRITABLE_KEYS]
    if len(set(primary_values)) != len(primary_values):
        raise ValueError(f"{dataset}: primary writable roots must be distinct")

    stage_values = [writable_paths[key] for key in STAGE_ROOT_KEYS]
    if len(set(stage_values)) != len(stage_values):
        raise ValueError(f"{dataset}: stage output roots must be distinct")

    for key, path in writable_paths.items():
        parent = nearest_existing_parent(path)
        if not parent.exists():
            raise FileNotFoundError(
                f"{dataset}: no existing parent for writable path {key}: {path}"
            )
        if not os.access(parent, os.W_OK):
            raise PermissionError(
                f"{dataset}: nearest existing parent is not writable for {key}: {parent}"
            )

    generated_manifests = {
        "CAPTION_MANIFEST": resolved_path(values["CAPTION_MANIFEST"]),
        "IMG_MANIFEST": resolved_path(values["IMG_MANIFEST"]),
    }

    manifest_checks: dict[str, Any] = {}
    if phase == "complete":
        for key, path in generated_manifests.items():
            if not path.is_file():
                raise FileNotFoundError(f"{dataset}: generated manifest missing: {path}")
            manifest_checks[key] = {
                "path": str(path),
                "sha256": sha256_file(path),
                "rows": count_nonempty_lines(path),
            }

        expected_caption_rows = int(values.get("BENCHMARK_EXPECTED_CAPTION_ROWS", "0") or "0")
        expected_image_rows = int(values.get("BENCHMARK_EXPECTED_IMAGE_ROWS", "0") or "0")

        if expected_caption_rows:
            actual = manifest_checks["CAPTION_MANIFEST"]["rows"]
            if actual != expected_caption_rows:
                raise RuntimeError(
                    f"{dataset}: caption manifest rows {actual} != {expected_caption_rows}"
                )

        if expected_image_rows:
            actual = manifest_checks["IMG_MANIFEST"]["rows"]
            if actual != expected_image_rows:
                raise RuntimeError(
                    f"{dataset}: image manifest rows {actual} != {expected_image_rows}"
                )

    if mode == "real" and not resume:
        nonempty_existing = []
        for key in STAGE_ROOT_KEYS:
            path = writable_paths[key]
            if path.is_dir() and any(path.iterdir()):
                nonempty_existing.append(f"{key}={path}")
        if nonempty_existing:
            raise RuntimeError(
                f"{dataset}: existing non-empty stage roots require --resume: "
                + ", ".join(nonempty_existing)
            )

    runtime = {}
    if check_runtime:
        runtime["docker_images"] = [
            check_runtime_image(values[key])
            for key in ("DOCKER_SAM", "DOCKER_ONEFORMER", "DOCKER_HIFI", "DOCKER_GLIP")
        ]

        oneformer_command = (
            f"test -f {values['ONEFORMER_CONFIG']!r} "
            f"&& test -f {values['ONEFORMER_WEIGHTS']!r}"
        )
        oneformer_result = subprocess.run(
            [
                "docker",
                "run",
                "--rm",
                "--entrypoint",
                "/bin/bash",
                values["DOCKER_ONEFORMER"],
                "-lc",
                oneformer_command,
            ],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
            timeout=120,
        )
        if oneformer_result.returncode != 0:
            raise RuntimeError(
                "OneFormer config or weights are missing inside "
                f"{values['DOCKER_ONEFORMER']}: "
                + oneformer_result.stderr.strip()
            )
        runtime["oneformer_container_assets"] = {
            "config": values["ONEFORMER_CONFIG"],
            "weights": values["ONEFORMER_WEIGHTS"],
            "status": "present",
        }

        if shutil.which("nvidia-smi") is None:
            raise RuntimeError("nvidia-smi executable was not found")
        result = subprocess.run(
            ["nvidia-smi", "-L"],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
            timeout=60,
        )
        if result.returncode != 0:
            raise RuntimeError("nvidia-smi -L failed: " + result.stderr.strip())
        runtime["nvidia_smi"] = result.stdout.splitlines()

    return {
        "dataset": dataset,
        "config": str(config_path.resolve()),
        "config_sha256": sha256_file(config_path),
        "phase": phase,
        "mode": mode,
        "resume": resume,
        "benchmark_source": str(source),
        "benchmark_source_sha256": source_sha,
        "benchmark_source_rows": source_rows,
        "dataset_contract": dataset_contract,
        "image_roots": [str(path) for path in image_roots],
        "dataset_root": str(dataset_root),
        "writable_paths": {
            key: str(path)
            for key, path in sorted(writable_paths.items())
        },
        "host_assets": host_assets,
        "generated_manifests": manifest_checks,
        "runtime": runtime,
        "status": "passed",
    }


def check_cross_dataset_isolation(results: list[dict[str, Any]]) -> None:
    seen: dict[tuple[str, str], str] = {}
    roots: list[tuple[str, str, Path]] = []

    for result in results:
        dataset = result["dataset"]
        for key, value in result["writable_paths"].items():
            path = resolved_path(value)
            identity = (key, str(path))
            previous = seen.get(identity)
            if previous is not None and previous != dataset:
                raise RuntimeError(
                    f"Shared writable root rejected: {key}={path} "
                    f"is used by {previous} and {dataset}"
                )
            seen[identity] = dataset

        roots.append(
            (
                dataset,
                "PIPELINE_DATASET_ROOT",
                resolved_path(result["dataset_root"]),
            )
        )

    for index, (dataset_a, key_a, path_a) in enumerate(roots):
        for dataset_b, key_b, path_b in roots[index + 1 :]:
            if path_a == path_b:
                raise RuntimeError(
                    f"Datasets share PIPELINE_DATASET_ROOT: {dataset_a}, {dataset_b}: {path_a}"
                )
            if path_a in path_b.parents or path_b in path_a.parents:
                raise RuntimeError(
                    f"Dataset roots overlap: {dataset_a}={path_a}, {dataset_b}={path_b}"
                )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", action="append", required=True)
    parser.add_argument("--phase", choices=("source", "complete"), default="source")
    parser.add_argument(
        "--mode",
        choices=("preview", "generator_dry_run", "real"),
        default="preview",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--check-runtime", action="store_true")
    parser.add_argument("--report-json", required=True)
    args = parser.parse_args()

    report_path = Path(args.report_json).expanduser().resolve(strict=False)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    started = datetime.now(timezone.utc)

    try:
        results = [
            validate_one(
                Path(value).expanduser().resolve(),
                phase=args.phase,
                mode=args.mode,
                resume=args.resume,
                check_runtime=args.check_runtime,
            )
            for value in args.config
        ]

        datasets = [result["dataset"] for result in results]
        if len(set(datasets)) != len(datasets):
            raise RuntimeError("Duplicate DATASET values are not allowed")

        check_cross_dataset_isolation(results)

        payload = {
            "schema_version": 1,
            "status": "passed",
            "phase": args.phase,
            "mode": args.mode,
            "resume": args.resume,
            "production_modified": False,
            "datasets": results,
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "wall_clock_seconds": (
                datetime.now(timezone.utc) - started
            ).total_seconds(),
        }
        exit_code = 0

    except Exception as error:
        payload = {
            "schema_version": 1,
            "status": "failed",
            "phase": args.phase,
            "mode": args.mode,
            "resume": args.resume,
            "production_modified": False,
            "error_type": type(error).__name__,
            "error": str(error),
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "wall_clock_seconds": (
                datetime.now(timezone.utc) - started
            ).total_seconds(),
        }
        exit_code = 2

    temporary = report_path.with_name(report_path.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(report_path)

    print(json.dumps(payload, sort_keys=True))
    raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
