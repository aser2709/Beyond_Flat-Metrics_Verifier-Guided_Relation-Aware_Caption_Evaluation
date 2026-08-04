#!/usr/bin/env python3
"""Dynamic multi-GPU launcher for caption-level relation extraction.

Patched from relcf_82_run_qwen_verifier_sharded.py after verifying that only
its GPU discovery, scheduling, subprocess, resume, and summary patterns are
applicable. Verifier-specific one-input/one-output assumptions are removed.

The exact extractor interface and native source-index sharding were verified
against run_relation_extraction_sharded_from_flickr_base.sh. This launcher
intentionally does not merge shards; byte-preserving merge is Step 4.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

try:
    from rtpt.rtpt import RTPT
except ImportError as exc:
    raise ImportError(
        "RTPT is required. Install it with: python -m pip install rtpt==0.0.4"
    ) from exc


@dataclass(frozen=True)
class GPUInfo:
    index: int
    name: str
    total_mib: int
    free_mib: int
    used_mib: int
    utilization_pct: int

    @property
    def free_fraction(self) -> float:
        return float(self.free_mib) / float(self.total_mib) if self.total_mib else 0.0


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}: {exc}") from exc
            if not isinstance(row, dict):
                raise TypeError(f"Expected object at {path}:{line_number}")
            rows.append(row)
    return rows


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def parse_explicit_groups(text: str) -> List[str]:
    groups = [value.strip() for value in text.split(";") if value.strip()]
    if not groups:
        raise ValueError("No GPU groups provided")
    seen: Set[str] = set()
    for group in groups:
        devices = [value.strip() for value in group.split(",") if value.strip()]
        if not devices:
            raise ValueError(f"Empty GPU group: {group!r}")
        if any(not value.isdigit() for value in devices):
            raise ValueError(f"GPU groups must contain numeric physical GPU IDs: {group!r}")
        overlap = seen.intersection(devices)
        if overlap:
            raise ValueError(f"GPU devices appear in multiple concurrent groups: {sorted(overlap)}")
        seen.update(devices)
    return groups


def parse_gpu_set(text: str) -> Set[int]:
    values: Set[int] = set()
    for token in text.replace(";", ",").split(","):
        token = token.strip()
        if not token:
            continue
        if not token.isdigit():
            raise ValueError(f"Invalid GPU ID in --exclude_gpus: {token!r}")
        values.add(int(token))
    return values


def query_gpus() -> List[GPUInfo]:
    command = [
        "nvidia-smi",
        "--query-gpu=index,name,memory.total,memory.free,memory.used,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]
    try:
        completed = subprocess.run(command, check=True, capture_output=True, text=True)
    except FileNotFoundError as exc:
        raise RuntimeError("nvidia-smi was not found; use explicit --gpu_groups instead") from exc
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"nvidia-smi failed: {exc.stderr.strip()}") from exc

    gpus: List[GPUInfo] = []
    for line_number, line in enumerate(completed.stdout.splitlines(), start=1):
        if not line.strip():
            continue
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 6:
            raise RuntimeError(f"Unexpected nvidia-smi output at line {line_number}: {line!r}")
        try:
            gpus.append(
                GPUInfo(
                    index=int(parts[0]),
                    name=parts[1],
                    total_mib=int(parts[2]),
                    free_mib=int(parts[3]),
                    used_mib=int(parts[4]),
                    utilization_pct=int(parts[5]),
                )
            )
        except ValueError as exc:
            raise RuntimeError(f"Could not parse nvidia-smi output: {line!r}") from exc
    if not gpus:
        raise RuntimeError("nvidia-smi returned no GPUs")
    return gpus


def discover_auto_groups(
    *,
    gpus_per_worker: int,
    min_free_memory_mib: int,
    min_free_memory_fraction: float,
    max_gpu_utilization: int,
    max_workers: int,
    exclude_gpus: Set[int],
) -> Tuple[List[str], List[GPUInfo], List[GPUInfo]]:
    if gpus_per_worker <= 0:
        raise ValueError("--gpus_per_worker must be positive")
    if min_free_memory_mib < 0:
        raise ValueError("--min_free_memory_mib must be non-negative")
    if not 0.0 <= min_free_memory_fraction <= 1.0:
        raise ValueError("--min_free_memory_fraction must be within [0, 1]")
    if max_gpu_utilization < 0 or max_gpu_utilization > 100:
        raise ValueError("--max_gpu_utilization must be within [0, 100]")
    if max_workers < 0:
        raise ValueError("--max_workers must be >= 0")

    all_gpus = query_gpus()
    eligible = [
        gpu
        for gpu in all_gpus
        if gpu.index not in exclude_gpus
        and gpu.free_mib >= min_free_memory_mib
        and gpu.free_fraction >= min_free_memory_fraction
        and gpu.utilization_pct <= max_gpu_utilization
    ]

    # Highest free memory first; stable physical index tie-breaker.
    eligible.sort(key=lambda gpu: (-gpu.free_mib, gpu.index))
    possible_workers = len(eligible) // gpus_per_worker
    worker_count = possible_workers if max_workers == 0 else min(possible_workers, max_workers)
    selected = eligible[: worker_count * gpus_per_worker]

    groups: List[str] = []
    for start in range(0, len(selected), gpus_per_worker):
        group = selected[start : start + gpus_per_worker]
        if len(group) == gpus_per_worker:
            # Sort IDs within a worker for readable CUDA_VISIBLE_DEVICES values.
            groups.append(",".join(str(gpu.index) for gpu in sorted(group, key=lambda item: item.index)))
    return groups, all_gpus, eligible


def resolve_groups(args: argparse.Namespace, work_dir: Path) -> List[str]:
    mode = args.gpu_groups.strip()
    plan: Dict[str, Any]

    if mode.lower() != "auto":
        groups = parse_explicit_groups(mode)
        plan = {
            "mode": "explicit",
            "groups": groups,
            "gpus_per_worker": None,
        }
    else:
        deadline = time.monotonic() + max(0, args.wait_for_gpus_seconds)
        while True:
            groups, all_gpus, eligible = discover_auto_groups(
                gpus_per_worker=args.gpus_per_worker,
                min_free_memory_mib=args.min_free_memory_mib,
                min_free_memory_fraction=args.min_free_memory_fraction,
                max_gpu_utilization=args.max_gpu_utilization,
                max_workers=args.max_workers,
                exclude_gpus=parse_gpu_set(args.exclude_gpus),
            )
            if groups:
                break
            if time.monotonic() >= deadline:
                table = "\n".join(
                    f"GPU {gpu.index}: free={gpu.free_mib}/{gpu.total_mib} MiB "
                    f"({gpu.free_fraction:.1%}), util={gpu.utilization_pct}%, name={gpu.name}"
                    for gpu in all_gpus
                )
                raise RuntimeError(
                    "No complete free GPU group was found. "
                    f"Need {args.gpus_per_worker} GPUs per worker with free >= "
                    f"{args.min_free_memory_mib} MiB, free fraction >= "
                    f"{args.min_free_memory_fraction:.0%}, utilization <= "
                    f"{args.max_gpu_utilization}%.\nCurrent GPUs:\n{table}"
                )
            print(
                f"No complete GPU group available; waiting {args.gpu_poll_seconds}s...",
                flush=True,
            )
            time.sleep(args.gpu_poll_seconds)

        selected_ids = {
            int(value)
            for group in groups
            for value in group.split(",")
        }
        plan = {
            "mode": "auto",
            "groups": groups,
            "gpus_per_worker": args.gpus_per_worker,
            "min_free_memory_mib": args.min_free_memory_mib,
            "min_free_memory_fraction": args.min_free_memory_fraction,
            "max_gpu_utilization": args.max_gpu_utilization,
            "max_workers": args.max_workers,
            "exclude_gpus": sorted(parse_gpu_set(args.exclude_gpus)),
            "all_gpus": [asdict(gpu) | {"free_fraction": gpu.free_fraction} for gpu in all_gpus],
            "eligible_gpus": [asdict(gpu) | {"free_fraction": gpu.free_fraction} for gpu in eligible],
            "selected_gpu_ids": sorted(selected_ids),
        }

    work_dir.mkdir(parents=True, exist_ok=True)
    plan_path = work_dir / "gpu_plan.json"
    plan_path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")

    print("=" * 100)
    print("QWEN GPU PLAN")
    print("=" * 100)
    print(f"Mode: {plan['mode']}")
    for index, group in enumerate(groups):
        print(f"Worker {index}: physical GPUs {group}")
    print(f"Plan: {plan_path}")
    return groups


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def normalize_spaces(value: Any) -> str:
    return " ".join(str(value).split())


def normalize_loose(value: Any) -> str:
    text = re.sub(r"[^a-z0-9\s]", " ", str(value).lower())
    return normalize_spaces(text)


def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_") or "dataset"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def read_json(path: Path) -> Dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Expected JSON object: {path}")
    return value


def load_manifest(path: Path, limit: int) -> List[Dict[str, Any]]:
    rows = read_jsonl(path)
    rows = rows[:limit] if limit > 0 else rows
    if not rows:
        raise RuntimeError("Manifest has no active rows")
    for index, row in enumerate(rows):
        if "caption" not in row or "image_path" not in row:
            raise KeyError(f"Manifest row {index} requires caption and image_path")
    return rows


def hsg_coverage(manifest_rows: Sequence[Dict[str, Any]], hsg_path: Path) -> Dict[str, Any]:
    exact: Set[str] = set()
    loose: Set[str] = set()
    for row in read_jsonl(hsg_path):
        for caption in row:
            exact.add(normalize_spaces(caption))
            loose.add(normalize_loose(caption))

    exact_count = 0
    loose_count = 0
    missing: List[Dict[str, Any]] = []
    for index, row in enumerate(manifest_rows):
        caption = normalize_spaces(row["caption"])
        if caption in exact:
            exact_count += 1
        elif normalize_loose(caption) in loose:
            loose_count += 1
        else:
            missing.append({
                "source_sample_index": index,
                "source_key": str(row.get("source_key", index)),
                "caption": row["caption"],
            })
    return {
        "manifest_rows": len(manifest_rows),
        "exact_matches": exact_count,
        "loose_matches": loose_count,
        "missing_rows": len(missing),
        "missing_preview": missing[:10],
        "exact_hsg_keys": len(exact),
        "loose_hsg_keys": len(loose),
    }


def expected_indices(row_count: int, shard_id: int, num_shards: int) -> List[int]:
    return [index for index in range(row_count) if index % num_shards == shard_id]


def shard_paths(root: Path, dataset: str, shard_id: int, num_shards: int) -> Dict[str, Path]:
    width = max(3, len(str(num_shards - 1)))
    stem = f"{dataset}_relations_shard{shard_id:0{width}d}"
    return {
        "relations": root / f"{stem}.jsonl",
        "audit": root / f"{stem}.raw_audit.jsonl",
        "summary": root / f"{stem}.summary.json",
        "launcher": root / f"{stem}.launcher.json",
        "log": root / f"{stem}.log",
    }


def clean_shard(paths: Mapping[str, Path], remove_log: bool = False) -> None:
    for key in ("relations", "audit", "summary", "launcher"):
        paths[key].unlink(missing_ok=True)
    if remove_log:
        paths["log"].unlink(missing_ok=True)


def validate_shard(
    paths: Mapping[str, Path],
    signature_hash: str,
    row_count: int,
    shard_id: int,
    num_shards: int,
    require_complete_sidecar: bool,
) -> Dict[str, Any]:
    for key in ("relations", "audit", "summary", "launcher"):
        if not paths[key].exists():
            raise FileNotFoundError(paths[key])

    sidecar = read_json(paths["launcher"])
    if sidecar.get("signature_sha256") != signature_hash:
        raise ValueError("Launcher signature mismatch")
    if require_complete_sidecar and sidecar.get("status") != "validated_complete":
        raise ValueError(f"Launcher status is {sidecar.get('status')!r}")

    summary = read_json(paths["summary"])
    expected = set(expected_indices(row_count, shard_id, num_shards))
    expected_count = len(expected)
    calls = int(summary.get("caption_level_llm_calls", -1))
    accepted = int(summary.get("accepted_relations", -1))
    missing_hsg = int(summary.get("skipped", {}).get("missing_hsg_for_caption", 0))
    timing = summary.get("timing", {})
    config = summary.get("config", {})

    checks = {
        "source_rows_seen": int(summary.get("source_rows_seen", -1)) == expected_count,
        "calls_plus_missing_hsg": calls >= 0 and calls + missing_hsg == expected_count,
        "processed_caption_iterations": int(timing.get("processed_caption_iterations", -1)) == expected_count,
        "expected_caption_iterations": int(timing.get("expected_caption_iterations", -1)) == expected_count,
        "num_shards": int(config.get("num_shards", -1)) == num_shards,
        "shard_id": int(config.get("shard_id", -1)) == shard_id,
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise ValueError(f"Summary validation failed: {failed}")

    elapsed = timing.get("elapsed_seconds")
    if not isinstance(elapsed, (int, float)) or elapsed < 0:
        raise ValueError("Invalid elapsed_seconds")

    audit_rows = read_jsonl(paths["audit"])
    relation_rows = read_jsonl(paths["relations"])
    if len(audit_rows) != calls:
        raise ValueError(f"raw-audit rows {len(audit_rows)} != LLM calls {calls}")
    if accepted < 0 or len(relation_rows) != accepted:
        raise ValueError(f"relation rows {len(relation_rows)} != accepted_relations {accepted}")

    audit_indices: Set[int] = set()
    for row in audit_rows:
        source_index = int(row.get("source_sample_index", -1))
        if source_index not in expected or source_index in audit_indices:
            raise ValueError(f"Invalid or duplicate audit source index: {source_index}")
        audit_indices.add(source_index)

    relation_ids: Set[str] = set()
    for row in relation_rows:
        source_index = int(row.get("source_sample_index", -1))
        relation_id = str(row.get("relation_id", ""))
        if source_index not in expected:
            raise ValueError(f"Relation source index outside shard: {source_index}")
        if not relation_id or relation_id in relation_ids:
            raise ValueError(f"Missing or duplicate relation_id: {relation_id!r}")
        relation_ids.add(relation_id)

    return {
        "expected_source_rows": expected_count,
        "caption_level_llm_calls": calls,
        "missing_hsg_rows": missing_hsg,
        "raw_audit_rows": len(audit_rows),
        "relation_rows": len(relation_rows),
        "elapsed_seconds": elapsed,
    }


def extractor_command(
    args: argparse.Namespace,
    extractor: Path,
    manifest: Path,
    hsg: Path,
    paths: Mapping[str, Path],
    caption_prefix: str,
    relation_prefix: str,
    shard_id: int,
    num_shards: int,
) -> List[str]:
    command = [
        args.python_bin, str(extractor),
        "--manifest_jsonl", str(manifest),
        "--gpt_txt", str(hsg),
        "--output_jsonl", str(paths["relations"]),
        "--raw_audit_jsonl", str(paths["audit"]),
        "--summary_json", str(paths["summary"]),
        "--caption_id_prefix", caption_prefix,
        "--relation_id_prefix", relation_prefix,
        "--model_name", args.model_name,
        "--torch_dtype", args.torch_dtype,
        "--device_map", args.device_map,
        "--attn_implementation", args.attn_implementation,
        "--max_new_tokens", str(args.max_new_tokens),
        "--temperature", str(args.temperature),
        "--limit_source_rows", str(args.limit_source_rows),
        "--num_shards", str(num_shards),
        "--shard_id", str(shard_id),
        "--max_relations_per_caption", str(args.max_relations_per_caption),
        "--min_confidence", str(args.min_confidence),
        "--rtpt_initials", args.rtpt_initials,
    ]
    if args.trust_remote_code:
        command.append("--trust_remote_code")
    if not args.qwen_thinking:
        command.append("--qwen_no_thinking")
    return command


def stage_summary(
    path: Path,
    status: str,
    started_at: str,
    perf_started: float,
    signature: Mapping[str, Any],
    coverage: Mapping[str, Any],
    completed: Set[int],
    pending: Sequence[int],
    running: Mapping[int, Mapping[str, Any]],
) -> None:
    atomic_json(path, {
        "stage": "03_parallel_relation_extraction",
        "status": status,
        "started_at": started_at,
        "updated_at": utc_now(),
        "elapsed_seconds": round(time.perf_counter() - perf_started, 3),
        "signature_sha256": sha256_json(signature),
        "signature": dict(signature),
        "hsg_coverage": dict(coverage),
        "progress": {
            "completed_shards": len(completed),
            "max_shards": signature["num_shards"],
            "completed_shard_ids": sorted(completed),
            "pending_shard_ids": list(pending),
            "running": {
                str(shard_id): {
                    "gpu": info["gpu"], "pid": info["pid"], "log": info["log"]
                }
                for shard_id, info in running.items()
            },
        },
    })


def main() -> None:
    parser = argparse.ArgumentParser(description="Dynamic sharded caption-level relation extraction")
    parser.add_argument("--dataset_id", required=True)
    parser.add_argument("--manifest_jsonl", required=True)
    parser.add_argument("--gpt_txt", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument(
        "--extractor_script",
        default=str(
            Path(__file__).resolve().parent
            / "relcf_50_extract_standard_benchmark_relations_llm_captionlevel_v7_parallel_safe.py"
        ),
    )
    parser.add_argument("--python_bin", default=sys.executable)
    parser.add_argument("--caption_id_prefix", default="")
    parser.add_argument("--relation_id_prefix", default="")
    parser.add_argument("--model_name", default="Qwen/Qwen3-8B")
    parser.add_argument("--torch_dtype", default="float16")
    parser.add_argument("--device_map", default="auto")
    parser.add_argument("--attn_implementation", default="eager")
    parser.add_argument("--trust_remote_code", action="store_true")
    parser.add_argument("--qwen_thinking", action="store_true")
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--limit_source_rows", type=int, default=0)
    parser.add_argument("--num_shards", type=int, default=0)
    parser.add_argument("--max_relations_per_caption", type=int, default=0)
    parser.add_argument("--min_confidence", type=float, default=0.30)
    parser.add_argument("--rtpt_initials", default="AH")

    parser.add_argument("--gpu_groups", default="auto")
    parser.add_argument("--gpus_per_worker", type=int, default=1)
    parser.add_argument("--min_free_memory_mib", type=int, default=22000)
    parser.add_argument("--min_free_memory_fraction", type=float, default=0.65)
    parser.add_argument("--max_gpu_utilization", type=int, default=10)
    parser.add_argument("--max_workers", type=int, default=0)
    parser.add_argument("--exclude_gpus", default="")
    parser.add_argument("--wait_for_gpus_seconds", type=int, default=0)
    parser.add_argument("--gpu_poll_seconds", type=int, default=30)
    parser.add_argument("--max_retries", type=int, default=1)

    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--validate_only", action="store_true")
    parser.add_argument("--print_gpu_plan_only", action="store_true")
    args = parser.parse_args()

    if args.gpus_per_worker != 1:
        raise ValueError("Caption-level Qwen3-8B relation extraction uses exactly one GPU per worker")
    if args.limit_source_rows < 0 or args.num_shards < 0 or args.max_retries < 0:
        raise ValueError("Limits, shard count, and retry count must be non-negative")

    manifest = Path(args.manifest_jsonl).resolve()
    hsg = Path(args.gpt_txt).resolve()
    extractor = Path(args.extractor_script).resolve()
    output_dir = Path(args.output_dir).resolve()
    shard_dir = output_dir / "shards"
    run_config_path = output_dir / "run_config.json"
    stage_summary_path = output_dir / "stage_summary.json"
    for path in (manifest, hsg, extractor):
        if not path.is_file():
            raise FileNotFoundError(path)

    output_dir.mkdir(parents=True, exist_ok=True)
    if args.force:
        shutil.rmtree(shard_dir, ignore_errors=True)
        for path in (run_config_path, stage_summary_path, output_dir / "gpu_plan.json"):
            path.unlink(missing_ok=True)
    shard_dir.mkdir(parents=True, exist_ok=True)

    rows = load_manifest(manifest, args.limit_source_rows)
    coverage = hsg_coverage(rows, hsg)
    groups = resolve_groups(args, output_dir)
    if any("," in group for group in groups):
        raise ValueError("Each relation-extraction worker must receive exactly one GPU")
    if args.print_gpu_plan_only:
        return

    existing_config = read_json(run_config_path) if run_config_path.is_file() else None
    if existing_config and not args.force:
        num_shards = int(existing_config["signature"]["num_shards"])
        if args.num_shards > 0 and args.num_shards != num_shards:
            raise RuntimeError(f"Existing run is locked to {num_shards} shards; use --force to change it")
    else:
        num_shards = args.num_shards or min(len(groups), len(rows))
    if not 1 <= num_shards <= len(rows):
        raise ValueError("num_shards must satisfy 1 <= num_shards <= active manifest rows")

    dataset = safe_name(args.dataset_id)
    caption_prefix = args.caption_id_prefix or dataset
    relation_prefix = args.relation_id_prefix or f"{dataset}_rel_"
    signature = {
        "dataset_id": args.dataset_id,
        "manifest_jsonl": str(manifest),
        "manifest_sha256": sha256_file(manifest),
        "gpt_txt": str(hsg),
        "gpt_txt_sha256": sha256_file(hsg),
        "extractor_script": str(extractor),
        "extractor_sha256": sha256_file(extractor),
        "caption_id_prefix": caption_prefix,
        "relation_id_prefix": relation_prefix,
        "model_name": args.model_name,
        "torch_dtype": args.torch_dtype,
        "device_map": args.device_map,
        "attn_implementation": args.attn_implementation,
        "qwen_no_thinking": not args.qwen_thinking,
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "limit_source_rows": args.limit_source_rows,
        "num_shards": num_shards,
        "max_relations_per_caption": args.max_relations_per_caption,
        "min_confidence": args.min_confidence,
        "rtpt_initials": args.rtpt_initials,
    }
    signature_hash = sha256_json(signature)
    provenance = {
        "scheduler_source": {
            "path": "external:relcf_82_run_qwen_verifier_sharded.py",
            "sha256": "fd58b95ce4668933c770fa0e989cbf40deef02b1a6c1c14dfd9cd9a7d07a5124",
        },
        "extractor_command_reference": {
            "path": "src/pipeline/01_relation_extraction/run_relation_extraction_sharded_from_flickr_base.sh",
            "sha256": "009ec3f0d4a708324c0b920ec19049232683c1cfd24ec091c5620ba8e44342b5",
        },
        "queue_reference": {
            "path": "external:run_bothdatasets_qwen3vl32b_verifier_autoscheduler_v1.sh",
            "sha256": "e0ae2a7434bb0a5fa80ac3d3b1158186920ceddb302e669413f427bf18c37a27",
        },
    }

    if existing_config and not args.force:
        if existing_config.get("signature_sha256") != signature_hash:
            raise RuntimeError("Existing run configuration differs from current inputs/settings; use --force")
    else:
        atomic_json(run_config_path, {
            "created_at": utc_now(),
            "signature_sha256": signature_hash,
            "signature": signature,
            "provenance": provenance,
        })

    completed: Set[int] = set()
    pending: List[int] = []
    for shard_id in range(num_shards):
        paths = shard_paths(shard_dir, dataset, shard_id, num_shards)
        exists = any(paths[key].exists() for key in ("relations", "audit", "summary", "launcher"))
        if args.resume:
            try:
                validate_shard(paths, signature_hash, len(rows), shard_id, num_shards, True)
                completed.add(shard_id)
            except Exception:
                if exists:
                    clean_shard(paths)
                pending.append(shard_id)
        else:
            if exists:
                raise RuntimeError(f"Shard {shard_id} already exists; use --resume or --force")
            pending.append(shard_id)

    started_at = utc_now()
    perf_started = time.perf_counter()
    if args.validate_only:
        if pending:
            raise RuntimeError(f"Incomplete shards: {pending}")
        stage_summary(stage_summary_path, "validated_complete", started_at, perf_started, signature, coverage, completed, [], {})
        print(f"All {num_shards} shards validated")
        return

    if args.dry_run:
        print(json.dumps({
            "dataset": args.dataset_id,
            "active_rows": len(rows),
            "num_shards": num_shards,
            "eligible_gpu_groups": groups,
            "hsg_coverage": coverage,
            "pending_shards": pending,
        }, indent=2, ensure_ascii=False))
        for offset, shard_id in enumerate(pending):
            paths = shard_paths(shard_dir, dataset, shard_id, num_shards)
            command = extractor_command(args, extractor, manifest, hsg, paths, caption_prefix, relation_prefix, shard_id, num_shards)
            print(
                f"shard={shard_id} expected_rows={len(expected_indices(len(rows), shard_id, num_shards))} "
                f"planned_gpu={groups[offset % len(groups)]}\n  " + " ".join(command)
            )
        print("DRY RUN PASSED")
        return

    tracker: Optional[RTPT] = None
    if pending:
        tracker = RTPT(
            name_initials=args.rtpt_initials,
            experiment_name=f"REL_{dataset[:18]}_shards",
            max_iterations=max(1, len(pending)),
        )
        tracker.start()

    attempts = {shard_id: 0 for shard_id in range(num_shards)}
    running: Dict[int, Dict[str, Any]] = {}
    interrupted = False

    def stop_all() -> None:
        nonlocal interrupted
        interrupted = True
        for info in running.values():
            if info["process"].poll() is None:
                try:
                    os.killpg(info["process"].pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass

    previous_sigint = signal.signal(signal.SIGINT, lambda *_: stop_all())
    previous_sigterm = signal.signal(signal.SIGTERM, lambda *_: stop_all())

    try:
        while pending or running:
            for shard_id in list(running):
                info = running[shard_id]
                return_code = info["process"].poll()
                if return_code is None:
                    continue
                info["log_handle"].close()
                paths = info["paths"]
                sidecar = info["sidecar"]
                sidecar.update({
                    "return_code": return_code,
                    "completed_at": utc_now(),
                    "elapsed_seconds": round(time.perf_counter() - info["started_perf"], 3),
                    "status": "process_finished" if return_code == 0 else "failed",
                })
                atomic_json(paths["launcher"], sidecar)

                validation: Optional[Dict[str, Any]] = None
                validation_error = ""
                if return_code == 0:
                    try:
                        validation = validate_shard(paths, signature_hash, len(rows), shard_id, num_shards, False)
                    except Exception as exc:
                        validation_error = f"{type(exc).__name__}: {exc}"

                if validation is not None:
                    sidecar["status"] = "validated_complete"
                    sidecar["validation"] = validation
                    atomic_json(paths["launcher"], sidecar)
                    completed.add(shard_id)
                    if tracker is not None:
                        tracker.step(subtitle=f"shard {shard_id} done {len(completed)}/{num_shards}")
                    print(
                        f"DONE shard={shard_id} gpu={info['gpu']} "
                        f"relations={validation['relation_rows']} elapsed={validation['elapsed_seconds']}s",
                        flush=True,
                    )
                else:
                    reason = validation_error or f"return_code={return_code}"
                    print(f"FAILED shard={shard_id} gpu={info['gpu']} reason={reason}", file=sys.stderr)
                    if attempts[shard_id] <= args.max_retries:
                        clean_shard(paths)
                        pending.append(shard_id)
                    else:
                        raise RuntimeError(f"Shard {shard_id} failed; inspect {paths['log']}")
                del running[shard_id]

            if interrupted:
                raise KeyboardInterrupt

            busy = {str(info["gpu"]) for info in running.values()}
            available = [gpu for gpu in groups if gpu not in busy]
            while pending and available:
                shard_id = pending.pop(0)
                gpu = available.pop(0)
                paths = shard_paths(shard_dir, dataset, shard_id, num_shards)
                command = extractor_command(args, extractor, manifest, hsg, paths, caption_prefix, relation_prefix, shard_id, num_shards)
                log_handle = paths["log"].open("a", encoding="utf-8")
                attempts[shard_id] += 1
                sidecar = {
                    "status": "running",
                    "signature_sha256": signature_hash,
                    "signature": signature,
                    "shard_id": shard_id,
                    "num_shards": num_shards,
                    "gpu": int(gpu),
                    "attempt": attempts[shard_id],
                    "started_at": utc_now(),
                    "command": command,
                }
                atomic_json(paths["launcher"], sidecar)
                environment = os.environ.copy()
                environment["CUDA_VISIBLE_DEVICES"] = gpu
                environment.setdefault("TOKENIZERS_PARALLELISM", "false")
                environment.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
                process = subprocess.Popen(
                    command,
                    stdout=log_handle,
                    stderr=subprocess.STDOUT,
                    env=environment,
                    start_new_session=True,
                )
                running[shard_id] = {
                    "process": process,
                    "log_handle": log_handle,
                    "paths": paths,
                    "sidecar": sidecar,
                    "started_perf": time.perf_counter(),
                    "gpu": int(gpu),
                    "pid": process.pid,
                    "log": str(paths["log"]),
                }
                print(
                    f"START shard={shard_id} gpu={gpu} pid={process.pid} "
                    f"expected_rows={len(expected_indices(len(rows), shard_id, num_shards))}",
                    flush=True,
                )

            stage_summary(stage_summary_path, "running", started_at, perf_started, signature, coverage, completed, pending, running)
            if pending or running:
                time.sleep(min(5, max(1, args.gpu_poll_seconds)))

    except KeyboardInterrupt:
        stop_all()
        for info in running.values():
            try:
                info["process"].wait(timeout=20)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(info["process"].pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            info["log_handle"].close()
            sidecar = info["sidecar"]
            sidecar["status"] = "interrupted"
            sidecar["completed_at"] = utc_now()
            atomic_json(info["paths"]["launcher"], sidecar)
        stage_summary(stage_summary_path, "interrupted", started_at, perf_started, signature, coverage, completed, pending, {})
        raise SystemExit("Interrupted. Completed shards are preserved; incomplete shards rerun with --resume.")
    finally:
        signal.signal(signal.SIGINT, previous_sigint)
        signal.signal(signal.SIGTERM, previous_sigterm)

    if len(completed) != num_shards:
        raise RuntimeError(f"Only {len(completed)}/{num_shards} shards completed")
    stage_summary(stage_summary_path, "validated_complete", started_at, perf_started, signature, coverage, completed, [], {})
    print(f"ALL {num_shards} RELATION-EXTRACTION SHARDS VALIDATED")
    print("Step 4 must merge these files; this launcher intentionally does not merge them.")


if __name__ == "__main__":
    main()
