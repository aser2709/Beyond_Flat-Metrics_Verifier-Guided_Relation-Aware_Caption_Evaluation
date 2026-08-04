#!/usr/bin/env python3
"""
Dynamically launch shard-safe textual-HSG generation across free GPUs.

The launcher:

1. Reads a standard JSONL manifest.
2. Deduplicates captions exactly as the HSG generator does.
3. Locks a stable shard count for the dataset run.
4. Queries nvidia-smi repeatedly.
5. Uses only GPUs satisfying the configured:
   - free-memory threshold,
   - utilization threshold,
   - active-process policy.
6. Assigns pending shards dynamically to GPUs as they become free.
7. Resumes compatible partial shards.
8. Skips only fully validated shards.
9. Merges and validates all shard outputs.
10. Writes a reproducible stage summary.

No Slurm installation is required.
"""

from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import time
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

try:
    from rtpt.rtpt import RTPT
except ImportError as exc:
    raise ImportError(
        "RTPT is required for pipeline timing. "
        "Install it with: python -m pip install rtpt==0.0.4"
    ) from exc


DEFAULT_GENERATOR = str(
    Path(__file__).resolve().with_name(
        "generate_text_hsg_qwen.py"
    )
)


LOCKED_PIPELINE_MODE = (
    "author_additive_v1_single_pass_nonthinking"
)
LOCKED_PROMPT_VERSION = (
    "hifi_paper_style_v1_plus_author_alignment_v1"
)
LOCKED_MODEL_NAME = "Qwen/Qwen3-32B"
LOCKED_MAX_NEW_TOKENS = 512
LOCKED_TEMPERATURE = 0.0
LOCKED_TOP_P = 0.9
LOCKED_SEED = 1234
LOCKED_NORMALIZER_MODE = "off"
LOCKED_NORMALIZER_MAX_NEW_TOKENS_SIGNATURE = 0
LOCKED_NORMALIZER_MAX_NEW_TOKENS_CLI = 1
LOCKED_NORMALIZER_REPAIR_ENABLED = False
LOCKED_FALLBACK_ON_ERROR = False
LOCKED_TORCH_DTYPE = "bfloat16"
LOCKED_DEVICE_MAP = "auto"
LOCKED_GPU_GROUP_CONTRACT_VERSION = "stage00_grouped_4gpu_v1"
LOCKED_GPUS_PER_WORKER = 4
LOCKED_MAX_WORKERS = 4
LOCKED_GPU_GROUPS_POLICY = "auto"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def normalize_text(value: Any) -> str:
    return " ".join(str(value).split())


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")

    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(
            value,
            handle,
            ensure_ascii=False,
            indent=2,
        )
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())

    os.replace(temporary, path)


def atomic_write_jsonl(
    path: Path,
    rows: Iterable[Mapping[str, Any]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")

    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(
                json.dumps(row, ensure_ascii=False) + "\n"
            )

        handle.flush()
        os.fsync(handle.fileno())

    os.replace(temporary, path)


def count_jsonl(path: Path) -> int:
    if not path.is_file():
        return -1

    count = 0

    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue

            try:
                json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSONL in {path}, line "
                    f"{line_number}: {exc}"
                ) from exc

            count += 1

    return count


def parse_gpu_set(value: str) -> Optional[Set[int]]:
    value = value.strip()

    if not value:
        return None

    output: Set[int] = set()

    for part in value.split(","):
        part = part.strip()

        if not part:
            continue

        try:
            index = int(part)
        except ValueError as exc:
            raise ValueError(
                f"Invalid GPU index: {part!r}"
            ) from exc

        if index < 0:
            raise ValueError(
                f"GPU index cannot be negative: {index}"
            )

        output.add(index)

    return output


def parse_explicit_gpu_groups(value: str) -> List[Tuple[int, ...]]:
    groups: List[Tuple[int, ...]] = []

    for group_text in value.split(";"):
        group_text = group_text.strip()
        if not group_text:
            continue

        members = tuple(
            int(part.strip())
            for part in group_text.split(",")
            if part.strip()
        )

        if not members:
            continue
        if any(index < 0 for index in members):
            raise ValueError("GPU indices cannot be negative")
        if len(set(members)) != len(members):
            raise ValueError(
                f"Duplicate GPU inside group: {group_text!r}"
            )

        groups.append(members)

    if not groups:
        raise ValueError("No GPU groups were parsed")

    flattened = [index for group in groups for index in group]
    if len(set(flattened)) != len(flattened):
        raise ValueError(
            "A physical GPU cannot belong to more than one worker group"
        )

    return groups


def resolve_gpu_groups(
    *,
    policy: str,
    allowed_indices: Sequence[int],
    gpus_per_worker: int,
    max_workers: int,
) -> List[Tuple[int, ...]]:
    if gpus_per_worker < 1:
        raise ValueError("gpus_per_worker must be at least 1")
    if max_workers < 1:
        raise ValueError("max_workers must be at least 1")

    allowed = tuple(sorted(set(int(index) for index in allowed_indices)))
    if not allowed:
        raise ValueError("No allowed GPUs are available")

    if policy.strip().lower() == "auto":
        if len(allowed) % gpus_per_worker != 0:
            raise ValueError(
                "Auto GPU grouping requires complete groups: "
                f"allowed={list(allowed)}, "
                f"gpus_per_worker={gpus_per_worker}"
            )

        groups = [
            tuple(allowed[offset:offset + gpus_per_worker])
            for offset in range(0, len(allowed), gpus_per_worker)
        ]
    else:
        groups = parse_explicit_gpu_groups(policy)

        allowed_set = set(allowed)
        for group in groups:
            if len(group) != gpus_per_worker:
                raise ValueError(
                    "Incomplete GPU group rejected: "
                    f"group={list(group)}, "
                    f"expected_size={gpus_per_worker}"
                )
            unknown = sorted(set(group) - allowed_set)
            if unknown:
                raise ValueError(
                    f"GPU group contains disallowed indices: {unknown}"
                )

    groups = groups[:max_workers]
    if not groups:
        raise ValueError("No complete GPU worker groups remain")

    flattened = [index for group in groups for index in group]
    if len(set(flattened)) != len(flattened):
        raise ValueError(
            "Resolved worker groups contain duplicate physical GPUs"
        )

    return groups


def extract_prompt_sha256(generator_path: Path) -> str:
    import ast

    tree = ast.parse(
        generator_path.read_text(encoding="utf-8"),
        filename=str(generator_path),
    )

    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        if any(
            isinstance(target, ast.Name)
            and target.id == "PAPER_PROMPT_TEMPLATE"
            for target in node.targets
        ):
            prompt = ast.literal_eval(node.value)
            if not isinstance(prompt, str):
                raise TypeError("PAPER_PROMPT_TEMPLATE is not a string")
            return hashlib.sha256(prompt.encode("utf-8")).hexdigest()

    raise ValueError("PAPER_PROMPT_TEMPLATE was not found")


def run_capture(
    command: Sequence[str],
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        list(command),
        check=check,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


def query_gpu_inventory() -> List[Dict[str, Any]]:
    command = [
        "nvidia-smi",
        "--query-gpu="
        "index,uuid,name,memory.total,memory.used,"
        "memory.free,utilization.gpu,compute_mode",
        "--format=csv,noheader,nounits",
    ]

    completed = run_capture(command)

    rows: List[Dict[str, Any]] = []

    for parsed in csv.reader(completed.stdout.splitlines()):
        if not parsed:
            continue

        if len(parsed) != 8:
            raise RuntimeError(
                "Unexpected nvidia-smi GPU row:\n"
                + ",".join(parsed)
            )

        rows.append(
            {
                "index": int(parsed[0].strip()),
                "uuid": parsed[1].strip(),
                "name": parsed[2].strip(),
                "memory_total_mib": int(parsed[3].strip()),
                "memory_used_mib": int(parsed[4].strip()),
                "memory_free_mib": int(parsed[5].strip()),
                "utilization_percent": int(
                    parsed[6].strip()
                ),
                "compute_mode": parsed[7].strip(),
            }
        )

    if not rows:
        raise RuntimeError(
            "nvidia-smi returned no GPUs"
        )

    return sorted(
        rows,
        key=lambda row: row["index"],
    )


def query_active_gpu_processes() -> Dict[str, List[Dict[str, Any]]]:
    command = [
        "nvidia-smi",
        "--query-compute-apps="
        "gpu_uuid,pid,process_name,used_gpu_memory",
        "--format=csv,noheader,nounits",
    ]

    completed = run_capture(
        command,
        check=False,
    )

    active: Dict[str, List[Dict[str, Any]]] = {}

    if completed.returncode != 0:
        return active

    for parsed in csv.reader(completed.stdout.splitlines()):
        if not parsed:
            continue

        if len(parsed) < 4:
            continue

        gpu_uuid = parsed[0].strip()

        process = {
            "pid": parsed[1].strip(),
            "process_name": parsed[2].strip(),
            "used_gpu_memory_mib": parsed[3].strip(),
        }

        active.setdefault(gpu_uuid, []).append(process)

    return active


def select_allowed_gpu_pool(
    inventory: List[Dict[str, Any]],
    include_gpus: Optional[Set[int]],
    exclude_gpus: Optional[Set[int]],
    max_gpus: int,
) -> List[Dict[str, Any]]:
    pool = []

    for gpu in inventory:
        index = gpu["index"]

        if (
            include_gpus is not None
            and index not in include_gpus
        ):
            continue

        if (
            exclude_gpus is not None
            and index in exclude_gpus
        ):
            continue

        pool.append(gpu)

    if max_gpus > 0:
        pool = pool[:max_gpus]

    if not pool:
        raise RuntimeError(
            "No GPUs remain after applying the GPU filters"
        )

    return pool


def select_free_gpu_groups(
    *,
    resolved_groups: Sequence[Tuple[int, ...]],
    running_groups: Set[Tuple[int, ...]],
    min_free_mib: int,
    max_utilization: int,
    allow_active_processes: bool,
) -> List[Dict[str, Any]]:
    inventory = {
        row["index"]: row
        for row in query_gpu_inventory()
    }
    active = query_active_gpu_processes()

    free_groups: List[Dict[str, Any]] = []

    for group in resolved_groups:
        group_tuple = tuple(group)
        if group_tuple in running_groups:
            continue

        members: List[Dict[str, Any]] = []
        rejected = False

        for index in group_tuple:
            gpu = inventory.get(index)
            if gpu is None:
                rejected = True
                break
            if gpu["memory_free_mib"] < min_free_mib:
                rejected = True
                break
            if gpu["utilization_percent"] > max_utilization:
                rejected = True
                break
            processes = active.get(gpu["uuid"], [])
            if not allow_active_processes and processes:
                rejected = True
                break

            member = dict(gpu)
            member["active_processes"] = processes
            members.append(member)

        if rejected:
            continue

        free_groups.append(
            {
                "gpu_indices": list(group_tuple),
                "gpu_group": group_tuple,
                "members": members,
                "minimum_free_mib": min(
                    member["memory_free_mib"]
                    for member in members
                ),
                "maximum_utilization_percent": max(
                    member["utilization_percent"]
                    for member in members
                ),
            }
        )

    # Preserve the resolved group order for deterministic shard assignment.
    return free_groups

def schedule_pending_shards(
    pending_shards: Sequence[int],
    free_gpu_groups: Sequence[Mapping[str, Any]],
    available_worker_slots: int,
) -> List[Tuple[int, Mapping[str, Any]]]:
    if available_worker_slots < 0:
        raise ValueError(
            "available_worker_slots cannot be negative"
        )

    count = min(
        len(pending_shards),
        len(free_gpu_groups),
        available_worker_slots,
    )

    return [
        (pending_shards[index], free_gpu_groups[index])
        for index in range(count)
    ]


def load_manifest_unique_captions(
    manifest_path: Path,
    limit_source_rows: int,
) -> Tuple[List[Dict[str, Any]], int]:
    manifest_rows: List[Dict[str, Any]] = []

    with manifest_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue

            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid manifest JSON line "
                    f"{line_number}: {exc}"
                ) from exc

            if not isinstance(row, dict):
                raise ValueError(
                    f"Manifest line {line_number} "
                    "is not an object"
                )

            if "caption" not in row:
                raise KeyError(
                    f"Manifest line {line_number} "
                    "has no caption"
                )

            caption = normalize_text(row["caption"])

            if not caption:
                raise ValueError(
                    f"Manifest line {line_number} "
                    "has an empty caption"
                )

            manifest_rows.append(row)

            if (
                limit_source_rows > 0
                and len(manifest_rows)
                >= limit_source_rows
            ):
                break

    if not manifest_rows:
        raise ValueError(
            f"Manifest has no rows: {manifest_path}"
        )

    unique_by_caption: "OrderedDict[str, Dict[str, Any]]" = (
        OrderedDict()
    )

    for source_index, row in enumerate(manifest_rows):
        caption = normalize_text(row["caption"])

        if caption not in unique_by_caption:
            unique_by_caption[caption] = {
                "unique_caption_index": len(
                    unique_by_caption
                ),
                "caption": caption,
                "source_indices": [],
                "source_keys": [],
            }

        item = unique_by_caption[caption]
        item["source_indices"].append(source_index)
        item["source_keys"].append(
            str(row.get("source_key", source_index))
        )

    return list(unique_by_caption.values()), len(manifest_rows)


def shard_paths(
    shard_root: Path,
    shard_id: int,
    num_shards: int,
) -> Dict[str, Path]:
    width = max(
        3,
        len(str(max(0, num_shards - 1))),
    )

    stem = f"hsg_shard{shard_id:0{width}d}"

    return {
        "output": shard_root / f"{stem}.jsonl",
        "audit": shard_root / f"{stem}.raw_audit.jsonl",
        "failure": shard_root / f"{stem}.failures.jsonl",
        "summary": shard_root / f"{stem}.summary.json",
        "log": shard_root / f"{stem}.log",
    }


def expected_shard_count(
    unique_caption_count: int,
    shard_id: int,
    num_shards: int,
) -> int:
    return sum(
        1
        for unique_index in range(unique_caption_count)
        if unique_index % num_shards == shard_id
    )


def expected_signature_data(
    args: argparse.Namespace,
    manifest_path: Path,
    manifest_sha256: str,
    shard_id: int,
    num_shards: int,
) -> Dict[str, Any]:
    return {
        "pipeline_mode": LOCKED_PIPELINE_MODE,
        "prompt_version": LOCKED_PROMPT_VERSION,
        "manifest_jsonl": str(manifest_path.resolve()),
        "manifest_sha256": manifest_sha256,
        "model_name": LOCKED_MODEL_NAME,
        "torch_dtype": args.torch_dtype,
        "device_map": args.device_map,
        "attn_implementation": args.attn_implementation,
        "trust_remote_code": bool(
            args.trust_remote_code
        ),
        "qwen_no_thinking": True,
        "max_new_tokens": LOCKED_MAX_NEW_TOKENS,
        "temperature": LOCKED_TEMPERATURE,
        "top_p": LOCKED_TOP_P,
        "seed": LOCKED_SEED,
        "normalizer_repair_enabled": (
            LOCKED_NORMALIZER_REPAIR_ENABLED
        ),
        "limit_source_rows": args.limit_source_rows,
        "num_shards": num_shards,
        "shard_id": shard_id,
        "fallback_on_error": LOCKED_FALLBACK_ON_ERROR,
        "normalizer_mode": LOCKED_NORMALIZER_MODE,
        "normalizer_max_new_tokens": (
            LOCKED_NORMALIZER_MAX_NEW_TOKENS_SIGNATURE
        ),
        "launcher_gpu_contract_version": (
            LOCKED_GPU_GROUP_CONTRACT_VERSION
        ),
        "launcher_gpu_group_policy": args.gpu_groups,
        "launcher_gpus_per_worker": args.gpus_per_worker,
        "launcher_max_workers": args.max_workers,
        "launcher_resolved_gpu_groups": [
            list(group) for group in args.resolved_gpu_groups
        ],
        "launcher_generator_sha256": args.generator_sha256,
        "launcher_sharder_sha256": args.sharder_sha256,
        "launcher_prompt_sha256": args.prompt_sha256,
    }


def load_json_object(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)

    if not isinstance(value, dict):
        raise ValueError(
            f"Expected JSON object in {path}"
        )

    return value


def classify_shard(
    paths: Mapping[str, Path],
    expected_rows: int,
    expected_signature: Mapping[str, Any],
) -> Tuple[str, str]:
    data_paths = [
        paths["output"],
        paths["audit"],
        paths["failure"],
        paths["summary"],
    ]

    existing = [
        path
        for path in data_paths
        if path.exists()
    ]

    if not existing:
        return "missing", "no shard outputs exist"

    if not paths["summary"].is_file():
        return (
            "invalid",
            "some outputs exist but summary is missing",
        )

    try:
        summary = load_json_object(paths["summary"])
    except Exception as exc:
        return (
            "invalid",
            f"summary cannot be read: {exc}",
        )

    actual_signature = summary.get(
        "signature_data"
    )

    if actual_signature != dict(expected_signature):
        return (
            "invalid",
            "saved configuration does not match "
            "the current launcher configuration",
        )

    for path in [
        paths["output"],
        paths["audit"],
        paths["failure"],
    ]:
        if not path.is_file():
            return (
                "partial",
                f"missing output file: {path.name}",
            )

    try:
        output_rows = count_jsonl(paths["output"])
        audit_rows = count_jsonl(paths["audit"])
        failure_rows = count_jsonl(paths["failure"])
    except Exception as exc:
        return (
            "invalid",
            f"JSONL validation failed: {exc}",
        )

    counts = summary.get("counts", {})

    if summary.get("status") == "complete":
        if output_rows != expected_rows:
            return (
                "invalid",
                f"complete shard output rows={output_rows}, "
                f"expected={expected_rows}",
            )

        if audit_rows != expected_rows:
            return (
                "invalid",
                f"complete shard audit rows={audit_rows}, "
                f"expected={expected_rows}",
            )

        if failure_rows != 0:
            return (
                "invalid",
                f"complete shard has "
                f"{failure_rows} failure rows",
            )

        if counts.get("completed_outputs") != expected_rows:
            return (
                "invalid",
                "summary completed_outputs does not "
                "match expected rows",
            )

        if counts.get("remaining_without_output") != 0:
            return (
                "invalid",
                "summary says outputs remain",
            )

        if counts.get("current_failures") != 0:
            return (
                "invalid",
                "summary says failures remain",
            )

        return "complete", "validated complete shard"

    return (
        "partial",
        f"saved status={summary.get('status')!r}, "
        f"output_rows={output_rows}, "
        f"expected={expected_rows}",
    )


def remove_shard_outputs(paths: Mapping[str, Path]) -> None:
    for key in [
        "output",
        "audit",
        "failure",
        "summary",
        "log",
    ]:
        paths[key].unlink(missing_ok=True)


def build_generator_command(
    args: argparse.Namespace,
    manifest_path: Path,
    generator_path: Path,
    paths: Mapping[str, Path],
    shard_id: int,
    num_shards: int,
    resume: bool,
) -> List[str]:
    command = [
        args.python_bin,
        str(generator_path),
        "--manifest_jsonl",
        str(manifest_path),
        "--output_jsonl",
        str(paths["output"]),
        "--raw_audit_jsonl",
        str(paths["audit"]),
        "--failure_jsonl",
        str(paths["failure"]),
        "--summary_json",
        str(paths["summary"]),
        "--model_name",
        args.model_name,
        "--torch_dtype",
        args.torch_dtype,
        "--device_map",
        args.device_map,
        "--attn_implementation",
        args.attn_implementation,
        "--max_new_tokens",
        str(args.max_new_tokens),
        "--temperature",
        str(args.temperature),
        "--top_p",
        str(args.top_p),
        "--normalizer_mode",
        args.normalizer_mode,
        "--normalizer_max_new_tokens",
        str(args.normalizer_max_new_tokens),
        "--limit_source_rows",
        str(args.limit_source_rows),
        "--num_shards",
        str(num_shards),
        "--shard_id",
        str(shard_id),
        "--flush_every",
        str(args.flush_every),
        "--rtpt_initials",
        args.rtpt_initials,
        "--launcher_gpu_contract_version",
        LOCKED_GPU_GROUP_CONTRACT_VERSION,
        "--launcher_gpu_group_policy",
        args.gpu_groups,
        "--launcher_gpus_per_worker",
        str(args.gpus_per_worker),
        "--launcher_max_workers",
        str(args.max_workers),
        "--launcher_resolved_gpu_groups_json",
        json.dumps([
            list(group) for group in args.resolved_gpu_groups
        ], separators=(",", ":")),
        "--launcher_generator_sha256",
        args.generator_sha256,
        "--launcher_sharder_sha256",
        args.sharder_sha256,
        "--launcher_prompt_sha256",
        args.prompt_sha256,
    ]

    if args.trust_remote_code:
        command.append("--trust_remote_code")

    if args.qwen_no_thinking:
        command.append("--qwen_no_thinking")

    if args.fallback_on_error:
        command.append("--fallback_on_error")

    if resume:
        command.append("--resume")

    return command


def read_compatibility_jsonl(
    path: Path,
) -> Dict[str, Tuple[str, Dict[str, Any]]]:
    output: Dict[str, Tuple[str, Dict[str, Any]]] = {}

    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue

            row = json.loads(line)

            if not isinstance(row, dict) or len(row) != 1:
                raise ValueError(
                    f"{path}: line {line_number} must "
                    "contain one caption-to-HSG mapping"
                )

            caption, hsg = next(iter(row.items()))
            normalized = normalize_text(caption)

            if not isinstance(hsg, dict) or not hsg:
                raise ValueError(
                    f"{path}: line {line_number} "
                    "contains an invalid HSG"
                )

            if normalized in output:
                previous_caption, previous_hsg = output[
                    normalized
                ]

                if previous_hsg != hsg:
                    raise ValueError(
                        "Conflicting HSG outputs for caption: "
                        f"{normalized!r}"
                    )

                continue

            output[normalized] = (caption, hsg)

    return output


def read_records_jsonl(
    path: Path,
) -> Dict[str, Dict[str, Any]]:
    output: Dict[str, Dict[str, Any]] = {}

    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue

            row = json.loads(line)

            if not isinstance(row, dict):
                raise ValueError(
                    f"{path}: line {line_number} "
                    "is not an object"
                )

            normalized = normalize_text(
                row.get(
                    "normalized_caption",
                    row.get("caption", ""),
                )
            )

            if not normalized:
                raise ValueError(
                    f"{path}: line {line_number} "
                    "has no caption"
                )

            output[normalized] = row

    return output


def merge_and_validate(
    args: argparse.Namespace,
    unique_tasks: List[Dict[str, Any]],
    manifest_path: Path,
    manifest_sha256: str,
    generator_path: Path,
    shard_root: Path,
    merged_root: Path,
    stage_summary_path: Path,
    num_shards: int,
    manifest_row_count: int,
    allowed_gpu_indices: List[int],
    completed_shards: Sequence[int],
    stage_started_at: str,
) -> Dict[str, Any]:
    merged_hsg: Dict[
        str,
        Tuple[str, Dict[str, Any]],
    ] = {}
    merged_audit: Dict[str, Dict[str, Any]] = {}
    merged_failures: Dict[str, Dict[str, Any]] = {}

    for shard_id in range(num_shards):
        paths = shard_paths(
            shard_root,
            shard_id,
            num_shards,
        )

        shard_hsg = read_compatibility_jsonl(
            paths["output"]
        )
        shard_audit = read_records_jsonl(
            paths["audit"]
        )
        shard_failures = read_records_jsonl(
            paths["failure"]
        )

        for normalized, value in shard_hsg.items():
            if normalized in merged_hsg:
                if merged_hsg[normalized][1] != value[1]:
                    raise RuntimeError(
                        "Conflicting duplicate HSG during "
                        f"merge: {normalized!r}"
                    )
            else:
                merged_hsg[normalized] = value

        for normalized, row in shard_audit.items():
            if normalized in merged_audit:
                raise RuntimeError(
                    "Duplicate audit record during merge: "
                    f"{normalized!r}"
                )

            merged_audit[normalized] = row

        for normalized, row in shard_failures.items():
            merged_failures[normalized] = row

    expected_order = [
        task["caption"]
        for task in unique_tasks
    ]

    expected_set = set(expected_order)
    actual_set = set(merged_hsg)

    missing = sorted(expected_set - actual_set)
    unexpected = sorted(actual_set - expected_set)

    if missing or unexpected:
        raise RuntimeError(
            "Merged HSG coverage validation failed.\n"
            f"missing={len(missing)}\n"
            f"unexpected={len(unexpected)}\n"
            f"first_missing={missing[:10]}\n"
            f"first_unexpected={unexpected[:10]}"
        )

    if merged_failures:
        raise RuntimeError(
            "Merged output still contains failure records: "
            f"{len(merged_failures)}"
        )

    if set(merged_audit) != expected_set:
        missing_audit = sorted(
            expected_set - set(merged_audit)
        )

        raise RuntimeError(
            "Merged audit coverage failed. "
            f"Missing audit records: "
            f"{len(missing_audit)}"
        )

    dataset_id = args.dataset_id

    merged_hsg_path = (
        merged_root
        / f"{dataset_id}_text_hsg.jsonl"
    )
    merged_audit_path = (
        merged_root
        / f"{dataset_id}_text_hsg.raw_audit.jsonl"
    )
    merged_failure_path = (
        merged_root
        / f"{dataset_id}_text_hsg.failures.jsonl"
    )

    atomic_write_jsonl(
        merged_hsg_path,
        (
            {
                merged_hsg[caption][0]:
                merged_hsg[caption][1]
            }
            for caption in expected_order
        ),
    )

    atomic_write_jsonl(
        merged_audit_path,
        (
            merged_audit[caption]
            for caption in expected_order
        ),
    )

    atomic_write_jsonl(
        merged_failure_path,
        [],
    )

    summary = {
        "stage": "00_text_hsg",
        "status": "complete",
        "dataset_id": dataset_id,
        "started_at": stage_started_at,
        "completed_at": utc_now(),
        "inputs": {
            "manifest_jsonl": str(manifest_path),
            "manifest_sha256": manifest_sha256,
            "generator": str(generator_path),
            "generator_sha256": sha256_file(
                generator_path
            ),
        },
        "outputs": {
            "merged_hsg_jsonl": str(
                merged_hsg_path
            ),
            "merged_raw_audit_jsonl": str(
                merged_audit_path
            ),
            "merged_failure_jsonl": str(
                merged_failure_path
            ),
            "stage_summary_json": str(
                stage_summary_path
            ),
        },
        "output_hashes": {
            "merged_hsg_sha256": sha256_file(
                merged_hsg_path
            ),
            "merged_raw_audit_sha256": sha256_file(
                merged_audit_path
            ),
            "merged_failure_sha256": sha256_file(
                merged_failure_path
            ),
        },
        "counts": {
            "manifest_rows_considered": (
                manifest_row_count
            ),
            "unique_captions": len(unique_tasks),
            "merged_hsg_rows": count_jsonl(
                merged_hsg_path
            ),
            "merged_audit_rows": count_jsonl(
                merged_audit_path
            ),
            "merged_failure_rows": count_jsonl(
                merged_failure_path
            ),
            "num_shards": num_shards,
            "completed_shards": len(
                completed_shards
            ),
        },
        "config": {
            "num_shards": num_shards,
            "model_name": args.model_name,
            "torch_dtype": args.torch_dtype,
            "device_map": args.device_map,
            "attn_implementation": (
                args.attn_implementation
            ),
            "trust_remote_code": bool(
                args.trust_remote_code
            ),
            "qwen_no_thinking": bool(
                args.qwen_no_thinking
            ),
            "max_new_tokens": args.max_new_tokens,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "limit_source_rows": (
                args.limit_source_rows
            ),
            "fallback_on_error": bool(
                args.fallback_on_error
            ),
            "allowed_gpu_indices": (
                allowed_gpu_indices
            ),
            "min_free_mib": args.min_free_mib,
            "max_utilization": (
                args.max_utilization
            ),
        },
    }

    atomic_write_json(
        stage_summary_path,
        summary,
    )

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Dynamically run textual-HSG generation "
            "on currently free GPUs"
        )
    )

    parser.add_argument(
        "--dataset-id",
        required=True,
    )
    parser.add_argument(
        "--manifest-jsonl",
        required=True,
    )
    parser.add_argument(
        "--output-dir",
        required=True,
    )
    parser.add_argument(
        "--generator",
        default=DEFAULT_GENERATOR,
    )
    parser.add_argument(
        "--python-bin",
        default=sys.executable,
    )

    parser.add_argument(
        "--model-name",
        default=LOCKED_MODEL_NAME,
    )
    parser.add_argument(
        "--torch-dtype",
        default=LOCKED_TORCH_DTYPE,
        choices=[
            "float16",
            "fp16",
            "bfloat16",
            "bf16",
            "float32",
            "fp32",
            "auto",
        ],
    )
    parser.add_argument(
        "--device-map",
        default=LOCKED_DEVICE_MAP,
    )
    parser.add_argument(
        "--attn-implementation",
        default="eager",
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
    )
    parser.add_argument(
        "--qwen-no-thinking",
        action="store_true",
    )

    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=512,
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=0.9,
    )
    parser.add_argument(
        "--normalizer-mode",
        choices=["off", "conditional", "always"],
        default=LOCKED_NORMALIZER_MODE,
    )
    parser.add_argument(
        "--normalizer-max-new-tokens",
        type=int,
        default=768,
    )
    parser.add_argument(
        "--flush-every",
        type=int,
        default=20,
    )
    parser.add_argument(
        "--limit-source-rows",
        type=int,
        default=0,
    )
    parser.add_argument(
        "--fallback-on-error",
        action="store_true",
    )
    parser.add_argument(
        "--rtpt-initials",
        default=os.environ.get("RTPT_INITIALS", "AH"),
        help="Initials shown by RTPT in the process title",
    )

    parser.add_argument(
        "--num-shards",
        type=int,
        default=0,
        help=(
            "0 selects one stable shard per allowed "
            "physical GPU on the first run. The count "
            "is then locked in the stage summary."
        ),
    )
    parser.add_argument(
        "--max-gpus",
        type=int,
        default=0,
        help="0 means all allowed physical GPUs",
    )
    parser.add_argument(
        "--include-gpus",
        default="",
        help="Optional comma-separated physical GPU IDs",
    )
    parser.add_argument(
        "--exclude-gpus",
        default="",
        help="Optional comma-separated physical GPU IDs",
    )
    parser.add_argument(
        "--gpu-groups",
        default=LOCKED_GPU_GROUPS_POLICY,
        help=(
            "auto or semicolon-separated groups such as "
            "0,1,2,3;4,5,6,7"
        ),
    )
    parser.add_argument(
        "--gpus-per-worker",
        type=int,
        default=LOCKED_GPUS_PER_WORKER,
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=LOCKED_MAX_WORKERS,
    )

    parser.add_argument(
        "--min-free-mib",
        type=int,
        default=20000,
    )
    parser.add_argument(
        "--max-utilization",
        type=int,
        default=10,
    )
    parser.add_argument(
        "--allow-active-processes",
        action="store_true",
    )
    parser.add_argument(
        "--poll-seconds",
        type=float,
        default=15.0,
    )
    parser.add_argument(
        "--no-wait",
        action="store_true",
        help=(
            "Exit if no suitable GPU is available "
            "instead of polling"
        ),
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=1,
        help=(
            "Number of additional resume attempts "
            "after a shard process fails"
        ),
    )

    parser.add_argument(
        "--force",
        action="store_true",
        help=(
            "Remove this stage's known shard, merged, "
            "log, and summary outputs before running"
        ),
    )
    parser.add_argument(
        "--force-invalid-shards",
        action="store_true",
        help=(
            "Delete only invalid shard outputs and "
            "regenerate those shards"
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
    )

    args = parser.parse_args()

    # Hard-lock the author-aligned Stage 00 model contract even when this
    # launcher is called directly rather than through the shell wrapper.
    args.model_name = LOCKED_MODEL_NAME
    args.torch_dtype = LOCKED_TORCH_DTYPE
    args.device_map = LOCKED_DEVICE_MAP
    args.qwen_no_thinking = True
    args.max_new_tokens = LOCKED_MAX_NEW_TOKENS
    args.temperature = LOCKED_TEMPERATURE
    args.top_p = LOCKED_TOP_P
    args.normalizer_mode = LOCKED_NORMALIZER_MODE
    args.normalizer_max_new_tokens = (
        LOCKED_NORMALIZER_MAX_NEW_TOKENS_CLI
    )
    args.fallback_on_error = LOCKED_FALLBACK_ON_ERROR

    if args.num_shards < 0:
        raise ValueError(
            "--num-shards cannot be negative"
        )

    if args.max_gpus < 0:
        raise ValueError(
            "--max-gpus cannot be negative"
        )

    if args.gpus_per_worker < 1:
        raise ValueError(
            "--gpus-per-worker must be at least 1"
        )

    if args.max_workers < 1:
        raise ValueError(
            "--max-workers must be at least 1"
        )

    if args.min_free_mib < 0:
        raise ValueError(
            "--min-free-mib cannot be negative"
        )

    if not 0 <= args.max_utilization <= 100:
        raise ValueError(
            "--max-utilization must be 0 to 100"
        )

    if args.poll_seconds <= 0:
        raise ValueError(
            "--poll-seconds must be positive"
        )

    if args.max_retries < 0:
        raise ValueError(
            "--max-retries cannot be negative"
        )

    manifest_path = Path(
        args.manifest_jsonl
    ).resolve()
    generator_path = Path(
        args.generator
    ).resolve()
    output_root = Path(
        args.output_dir
    ).resolve()

    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Manifest not found: {manifest_path}"
        )

    if not generator_path.is_file():
        raise FileNotFoundError(
            f"Generator not found: {generator_path}"
        )

    args.generator_sha256 = sha256_file(generator_path)
    args.sharder_sha256 = sha256_file(Path(__file__).resolve())
    args.prompt_sha256 = extract_prompt_sha256(generator_path)

    output_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    lock_path = output_root / ".launcher.lock"
    lock_handle = lock_path.open("a+")

    try:
        fcntl.flock(
            lock_handle.fileno(),
            fcntl.LOCK_EX | fcntl.LOCK_NB,
        )
    except BlockingIOError as exc:
        raise RuntimeError(
            "Another launcher is already using "
            f"this output directory: {output_root}"
        ) from exc

    shard_root = output_root / "shards"
    merged_root = output_root / "merged"
    stage_summary_path = (
        output_root / "stage_summary.json"
    )

    if args.force:
        shutil.rmtree(
            shard_root,
            ignore_errors=True,
        )
        shutil.rmtree(
            merged_root,
            ignore_errors=True,
        )
        stage_summary_path.unlink(
            missing_ok=True
        )

    shard_root.mkdir(
        parents=True,
        exist_ok=True,
    )
    merged_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    manifest_sha256 = sha256_file(
        manifest_path
    )

    unique_tasks, manifest_row_count = (
        load_manifest_unique_captions(
            manifest_path,
            args.limit_source_rows,
        )
    )

    inventory = query_gpu_inventory()

    include_gpus = parse_gpu_set(
        args.include_gpus
    )
    exclude_gpus = parse_gpu_set(
        args.exclude_gpus
    )

    allowed_pool = select_allowed_gpu_pool(
        inventory=inventory,
        include_gpus=include_gpus,
        exclude_gpus=exclude_gpus,
        max_gpus=args.max_gpus,
    )

    allowed_indices = [
        gpu["index"]
        for gpu in allowed_pool
    ]
    allowed_index_set = set(
        allowed_indices
    )

    resolved_gpu_groups = resolve_gpu_groups(
        policy=args.gpu_groups,
        allowed_indices=allowed_indices,
        gpus_per_worker=args.gpus_per_worker,
        max_workers=args.max_workers,
    )
    args.resolved_gpu_groups = resolved_gpu_groups

    existing_stage_summary: Dict[str, Any] = {}

    if stage_summary_path.is_file():
        try:
            existing_stage_summary = (
                load_json_object(
                    stage_summary_path
                )
            )
        except Exception:
            existing_stage_summary = {}

    locked_num_shards = None

    if existing_stage_summary:
        same_manifest = (
            existing_stage_summary
            .get("inputs", {})
            .get("manifest_sha256")
            == manifest_sha256
        )

        saved_num_shards = (
            existing_stage_summary
            .get("config", {})
            .get("num_shards")
        )

        if (
            same_manifest
            and isinstance(saved_num_shards, int)
            and saved_num_shards > 0
        ):
            locked_num_shards = saved_num_shards

    if args.num_shards > 0:
        num_shards = args.num_shards

        if (
            locked_num_shards is not None
            and locked_num_shards != num_shards
        ):
            raise RuntimeError(
                "The existing run locked "
                f"num_shards={locked_num_shards}, "
                f"but --num-shards={num_shards} was "
                "requested. Use --force to start a "
                "new shard layout."
            )
    elif locked_num_shards is not None:
        num_shards = locked_num_shards
    else:
        num_shards = min(
            len(allowed_pool),
            len(unique_tasks),
        )

    if num_shards < 1:
        raise RuntimeError(
            "Could not select a positive shard count"
        )

    stage_started_at = utc_now()
    stage_perf_started = time.perf_counter()

    shard_states: Dict[int, Tuple[str, str]] = {}
    completed_shards: Set[int] = set()
    pending_shards: List[int] = []

    for shard_id in range(num_shards):
        paths = shard_paths(
            shard_root,
            shard_id,
            num_shards,
        )

        expected_rows = expected_shard_count(
            len(unique_tasks),
            shard_id,
            num_shards,
        )

        signature = expected_signature_data(
            args=args,
            manifest_path=manifest_path,
            manifest_sha256=manifest_sha256,
            shard_id=shard_id,
            num_shards=num_shards,
        )

        state, reason = classify_shard(
            paths=paths,
            expected_rows=expected_rows,
            expected_signature=signature,
        )

        if (
            state == "invalid"
            and args.force_invalid_shards
        ):
            remove_shard_outputs(paths)
            state = "missing"
            reason = (
                "invalid shard outputs removed"
            )

        shard_states[shard_id] = (
            state,
            reason,
        )

        if state == "complete":
            completed_shards.add(shard_id)
        elif state in {"missing", "partial"}:
            pending_shards.append(shard_id)
        else:
            raise RuntimeError(
                f"Shard {shard_id} is invalid: "
                f"{reason}\n"
                "Inspect the shard or rerun with "
                "--force-invalid-shards."
            )

    def write_running_summary(
        status: str,
        running: Mapping[int, Dict[str, Any]],
    ) -> None:
        atomic_write_json(
            stage_summary_path,
            {
                "stage": "00_text_hsg",
                "status": status,
                "dataset_id": args.dataset_id,
                "started_at": stage_started_at,
                "updated_at": utc_now(),
                "inputs": {
                    "manifest_jsonl": str(
                        manifest_path
                    ),
                    "manifest_sha256": (
                        manifest_sha256
                    ),
                    "generator": str(
                        generator_path
                    ),
                    "generator_sha256": (
                        sha256_file(
                            generator_path
                        )
                    ),
                },
                "counts": {
                    "manifest_rows_considered": (
                        manifest_row_count
                    ),
                    "unique_captions": len(
                        unique_tasks
                    ),
                    "num_shards": num_shards,
                    "completed_shards": len(
                        completed_shards
                    ),
                    "pending_shards": len(
                        pending_shards
                    ),
                    "running_shards": len(
                        running
                    ),
                },
                "timing": {
                    "started_at": stage_started_at,
                    "updated_at": utc_now(),
                    "elapsed_seconds": round(
                        time.perf_counter()
                        - stage_perf_started,
                        3,
                    ),
                    "completed_shards": len(
                        completed_shards
                    ),
                    "max_shards": num_shards,
                },
                "config": {
                    "num_shards": num_shards,
                    "model_name": args.model_name,
                    "torch_dtype": (
                        args.torch_dtype
                    ),
                    "device_map": args.device_map,
                    "attn_implementation": (
                        args.attn_implementation
                    ),
                    "trust_remote_code": bool(
                        args.trust_remote_code
                    ),
                    "qwen_no_thinking": bool(
                        args.qwen_no_thinking
                    ),
                    "max_new_tokens": (
                        args.max_new_tokens
                    ),
                    "temperature": (
                        args.temperature
                    ),
                    "top_p": args.top_p,
                    "normalizer_mode": args.normalizer_mode,
                    "normalizer_max_new_tokens": (
                        args.normalizer_max_new_tokens
                    ),
                    "flush_every": (
                        args.flush_every
                    ),
                    "limit_source_rows": (
                        args.limit_source_rows
                    ),
                    "fallback_on_error": bool(
                        args.fallback_on_error
                    ),
                    "rtpt_initials": (
                        args.rtpt_initials
                    ),
                    "allowed_gpu_indices": (
                        allowed_indices
                    ),
                    "gpu_group_contract_version": (
                        LOCKED_GPU_GROUP_CONTRACT_VERSION
                    ),
                    "gpu_group_policy": args.gpu_groups,
                    "gpus_per_worker": args.gpus_per_worker,
                    "max_workers": args.max_workers,
                    "resolved_gpu_groups": [
                        list(group)
                        for group in resolved_gpu_groups
                    ],
                    "prompt_sha256": args.prompt_sha256,
                    "generator_sha256": args.generator_sha256,
                    "sharder_sha256": args.sharder_sha256,
                    "min_free_mib": (
                        args.min_free_mib
                    ),
                    "max_utilization": (
                        args.max_utilization
                    ),
                },
                "scheduler": {
                    "pending_shard_ids": (
                        list(pending_shards)
                    ),
                    "completed_shard_ids": sorted(
                        completed_shards
                    ),
                    "running": {
                        str(shard_id): {
                            key: value
                            for key, value in info.items()
                            if key not in {
                                "process",
                                "log_handle",
                            }
                        }
                        for shard_id, info
                        in running.items()
                    },
                },
            },
        )

    print("=" * 100)
    print("DYNAMIC TEXTUAL-HSG LAUNCHER")
    print("=" * 100)
    print("dataset:", args.dataset_id)
    print("manifest:", manifest_path)
    print("manifest rows:", manifest_row_count)
    print("unique captions:", len(unique_tasks))
    print("allowed physical GPUs:", allowed_indices)
    print(
        "resolved GPU groups:",
        [list(group) for group in resolved_gpu_groups],
    )
    print("GPUs per worker:", args.gpus_per_worker)
    print("maximum concurrent workers:", args.max_workers)
    print("num shards:", num_shards)
    print("completed shards:", sorted(completed_shards))
    print("pending shards:", pending_shards)
    print("minimum free MiB:", args.min_free_mib)
    print("maximum utilization:", args.max_utilization)
    print("model:", args.model_name)
    print("dtype:", args.torch_dtype)
    print("output root:", output_root)
    print("=" * 100)

    if args.validate_only:
        if pending_shards:
            raise SystemExit(
                "VALIDATION FAILED: "
                f"{len(pending_shards)} shards "
                "are incomplete."
            )

        summary = merge_and_validate(
            args=args,
            unique_tasks=unique_tasks,
            manifest_path=manifest_path,
            manifest_sha256=manifest_sha256,
            generator_path=generator_path,
            shard_root=shard_root,
            merged_root=merged_root,
            stage_summary_path=(
                stage_summary_path
            ),
            num_shards=num_shards,
            manifest_row_count=(
                manifest_row_count
            ),
            allowed_gpu_indices=(
                allowed_indices
            ),
            completed_shards=sorted(
                completed_shards
            ),
            stage_started_at=(
                stage_started_at
            ),
        )

        summary["timing"] = {
            "started_at": stage_started_at,
            "completed_at": utc_now(),
            "elapsed_seconds": round(
                time.perf_counter() - stage_perf_started,
                3,
            ),
            "completed_shards": len(completed_shards),
            "max_shards": num_shards,
        }
        atomic_write_json(stage_summary_path, summary)

        print(
            json.dumps(
                summary,
                indent=2,
                ensure_ascii=False,
            )
        )
        return

    if args.dry_run:
        free_now = select_free_gpu_groups(
            resolved_groups=resolved_gpu_groups,
            running_groups=set(),
            min_free_mib=args.min_free_mib,
            max_utilization=args.max_utilization,
            allow_active_processes=(
                args.allow_active_processes
            ),
        )

        print("\nFREE GPU GROUPS NOW:")
        for group in free_now:
            print(
                f"group={group['gpu_indices']} "
                f"minimum_free={group['minimum_free_mib']} MiB, "
                f"maximum_util="
                f"{group['maximum_utilization_percent']}%"
            )

        print("\nPLANNED SHARD COMMANDS:")

        for position, shard_id in enumerate(
            pending_shards
        ):
            paths = shard_paths(
                shard_root,
                shard_id,
                num_shards,
            )

            state = shard_states[shard_id][0]
            resume = state == "partial"

            command = build_generator_command(
                args=args,
                manifest_path=manifest_path,
                generator_path=generator_path,
                paths=paths,
                shard_id=shard_id,
                num_shards=num_shards,
                resume=resume,
            )

            gpu_text = (
                ",".join(
                    str(index)
                    for index in free_now[
                        position % len(free_now)
                    ]["gpu_indices"]
                )
                if free_now
                else "<waiting-for-free-gpu-group>"
            )

            print(
                f"\nshard={shard_id} "
                f"gpu_group={gpu_text} "
                f"mode={'resume' if resume else 'new'}"
            )
            print(
                f"CUDA_VISIBLE_DEVICES={gpu_text} "
                + shlex.join(command)
            )

        would_generate = sum(
            expected_shard_count(
                len(unique_tasks),
                shard_id,
                num_shards,
            )
            for shard_id in pending_shards
        )

        dry_run_summary = {
            "stage": "00_text_hsg_generator_dry_run",
            "status": "dry_run_passed",
            "dataset_id": args.dataset_id,
            "manifest_jsonl": str(manifest_path),
            "manifest_sha256": manifest_sha256,
            "generator": str(generator_path),
            "generator_sha256": sha256_file(generator_path),
            "runtime_initialized": False,
            "model_initialized": False,
            "inference_started": False,
            "generated_outputs": 0,
            "would_generate_unique_captions": would_generate,
            "manifest_rows": manifest_row_count,
            "unique_captions": len(unique_tasks),
            "num_shards": num_shards,
            "pending_shards": pending_shards,
            "gpu_group_contract_version": (
                LOCKED_GPU_GROUP_CONTRACT_VERSION
            ),
            "gpu_group_policy": args.gpu_groups,
            "gpus_per_worker": args.gpus_per_worker,
            "max_workers": args.max_workers,
            "resolved_gpu_groups": [
                list(group) for group in resolved_gpu_groups
            ],
            "free_gpu_groups": [
                group["gpu_indices"] for group in free_now
            ],
            "planned_commands_constructible": True,
            "locked_signature": expected_signature_data(
                args=args,
                manifest_path=manifest_path,
                manifest_sha256=manifest_sha256,
                shard_id=0,
                num_shards=num_shards,
            ),
            "wall_clock_seconds": round(
                time.perf_counter() - stage_perf_started,
                6,
            ),
            "completed_at": utc_now(),
        }

        atomic_write_json(
            output_root / "generator_dry_run_summary.json",
            dry_run_summary,
        )

        print("\nDRY RUN COMPLETE")
        print("runtime_initialized=false")
        print("model_initialized=false")
        print("generated_outputs=0")
        print(
            "dry_run_summary="
            + str(
                output_root
                / "generator_dry_run_summary.json"
            )
        )
        return

    stage_rtpt = RTPT(
        name_initials=args.rtpt_initials,
        experiment_name=(
            f"HSG_{args.dataset_id}_shards"
        ),
        max_iterations=max(1, len(pending_shards)),
    )
    stage_rtpt.start()

    running: Dict[int, Dict[str, Any]] = {}
    retries: Dict[int, int] = {
        shard_id: 0
        for shard_id in range(num_shards)
    }

    interrupted = False

    def stop_running_processes() -> None:
        nonlocal interrupted
        interrupted = True

        for info in running.values():
            process = info["process"]

            if process.poll() is None:
                try:
                    os.killpg(
                        process.pid,
                        signal.SIGTERM,
                    )
                except ProcessLookupError:
                    pass

    previous_sigint = signal.signal(
        signal.SIGINT,
        lambda signum, frame: stop_running_processes(),
    )
    previous_sigterm = signal.signal(
        signal.SIGTERM,
        lambda signum, frame: stop_running_processes(),
    )

    try:
        while pending_shards or running:
            finished_shards = []

            for shard_id, info in list(
                running.items()
            ):
                process = info["process"]
                return_code = process.poll()

                if return_code is None:
                    continue

                info["log_handle"].close()
                finished_shards.append(shard_id)

                paths = shard_paths(
                    shard_root,
                    shard_id,
                    num_shards,
                )

                expected_rows = expected_shard_count(
                    len(unique_tasks),
                    shard_id,
                    num_shards,
                )

                signature = expected_signature_data(
                    args=args,
                    manifest_path=manifest_path,
                    manifest_sha256=manifest_sha256,
                    shard_id=shard_id,
                    num_shards=num_shards,
                )

                state, reason = classify_shard(
                    paths=paths,
                    expected_rows=expected_rows,
                    expected_signature=signature,
                )

                if return_code == 0 and state == "complete":
                    completed_shards.add(
                        shard_id
                    )

                    stage_rtpt.step(
                        subtitle=(
                            f"done={len(completed_shards)}"
                            f"/{num_shards}"
                        )
                    )

                    print(
                        f"[DONE] shard={shard_id} "
                        f"gpu_group={info['gpu_indices']}",
                        flush=True,
                    )
                else:
                    retries[shard_id] += 1

                    print(
                        f"[FAILED] shard={shard_id} "
                        f"gpu_group={info['gpu_indices']} "
                        f"return_code={return_code} "
                        f"state={state} reason={reason}",
                        file=sys.stderr,
                        flush=True,
                    )

                    if (
                        retries[shard_id]
                        <= args.max_retries
                    ):
                        pending_shards.append(
                            shard_id
                        )

                        print(
                            f"[REQUEUE] shard={shard_id} "
                            f"attempt="
                            f"{retries[shard_id] + 1}",
                            flush=True,
                        )
                    else:
                        raise RuntimeError(
                            f"Shard {shard_id} failed "
                            f"after "
                            f"{retries[shard_id]} "
                            "attempts. Inspect log:\n"
                            f"{paths['log']}"
                        )

            for shard_id in finished_shards:
                running.pop(shard_id)

            if interrupted:
                raise KeyboardInterrupt

            if not pending_shards:
                write_running_summary(
                    status="running",
                    running=running,
                )

                if running:
                    time.sleep(args.poll_seconds)
                continue

            running_gpu_groups = {
                tuple(info["gpu_indices"])
                for info in running.values()
            }

            free_gpu_groups = select_free_gpu_groups(
                resolved_groups=resolved_gpu_groups,
                running_groups=running_gpu_groups,
                min_free_mib=args.min_free_mib,
                max_utilization=(
                    args.max_utilization
                ),
                allow_active_processes=(
                    args.allow_active_processes
                ),
            )

            available_worker_slots = max(
                0, args.max_workers - len(running)
            )
            assignments = schedule_pending_shards(
                pending_shards=pending_shards,
                free_gpu_groups=free_gpu_groups,
                available_worker_slots=available_worker_slots,
            )

            launched_any = False

            for shard_id, gpu_group in assignments:
                if not pending_shards or pending_shards[0] != shard_id:
                    raise RuntimeError(
                        "Deterministic pending-shard order changed"
                    )
                pending_shards.pop(0)

                paths = shard_paths(
                    shard_root,
                    shard_id,
                    num_shards,
                )

                expected_rows = expected_shard_count(
                    len(unique_tasks),
                    shard_id,
                    num_shards,
                )

                signature = expected_signature_data(
                    args=args,
                    manifest_path=manifest_path,
                    manifest_sha256=manifest_sha256,
                    shard_id=shard_id,
                    num_shards=num_shards,
                )

                state, reason = classify_shard(
                    paths=paths,
                    expected_rows=expected_rows,
                    expected_signature=signature,
                )

                if state == "complete":
                    completed_shards.add(
                        shard_id
                    )
                    continue

                if state == "invalid":
                    raise RuntimeError(
                        f"Shard {shard_id} became "
                        f"invalid before launch: {reason}"
                    )

                resume = state == "partial"

                command = build_generator_command(
                    args=args,
                    manifest_path=manifest_path,
                    generator_path=generator_path,
                    paths=paths,
                    shard_id=shard_id,
                    num_shards=num_shards,
                    resume=resume,
                )

                paths["log"].parent.mkdir(
                    parents=True,
                    exist_ok=True,
                )

                log_handle = paths["log"].open(
                    "a",
                    encoding="utf-8",
                )

                log_handle.write(
                    "\n"
                    + "=" * 100
                    + "\n"
                    + f"launch_time={utc_now()}\n"
                    + "physical_gpu_group="
                    + ",".join(
                        str(index)
                        for index in gpu_group["gpu_indices"]
                    )
                    + "\n"
                    + "gpu_group_members="
                    + json.dumps(
                        gpu_group["members"],
                        sort_keys=True,
                    )
                    + "\n"
                    + f"minimum_gpu_free_mib="
                    + f"{gpu_group['minimum_free_mib']}\n"
                    + f"maximum_gpu_utilization="
                    + f"{gpu_group['maximum_utilization_percent']}\n"
                    + f"mode="
                    + ("resume" if resume else "new")
                    + "\n"
                    + "command="
                    + shlex.join(command)
                    + "\n"
                    + "=" * 100
                    + "\n"
                )
                log_handle.flush()

                environment = os.environ.copy()
                environment["CUDA_VISIBLE_DEVICES"] = ",".join(
                    str(index)
                    for index in gpu_group["gpu_indices"]
                )
                environment[
                    "TOKENIZERS_PARALLELISM"
                ] = "false"

                process = subprocess.Popen(
                    command,
                    env=environment,
                    stdout=log_handle,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )

                running[shard_id] = {
                    "process": process,
                    "log_handle": log_handle,
                    "gpu_indices": list(
                        gpu_group["gpu_indices"]
                    ),
                    "gpu_uuids": [
                        member["uuid"]
                        for member in gpu_group["members"]
                    ],
                    "pid": process.pid,
                    "started_at": utc_now(),
                    "attempt": (
                        retries[shard_id] + 1
                    ),
                    "mode": (
                        "resume"
                        if resume
                        else "new"
                    ),
                    "log": str(paths["log"]),
                }

                launched_any = True

                print(
                    f"[START] shard={shard_id} "
                    f"gpu_group={gpu_group['gpu_indices']} "
                    f"pid={process.pid} "
                    f"mode="
                    f"{'resume' if resume else 'new'} "
                    f"min_free="
                    f"{gpu_group['minimum_free_mib']}MiB",
                    flush=True,
                )

            write_running_summary(
                status="running",
                running=running,
            )

            if (
                pending_shards
                and not running
                and not launched_any
                and args.no_wait
            ):
                raise RuntimeError(
                    "No suitable GPU is currently "
                    "available and --no-wait was set."
                )

            if pending_shards or running:
                time.sleep(args.poll_seconds)

    except KeyboardInterrupt:
        stop_running_processes()

        for info in running.values():
            try:
                info["process"].wait(
                    timeout=30
                )
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(
                        info["process"].pid,
                        signal.SIGKILL,
                    )
                except ProcessLookupError:
                    pass

            info["log_handle"].close()

        write_running_summary(
            status="interrupted",
            running={},
        )

        raise SystemExit(
            "Launcher interrupted. Partial shards "
            "are preserved and can be resumed."
        )
    finally:
        signal.signal(
            signal.SIGINT,
            previous_sigint,
        )
        signal.signal(
            signal.SIGTERM,
            previous_sigterm,
        )

    if len(completed_shards) != num_shards:
        raise RuntimeError(
            "Scheduler ended without completing "
            f"all shards: {len(completed_shards)}/"
            f"{num_shards}"
        )

    summary = merge_and_validate(
        args=args,
        unique_tasks=unique_tasks,
        manifest_path=manifest_path,
        manifest_sha256=manifest_sha256,
        generator_path=generator_path,
        shard_root=shard_root,
        merged_root=merged_root,
        stage_summary_path=stage_summary_path,
        num_shards=num_shards,
        manifest_row_count=manifest_row_count,
        allowed_gpu_indices=allowed_indices,
        completed_shards=sorted(
            completed_shards
        ),
        stage_started_at=stage_started_at,
    )

    summary["timing"] = {
        "started_at": stage_started_at,
        "completed_at": utc_now(),
        "elapsed_seconds": round(
            time.perf_counter() - stage_perf_started,
            3,
        ),
        "completed_shards": len(completed_shards),
        "max_shards": num_shards,
    }
    atomic_write_json(stage_summary_path, summary)

    print("=" * 100)
    print("TEXTUAL-HSG STAGE COMPLETE")
    print("=" * 100)
    print(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
