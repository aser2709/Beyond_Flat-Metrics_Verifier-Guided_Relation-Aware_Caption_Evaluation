#!/usr/bin/env python3
"""Dataset-independent sharded Stage 06 Qwen verifier launcher.

Reuses the verified four-GPU Qwen execution contract while adding:
- dynamic GPU discovery;
- fingerprint-safe resume;
- atomic shard and merged outputs;
- bounded retries;
- per-shard and overall RTPT;
- input-order-preserving merge;
- high-resolution wall-clock summaries.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence
from collections import Counter

STABLE_PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXPECTED_YES_IDS = [7414, 9454, 9693, 9834, 14004, 14080]
EXPECTED_NO_IDS = [902, 2152, 2308, 2753, 5664, 8996]
EXPECTED_DECISION_RULE_VERSION = "strict_yes_gt_no_with_entity_identity_gate_and_full_image_fallback_v3"
ADAPTIVE_POLICY_VERSION = "top10_min_side96_first5yes_highest_pyes_v2"
FULL_IMAGE_FALLBACK_MODE = "full_image_no_distinct_pair_fallback_v1"
VISUAL_USABILITY_FALLBACK_MODE = "full_image_no_usable_crop_fallback_v1"
FULL_IMAGE_FALLBACK_MODES = {FULL_IMAGE_FALLBACK_MODE, VISUAL_USABILITY_FALLBACK_MODE}
FULL_IMAGE_FALLBACK_SUFFIX = "__full_image_no_distinct_pair_fallback_v1"
VISUAL_USABILITY_FALLBACK_SUFFIX = "__full_image_no_usable_crop_fallback_v1"
PROMPT_FUNCTIONS = [
    "relation_specific_direction_rule",
    "make_directional_question",
    "make_directional_pass1_prompt",
    "make_directional_pass2_user_prompt",
    "make_full_image_fallback_question",
    "make_full_image_fallback_pass1_prompt",
    "make_full_image_fallback_pass2_user_prompt",
    "make_pass1_prompt",
    "make_pass2_user_prompt",
]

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
        return self.free_mib / max(1, self.total_mib)


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_no}: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"Expected JSON object at {path}:{line_no}")
            rows.append(row)
    return rows


def write_jsonl_atomic(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    atomic_write_text(path, text)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def hash_json(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def identity(row: dict[str, Any]) -> str:
    value = row.get("candidate_uid") or row.get("relation_id")
    if value is None or not str(value).strip():
        raise ValueError("Every Stage 06 row must contain candidate_uid or relation_id")
    return str(value)


def relation_group_id(row: dict[str, Any]) -> str:
    for key in (
        "stage06_relation_group_id",
        "pipeline_item_id",
        "source_dataset_relation_id",
        "source_relation_id",
        "dataset_relation_id",
    ):
        value = row.get(key)
        if value is not None and str(value).strip():
            return str(value)
    relation_id = row.get("relation_id")
    if relation_id is not None:
        text = str(relation_id)
        if ("__rank_" not in text and FULL_IMAGE_FALLBACK_SUFFIX not in text and VISUAL_USABILITY_FALLBACK_SUFFIX not in text):
            return text
    uid = identity(row)
    if "__rank_" in uid:
        return uid.split("__rank_", 1)[0]
    if FULL_IMAGE_FALLBACK_SUFFIX in uid:
        return uid.split(FULL_IMAGE_FALLBACK_SUFFIX, 1)[0]
    if VISUAL_USABILITY_FALLBACK_SUFFIX in uid:
        return uid.split(VISUAL_USABILITY_FALLBACK_SUFFIX, 1)[0]
    raise ValueError(f"Cannot infer relation group for {uid}")


def candidate_rank(row: dict[str, Any]) -> int:
    for key in ("candidate_rank", "pair_rank", "rank"):
        value = row.get(key)
        if value not in (None, ""):
            rank = int(value)
            if rank < 0:
                raise ValueError(f"Negative candidate rank for {identity(row)}")
            return rank
    if str(row.get("verification_mode") or "") in FULL_IMAGE_FALLBACK_MODES:
        return 0
    import re
    match = re.search(r"__rank_(\d+)", identity(row))
    if match:
        return int(match.group(1))
    raise ValueError(f"Cannot infer candidate rank for {identity(row)}")


def ordered_relation_groups(
    rows: Sequence[dict[str, Any]],
    max_candidates_per_relation: int,
) -> list[tuple[str, list[dict[str, Any]]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    order: list[str] = []
    validate_unique_identities(rows, "Stage 06 relation-group input")
    for row in rows:
        group_id = relation_group_id(row)
        if group_id not in grouped:
            grouped[group_id] = []
            order.append(group_id)
        grouped[group_id].append(row)
    result: list[tuple[str, list[dict[str, Any]]]] = []
    for group_id in order:
        group_rows = sorted(
            grouped[group_id],
            key=lambda row: (candidate_rank(row), identity(row)),
        )
        if len(group_rows) > max_candidates_per_relation:
            raise ValueError(
                f"Relation {group_id} has {len(group_rows)} candidates; "
                f"maximum is {max_candidates_per_relation}"
            )
        ranks = [candidate_rank(row) for row in group_rows]
        if len(ranks) != len(set(ranks)):
            raise ValueError(f"Duplicate candidate ranks for relation {group_id}: {ranks}")
        result.append((group_id, group_rows))
    return result


def split_relation_groups_round_robin(
    relation_groups: Sequence[tuple[str, list[dict[str, Any]]]],
    count: int,
) -> list[list[dict[str, Any]]]:
    shards: list[list[dict[str, Any]]] = [[] for _ in range(count)]
    shard_loads = [0 for _ in range(count)]
    for _, group_rows in relation_groups:
        index = min(range(count), key=lambda value: (shard_loads[value], value))
        shards[index].extend(group_rows)
        shard_loads[index] += len(group_rows)
    return shards


def validate_unique_identities(rows: Sequence[dict[str, Any]], label: str) -> list[str]:
    ids = [identity(row) for row in rows]
    duplicates = sorted(value for value, count in Counter(ids).items() if count > 1)
    if duplicates:
        raise ValueError(f"Duplicate identities in {label}: {duplicates[:10]}")
    return ids


def _strict_decision_function_contract(
    tree: ast.Module,
) -> tuple[str, str]:
    function = next(
        (
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef)
            and node.name == "strict_binary_decision"
        ),
        None,
    )
    if function is None:
        raise ValueError(
            "Core is missing strict_binary_decision"
        )

    has_strict_gt = any(
        isinstance(node, ast.Compare)
        and len(node.ops) == 1
        and isinstance(node.ops[0], ast.Gt)
        for node in ast.walk(function)
    )
    has_non_strict_ge = any(
        isinstance(node, ast.Compare)
        and any(isinstance(op, ast.GtE) for op in node.ops)
        for node in ast.walk(function)
    )
    if not has_strict_gt or has_non_strict_ge:
        raise ValueError(
            "Core decision function must use strict P(YES) > P(NO)"
        )

    return (
        ast.dump(function, include_attributes=False),
        EXPECTED_DECISION_RULE_VERSION,
    )


def core_contract(verifier_script: Path) -> dict[str, Any]:
    source = verifier_script.read_text(encoding="utf-8")
    tree = ast.parse(source)
    constants: dict[str, Any] = {}
    functions: dict[str, str] = {}

    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if (
                    isinstance(target, ast.Name)
                    and target.id
                    in {
                        "YES_TOKEN_IDS",
                        "NO_TOKEN_IDS",
                        "DECISION_RULE_VERSION",
                    }
                ):
                    constants[target.id] = ast.literal_eval(node.value)

        if isinstance(node, ast.AnnAssign):
            target = node.target
            if (
                isinstance(target, ast.Name)
                and target.id
                in {
                    "YES_TOKEN_IDS",
                    "NO_TOKEN_IDS",
                    "DECISION_RULE_VERSION",
                }
            ):
                constants[target.id] = ast.literal_eval(node.value)

        if (
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name in PROMPT_FUNCTIONS
        ):
            functions[node.name] = ast.dump(
                node,
                include_attributes=False,
            )

    if constants.get("YES_TOKEN_IDS") != EXPECTED_YES_IDS:
        raise ValueError(
            f"Unexpected YES token IDs: "
            f"{constants.get('YES_TOKEN_IDS')}"
        )
    if constants.get("NO_TOKEN_IDS") != EXPECTED_NO_IDS:
        raise ValueError(
            f"Unexpected NO token IDs: "
            f"{constants.get('NO_TOKEN_IDS')}"
        )
    if (
        constants.get("DECISION_RULE_VERSION")
        != EXPECTED_DECISION_RULE_VERSION
    ):
        raise ValueError(
            "Unexpected Stage 06 decision rule version: "
            f"{constants.get('DECISION_RULE_VERSION')!r}"
        )
    if sorted(functions) != sorted(PROMPT_FUNCTIONS):
        raise ValueError(
            "Missing prompt functions: "
            f"{sorted(set(PROMPT_FUNCTIONS) - set(functions))}"
        )

    decision_function, decision_rule_version = (
        _strict_decision_function_contract(tree)
    )

    return {
        "core_sha256": sha256_file(verifier_script),
        "prompt_fingerprint": hash_json(functions),
        "decision_contract_fingerprint": hash_json(
            {
                "decision_rule_version": decision_rule_version,
                "strict_binary_decision_ast": decision_function,
            }
        ),
        "decision_rule_version": decision_rule_version,
        "yes_token_ids": constants["YES_TOKEN_IDS"],
        "no_token_ids": constants["NO_TOKEN_IDS"],
    }


def parse_gpu_groups(text: str) -> list[str]:
    groups: list[str] = []
    used: set[int] = set()
    for raw_group in text.split(";"):
        raw_group = raw_group.strip()
        if not raw_group:
            continue
        ids = [int(value.strip()) for value in raw_group.split(",") if value.strip()]
        if not ids:
            continue
        if len(ids) != len(set(ids)):
            raise ValueError(f"Duplicate GPU inside group: {raw_group}")
        overlap = used.intersection(ids)
        if overlap:
            raise ValueError(f"GPU IDs reused across groups: {sorted(overlap)}")
        used.update(ids)
        groups.append(",".join(str(value) for value in ids))
    if not groups:
        raise ValueError("No valid GPU groups")
    return groups


def parse_gpu_set(text: str) -> set[int]:
    return {int(value.strip()) for value in text.split(",") if value.strip()}


def query_gpus() -> list[GPUInfo]:
    command = [
        "nvidia-smi",
        "--query-gpu=index,name,memory.total,memory.free,memory.used,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]
    result = subprocess.run(command, check=True, capture_output=True, text=True, cwd=STABLE_PROJECT_ROOT)
    rows: list[GPUInfo] = []
    for line in result.stdout.splitlines():
        if not line.strip():
            continue
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 6:
            raise RuntimeError(f"Unexpected nvidia-smi row: {line!r}")
        rows.append(GPUInfo(int(parts[0]), parts[1], int(parts[2]), int(parts[3]), int(parts[4]), int(parts[5])))
    if not rows:
        raise RuntimeError("nvidia-smi returned no GPUs")
    return rows


def discover_groups(args: argparse.Namespace, row_count: int) -> tuple[list[str], dict[str, Any]]:
    deadline = time.monotonic() + max(0, args.wait_for_gpus_seconds)
    while True:
        all_gpus = query_gpus()
        excluded = parse_gpu_set(args.exclude_gpus)
        eligible = [
            gpu for gpu in all_gpus
            if gpu.index not in excluded
            and gpu.free_mib >= args.min_free_memory_mib
            and gpu.free_fraction >= args.min_free_memory_fraction
            and gpu.utilization_pct <= args.max_gpu_utilization
        ]
        eligible.sort(key=lambda gpu: (-gpu.free_mib, gpu.index))
        worker_count = min(row_count, len(eligible) // args.gpus_per_worker)
        if args.max_workers > 0:
            worker_count = min(worker_count, args.max_workers)
        if worker_count > 0:
            selected = eligible[: worker_count * args.gpus_per_worker]
            groups = []
            for start in range(0, len(selected), args.gpus_per_worker):
                group = sorted(selected[start:start + args.gpus_per_worker], key=lambda item: item.index)
                groups.append(",".join(str(gpu.index) for gpu in group))
            return groups, {
                "mode": "auto",
                "all_gpus": [asdict(gpu) | {"free_fraction": gpu.free_fraction} for gpu in all_gpus],
                "eligible_gpus": [asdict(gpu) | {"free_fraction": gpu.free_fraction} for gpu in eligible],
                "selected_gpu_ids": sorted(int(value) for group in groups for value in group.split(",")),
            }
        if time.monotonic() >= deadline:
            table = "\n".join(
                f"GPU {gpu.index}: free={gpu.free_mib}/{gpu.total_mib} MiB ({gpu.free_fraction:.1%}), "
                f"util={gpu.utilization_pct}%, name={gpu.name}"
                for gpu in all_gpus
            )
            raise RuntimeError(
                f"No complete {args.gpus_per_worker}-GPU group available.\n{table}"
            )
        print(f"[RTPT] Stage 06 launcher | waiting {args.gpu_poll_seconds}s for a complete GPU group", flush=True)
        time.sleep(args.gpu_poll_seconds)


def line_count(path: Path) -> int:
    if not path.is_file():
        return 0
    with path.open("r", encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def strict_binary_decision(
    yes_probability: float,
    no_probability: float,
) -> str:
    return "YES" if yes_probability > no_probability else "NO"


def validate_output(
    input_rows: Sequence[dict[str, Any]],
    output_path: Path,
    *,
    max_candidates_per_relation: int,
    stop_after_yes: int,
) -> list[dict[str, Any]]:
    if not output_path.is_file():
        raise ValueError(f"Missing output: {output_path}")

    output_rows = read_jsonl(output_path)
    validate_unique_identities(input_rows, "shard input")
    validate_unique_identities(output_rows, "shard output")
    input_by_id = {identity(row): row for row in input_rows}
    output_ids = [identity(row) for row in output_rows]
    unknown = [row_id for row_id in output_ids if row_id not in input_by_id]
    if unknown:
        raise ValueError(f"Shard output contains unknown identities: {unknown[:10]}")
    input_ids = [identity(row) for row in input_rows]
    expected_subsequence = [row_id for row_id in input_ids if row_id in set(output_ids)]
    if output_ids != expected_subsequence:
        raise ValueError("Shard output does not preserve input order as a subsequence")

    input_groups = ordered_relation_groups(input_rows, max_candidates_per_relation)
    output_grouped: dict[str, list[dict[str, Any]]] = {}
    for row in output_rows:
        output_grouped.setdefault(relation_group_id(input_by_id[identity(row)]), []).append(row)

    for group_id, group_inputs in input_groups:
        group_outputs = output_grouped.get(group_id, [])
        if not group_outputs:
            raise ValueError(f"Relation {group_id} has no evaluated output")
        expected_prefix = [identity(row) for row in group_inputs[: len(group_outputs)]]
        actual_ids = [identity(row) for row in group_outputs]
        if actual_ids != expected_prefix:
            raise ValueError(
                f"Relation {group_id} output is not a rank-ordered prefix: "
                f"expected={expected_prefix} actual={actual_ids}"
            )

        yes_count = 0
        for position, row in enumerate(group_outputs, start=1):
            row_id = identity(row)
            try:
                yes_probability = float(row["yes_probability"])
                no_probability = float(row["no_probability"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(
                    f"Missing or invalid probabilities for {row_id}"
                ) from exc
            if abs((yes_probability + no_probability) - 1.0) > 1e-5:
                raise ValueError(
                    f"Probability sum invalid for {row_id}: "
                    f"{yes_probability + no_probability}"
                )
            expected = strict_binary_decision(yes_probability, no_probability)
            actual = str(row.get("binary_decision", "")).upper()
            if actual != expected:
                raise ValueError(
                    f"Strict decision mismatch for {row_id}: expected={expected}, "
                    f"actual={actual}, p_yes={yes_probability}, p_no={no_probability}"
                )
            if actual == "YES":
                yes_count += 1
            if yes_count >= stop_after_yes and position != len(group_outputs):
                raise ValueError(
                    f"Relation {group_id} continued after its fifth YES"
                )

        if len(group_outputs) < len(group_inputs):
            if yes_count != stop_after_yes:
                raise ValueError(
                    f"Relation {group_id} stopped early with yes_count={yes_count}; "
                    f"expected {stop_after_yes}"
                )
            if str(group_outputs[-1].get("binary_decision", "")).upper() != "YES":
                raise ValueError(
                    f"Relation {group_id} early-stop output does not end on YES"
                )
        elif yes_count > stop_after_yes:
            raise ValueError(
                f"Relation {group_id} has more than {stop_after_yes} YES results"
            )

        final = group_outputs[-1]
        recorded_yes = final.get("stage06_relation_yes_count")
        recorded_evaluated = final.get("stage06_relation_evaluated_count")
        recorded_stop = final.get("stage06_relation_stop_reason")
        if recorded_yes is not None and int(recorded_yes) != yes_count:
            raise ValueError(f"Relation {group_id} recorded YES count mismatch")
        if recorded_evaluated is not None and int(recorded_evaluated) != len(group_outputs):
            raise ValueError(f"Relation {group_id} recorded evaluated count mismatch")
        expected_stop = (
            "first_five_yes_reached"
            if yes_count == stop_after_yes
            else "top10_exhausted_before_five_yes"
        )
        if recorded_stop is not None and str(recorded_stop) != expected_stop:
            raise ValueError(
                f"Relation {group_id} stop reason mismatch: "
                f"{recorded_stop!r} != {expected_stop!r}"
            )

    return output_rows


def worker_command(args: argparse.Namespace, shard_input: Path, shard_tmp_output: Path) -> list[str]:
    return [
        sys.executable, "-u", str(args.verifier_script),
        "--input_jsonl", str(shard_input),
        "--output_jsonl", str(shard_tmp_output),
        "--model_name", args.model_name,
        "--max_pass1_new_tokens", str(args.max_pass1_new_tokens),
        "--max_pass1_history_tokens", str(args.max_pass1_history_tokens),
        "--max_candidates_per_relation", str(args.max_candidates_per_relation),
        "--stop_after_yes", str(args.stop_after_yes),
    ]


def run_workers(
    args: argparse.Namespace,
    work_dir: Path,
    groups: list[str],
    shard_rows: list[list[dict[str, Any]]],
    run_fingerprint: str,
) -> list[Path]:
    shard_outputs: list[Path] = []
    pending: list[int] = []
    for index, rows in enumerate(shard_rows):
        shard_input = work_dir / f"input_shard_{index:03d}.jsonl"
        shard_output = work_dir / f"output_shard_{index:03d}.jsonl"
        shard_sidecar = work_dir / f"output_shard_{index:03d}.complete.json"
        write_jsonl_atomic(shard_input, rows)
        shard_outputs.append(shard_output)
        reusable = False
        if args.resume and shard_output.is_file() and shard_sidecar.is_file():
            sidecar = json.loads(shard_sidecar.read_text(encoding="utf-8"))
            reusable = (
                sidecar.get("run_fingerprint") == run_fingerprint
                and sidecar.get("input_sha256") == sha256_file(shard_input)
                and sidecar.get("output_sha256") == sha256_file(shard_output)
            )
            if reusable:
                validate_output(
                    rows, shard_output,
                    max_candidates_per_relation=args.max_candidates_per_relation,
                    stop_after_yes=args.stop_after_yes,
                )
                print(f"[RTPT] Stage 06 launcher | shard {index + 1}/{len(shard_rows)} | resume=complete", flush=True)
        if not reusable:
            pending.append(index)

    overall_started = time.perf_counter()
    for attempt in range(args.max_retries + 1):
        if not pending:
            break
        processes: dict[int, tuple[subprocess.Popen[Any], Any, float, Path, Path]] = {}
        for index in pending:
            shard_input = work_dir / f"input_shard_{index:03d}.jsonl"
            shard_output = work_dir / f"output_shard_{index:03d}.jsonl"
            shard_tmp = work_dir / f"output_shard_{index:03d}.jsonl.tmp.attempt{attempt}"
            shard_log = work_dir / f"worker_{index:03d}.log"
            shard_tmp.unlink(missing_ok=True)
            mode = "a" if attempt else "w"
            log_handle = shard_log.open(mode, encoding="utf-8")
            log_handle.write(f"\n===== attempt {attempt + 1}/{args.max_retries + 1} =====\n")
            log_handle.flush()
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = groups[index]
            env["HIFI_QWEN3_ATTN_IMPL"] = args.attention_impl
            env["HIFI_QWEN3_DEVICE_MAP"] = args.device_map
            env["HIFI_QWEN3_DTYPE"] = args.dtype
            env["TOKENIZERS_PARALLELISM"] = "false"
            env["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
            env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
            process = subprocess.Popen(
                worker_command(args, shard_input, shard_tmp),
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                env=env,
                cwd=STABLE_PROJECT_ROOT,
            )
            processes[index] = (process, log_handle, time.perf_counter(), shard_tmp, shard_output)
            print(
                f"[RTPT] Stage 06 launcher | shard {index + 1}/{len(shard_rows)} | "
                f"attempt={attempt + 1} | GPUs={groups[index]} | state=launched",
                flush=True,
            )

        while processes:
            completed_now: list[int] = []
            total_done = 0
            total_rows = sum(len(rows) for rows in shard_rows)
            for index, (process, _, _, shard_tmp, shard_output) in processes.items():
                total_done += min(len(shard_rows[index]), line_count(shard_tmp) or line_count(shard_output))
                if process.poll() is not None:
                    completed_now.append(index)
            elapsed = time.perf_counter() - overall_started
            rate = total_done / elapsed if elapsed > 0 else 0.0
            remaining = (total_rows - total_done) / rate if rate > 0 else None
            remaining_text = f"{remaining:.1f}s" if remaining is not None else "unknown"
            print(
                f"[RTPT] Stage 06 launcher | candidates {total_done}/{total_rows} | "
                f"active_shards={len(processes)} | elapsed={elapsed:.1f}s | remaining~{remaining_text}",
                flush=True,
            )
            for index in sorted(processes):
                process, _, started, shard_tmp, shard_output = processes[index]
                done = min(len(shard_rows[index]), line_count(shard_tmp) or line_count(shard_output))
                state = "finished" if process.poll() is not None else "running"
                print(
                    f"[RTPT] Stage 06 launcher | shard {index + 1}/{len(shard_rows)} | "
                    f"{done}/{len(shard_rows[index])} | elapsed={time.perf_counter() - started:.1f}s | {state}",
                    flush=True,
                )
            if not completed_now:
                time.sleep(args.poll_seconds)
                continue
            for index in completed_now:
                process, log_handle, started, shard_tmp, shard_output = processes.pop(index)
                log_handle.close()

        failed: list[int] = []
        for index in pending:
            shard_tmp = work_dir / f"output_shard_{index:03d}.jsonl.tmp.attempt{attempt}"
            shard_output = work_dir / f"output_shard_{index:03d}.jsonl"
            shard_sidecar = work_dir / f"output_shard_{index:03d}.complete.json"
            try:
                validate_output(
                    shard_rows[index], shard_tmp,
                    max_candidates_per_relation=args.max_candidates_per_relation,
                    stop_after_yes=args.stop_after_yes,
                )
                os.replace(shard_tmp, shard_output)
                sidecar = {
                    "run_fingerprint": run_fingerprint,
                    "input_sha256": sha256_file(work_dir / f"input_shard_{index:03d}.jsonl"),
                    "output_sha256": sha256_file(shard_output),
                    "candidate_count": len(shard_rows[index]),
                    "gpu_group": groups[index],
                    "completed_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                }
                atomic_write_text(shard_sidecar, json.dumps(sidecar, indent=2) + "\n")
                print(f"[RTPT] Stage 06 launcher | shard {index + 1}/{len(shard_rows)} | state=validated", flush=True)
            except Exception as exc:
                failed.append(index)
                print(f"Shard {index} failed validation on attempt {attempt + 1}: {exc}", file=sys.stderr, flush=True)
        pending = failed

    if pending:
        raise RuntimeError(f"Stage 06 failed shards after bounded retries: {pending}")
    return shard_outputs


def main() -> None:
    if not STABLE_PROJECT_ROOT.is_dir():
        raise FileNotFoundError(f"Stable Stage 06 project root missing: {STABLE_PROJECT_ROOT}")
    os.chdir(STABLE_PROJECT_ROOT)
    parser = argparse.ArgumentParser(description="Run the locked Stage 06 Qwen verifier with safe sharding and resume.")
    parser.add_argument("--input_jsonl", required=True, type=Path)
    parser.add_argument("--raw_output_jsonl", required=True, type=Path)
    parser.add_argument("--verifier_script", required=True, type=Path)
    parser.add_argument("--validator_script", required=True, type=Path)
    parser.add_argument("--gpu_groups", default="auto")
    parser.add_argument("--gpus_per_worker", type=int, default=4)
    parser.add_argument("--max_workers", type=int, default=0, help="0 means no cap")
    parser.add_argument("--min_free_memory_mib", type=int, default=28000)
    parser.add_argument("--min_free_memory_fraction", type=float, default=0.85)
    parser.add_argument("--max_gpu_utilization", type=int, default=20)
    parser.add_argument("--exclude_gpus", default="")
    parser.add_argument("--wait_for_gpus_seconds", type=int, default=0)
    parser.add_argument("--gpu_poll_seconds", type=int, default=30)
    parser.add_argument("--poll_seconds", type=int, default=15)
    parser.add_argument("--device_map", default="balanced")  # STAGE06_DEVICE_MAP_DEFAULT_BALANCED_PATCH_V1
    parser.add_argument("--attention_impl", default="eager")
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--model_name", default="Qwen/Qwen3-VL-32B-Instruct")
    parser.add_argument("--max_pass1_new_tokens", type=int, default=768)
    parser.add_argument("--max_pass1_history_tokens", type=int, default=768)
    parser.add_argument("--max_candidates_per_relation", type=int, default=10)
    parser.add_argument("--stop_after_yes", type=int, default=5)
    parser.add_argument("--work_dir", required=True, type=Path)
    parser.add_argument("--max_retries", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    started = time.perf_counter()
    args.input_jsonl = args.input_jsonl.resolve()
    args.raw_output_jsonl = args.raw_output_jsonl.resolve()
    args.verifier_script = args.verifier_script.resolve()
    args.validator_script = args.validator_script.resolve()
    args.work_dir = args.work_dir.resolve()
    if not args.validator_script.is_file():
        raise FileNotFoundError(
            f"Stage 06 validator not found: {args.validator_script}"
        )
    if args.max_pass1_history_tokens <= 0 or args.max_pass1_new_tokens <= 0:
        raise ValueError("Token limits must be positive")
    if args.max_candidates_per_relation != 10:
        raise ValueError("Stage 06 max candidates per relation is locked to 10")
    if args.stop_after_yes != 5:
        raise ValueError("Stage 06 stop-after-YES count is locked to 5")
    rows = read_jsonl(args.input_jsonl)
    if not rows:
        raise ValueError("Stage 06 input is empty")
    ids = validate_unique_identities(rows, "Stage 06 input")
    relation_groups = ordered_relation_groups(rows, args.max_candidates_per_relation)
    relation_ids = [group_id for group_id, _ in relation_groups]
    contract = core_contract(args.verifier_script)

    prior_config_path = args.work_dir / "run_config.json"
    prior_config = None
    if args.resume and prior_config_path.is_file():
        prior_config = json.loads(prior_config_path.read_text(encoding="utf-8"))
        groups = list(prior_config.get("gpu_groups") or [])
        if not groups:
            raise ValueError("Resume config does not contain GPU groups")
        gpu_plan = {"mode": "resume_reuse_recorded_groups", "selected_gpu_ids": sorted(int(v) for g in groups for v in g.split(","))}
    elif args.gpu_groups.strip().lower() == "auto":
        groups, gpu_plan = discover_groups(args, len(relation_groups))
    else:
        groups = parse_gpu_groups(args.gpu_groups)
        groups = groups[: min(len(groups), len(relation_groups), args.max_workers if args.max_workers > 0 else len(groups))]
        gpu_plan = {"mode": "explicit", "selected_gpu_ids": sorted(int(v) for g in groups for v in g.split(","))}
    # STAGE06_HETEROGENEOUS_EXPLICIT_GPU_GROUPS_PATCH_V1
    # Explicit GPU groups may be heterogeneous, e.g.
    #   0,1,2,3;4,5,6;7,8,9;10,11,12;13,14,15
    # This changes only scheduling/parallelism. It does not alter input order,
    # prompts, verifier decisions, validation, or Stage07 selection.
    group_sizes = [len([part for part in group.split(",") if part.strip()]) for group in groups]
    explicit_gpu_groups = str(args.gpu_groups).strip().lower() != "auto"
    if any(size <= 0 for size in group_sizes):
        raise ValueError(f"GPU groups may not be empty: {groups}")
    if (not explicit_gpu_groups) and any(size != args.gpus_per_worker for size in group_sizes):
        raise ValueError(f"Every auto GPU group must contain exactly {args.gpus_per_worker} IDs: {groups}")
    if explicit_gpu_groups and any(size != args.gpus_per_worker for size in group_sizes):
        print(
            f"[RTPT] Stage 06 launcher | heterogeneous explicit GPU groups accepted | "
            f"group_sizes={group_sizes} | configured_gpus_per_worker={args.gpus_per_worker}",
            flush=True,
        )

    shards = split_relation_groups_round_robin(relation_groups, len(groups))
    shard_identity_assignment = [[identity(row) for row in shard] for shard in shards]
    shard_relation_assignment = [
        [group_id for group_id, _ in ordered_relation_groups(shard, args.max_candidates_per_relation)]
        for shard in shards
    ]
    config = {
        "schema_version": 4,
        "stable_project_cwd": str(STABLE_PROJECT_ROOT),
        "input_jsonl": str(args.input_jsonl),
        "input_sha256": sha256_file(args.input_jsonl),
        "candidate_ids_in_order": ids,
        "candidate_order_sha256": hash_json(ids),
        "relation_ids_in_order": relation_ids,
        "relation_order_sha256": hash_json(relation_ids),
        "adaptive_policy_version": ADAPTIVE_POLICY_VERSION,
        "max_candidates_per_relation": args.max_candidates_per_relation,
        "stop_after_yes": args.stop_after_yes,
        "verifier_script": str(args.verifier_script),
        "validator_script": str(args.validator_script),
        "validator_sha256": sha256_file(args.validator_script),
        **contract,
        "model_name": args.model_name,
        "max_pass1_new_tokens": args.max_pass1_new_tokens,
        "max_pass1_history_tokens": args.max_pass1_history_tokens,
        "device_map": args.device_map,
        "attention_impl": args.attention_impl,
        "dtype": args.dtype,
        "gpu_groups": groups,
        "gpus_per_worker": args.gpus_per_worker,
        "max_workers": args.max_workers,
        "shard_identity_assignment": shard_identity_assignment,
        "shard_relation_assignment": shard_relation_assignment,
        "max_retries": args.max_retries,
    }
    run_fingerprint = hash_json(config)
    config["run_fingerprint"] = run_fingerprint

    if prior_config is not None and prior_config.get("run_fingerprint") != run_fingerprint:
        raise RuntimeError(
            "Resume fingerprint mismatch. Existing work directory belongs to a different input/core/model/token/prompt/shard contract."
        )
    if args.force and args.work_dir.exists():
        marker = args.work_dir / ".stage06_work_dir"
        if not marker.is_file():
            raise RuntimeError(f"Refusing --force without Stage 06 marker: {marker}")
        shutil.rmtree(args.work_dir)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    (args.work_dir / ".stage06_work_dir").write_text("locked_stage06_work_dir\n", encoding="utf-8")
    atomic_write_text(prior_config_path, json.dumps(config, indent=2, sort_keys=True) + "\n")
    atomic_write_text(args.work_dir / "gpu_plan.json", json.dumps(gpu_plan | {"groups": groups}, indent=2) + "\n")

    completion_path = args.work_dir / "merged_output.complete.json"
    if args.resume and args.raw_output_jsonl.is_file() and completion_path.is_file():
        completion = json.loads(completion_path.read_text(encoding="utf-8"))
        if completion.get("run_fingerprint") != run_fingerprint:
            raise RuntimeError("Merged output fingerprint mismatch")
        if completion.get("output_sha256") != sha256_file(args.raw_output_jsonl):
            raise RuntimeError("Merged output hash mismatch")
        validate_output(
            rows, args.raw_output_jsonl,
            max_candidates_per_relation=args.max_candidates_per_relation,
            stop_after_yes=args.stop_after_yes,
        )
        print("[RTPT] Stage 06 launcher | resume proof passed | merged output already complete", flush=True)
        return

    shard_outputs = run_workers(args, args.work_dir, groups, shards, run_fingerprint)
    output_by_id: dict[str, dict[str, Any]] = {}
    for shard_path, shard in zip(shard_outputs, shards):
        shard_output_rows = validate_output(
            shard, shard_path,
            max_candidates_per_relation=args.max_candidates_per_relation,
            stop_after_yes=args.stop_after_yes,
        )
        for row in shard_output_rows:
            row_id = identity(row)
            if row_id in output_by_id:
                raise ValueError(f"Duplicate output identity across shards: {row_id}")
            output_by_id[row_id] = row
    extra = sorted(set(output_by_id) - set(ids))
    if extra:
        raise ValueError(f"Merged output contains unknown identities: {extra[:10]}")
    merged = [output_by_id[row_id] for row_id in ids if row_id in output_by_id]
    write_jsonl_atomic(args.raw_output_jsonl, merged)
    merged_rows = validate_output(
        rows, args.raw_output_jsonl,
        max_candidates_per_relation=args.max_candidates_per_relation,
        stop_after_yes=args.stop_after_yes,
    )

    relation_metrics = []
    merged_by_relation: dict[str, list[dict[str, Any]]] = {}
    for row in merged_rows:
        merged_by_relation.setdefault(relation_group_id(row), []).append(row)
    for group_id, group_inputs in relation_groups:
        evaluated = merged_by_relation[group_id]
        yes_count = sum(
            str(row.get("binary_decision") or "").upper() == "YES"
            for row in evaluated
        )
        relation_metrics.append({
            "relation_group_id": group_id,
            "available_candidate_count": len(group_inputs),
            "evaluated_candidate_count": len(evaluated),
            "yes_count": yes_count,
            "requests_saved": len(group_inputs) - len(evaluated),
            "stop_reason": (
                "first_five_yes_reached"
                if yes_count == args.stop_after_yes
                else "top10_exhausted_before_five_yes"
            ),
        })

    elapsed = time.perf_counter() - started
    summary = {
        "stage": "06_qwen_verifier_launcher",
        "status": "complete",
        "stable_project_cwd": str(STABLE_PROJECT_ROOT),
        "run_fingerprint": run_fingerprint,
        "input_jsonl": str(args.input_jsonl),
        "raw_output_jsonl": str(args.raw_output_jsonl),
        "input_sha256": config["input_sha256"],
        "output_sha256": sha256_file(args.raw_output_jsonl),
        "adaptive_policy_version": ADAPTIVE_POLICY_VERSION,
        "max_candidates_per_relation": args.max_candidates_per_relation,
        "stop_after_yes": args.stop_after_yes,
        "relation_count": len(relation_groups),
        "available_candidate_count": len(rows),
        "evaluated_candidate_count": len(merged),
        "candidate_count": len(merged),
        "requests_saved_by_early_stop": len(rows) - len(merged),
        "relations_stopped_after_five_yes": sum(
            item["stop_reason"] == "first_five_yes_reached"
            for item in relation_metrics
        ),
        "relations_exhausted_before_five_yes": sum(
            item["stop_reason"] == "top10_exhausted_before_five_yes"
            for item in relation_metrics
        ),
        "relations_with_zero_yes": sum(item["yes_count"] == 0 for item in relation_metrics),
        "average_candidates_evaluated_per_relation": (
            len(merged) / len(relation_groups)
        ),
        "relation_metrics": relation_metrics,
        "gpu_groups": groups,
        "shard_identity_assignment": shard_identity_assignment,
        "shard_relation_assignment": shard_relation_assignment,
        "core_contract": contract,
        "validator_script": str(args.validator_script),
        "validator_sha256": sha256_file(args.validator_script),
        "decision_rule_version": (
            contract["decision_rule_version"]
        ),
        "model_name": args.model_name,
        "max_pass1_new_tokens": args.max_pass1_new_tokens,
        "max_pass1_history_tokens": args.max_pass1_history_tokens,
        "wall_clock_seconds": round(elapsed, 6),
        "completed_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    summary_path = args.raw_output_jsonl.with_suffix(args.raw_output_jsonl.suffix + ".summary.json")
    atomic_write_text(summary_path, json.dumps(summary, indent=2, sort_keys=True) + "\n")
    atomic_write_text(completion_path, json.dumps({
        "run_fingerprint": run_fingerprint,
        "output_sha256": summary["output_sha256"],
        "summary_sha256": sha256_file(summary_path),
    }, indent=2) + "\n")
    print(
        f"[RTPT] Stage 06 launcher | evaluated {len(merged)}/{len(rows)} | "
        f"relations={len(relation_groups)} | elapsed={elapsed:.1f}s | complete",
        flush=True,
    )
    print(f"Raw verifier output: {args.raw_output_jsonl}")
    print(f"Launcher summary: {summary_path}")


if __name__ == "__main__":
    main()
