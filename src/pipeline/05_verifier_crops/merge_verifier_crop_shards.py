#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import pathlib
import shutil
from typing import Any


def read_jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    if not path.is_file() or path.stat().st_size == 0:
        return []
    rows = []
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line.strip():
                value = json.loads(line)
                if isinstance(value, dict):
                    rows.append(value)
    return rows


def rewrite(value: Any, old_prefix: str, new_prefix: str) -> Any:
    if isinstance(value, dict):
        return {key: rewrite(child, old_prefix, new_prefix) for key, child in value.items()}
    if isinstance(value, list):
        return [rewrite(child, old_prefix, new_prefix) for child in value]
    if isinstance(value, str):
        return value.replace(old_prefix, new_prefix)
    return value


def rewrite_text_files(root: pathlib.Path, old_prefix: str, new_prefix: str) -> None:
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in {".json", ".jsonl", ".csv", ".txt"}:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        if old_prefix in text:
            path.write_text(text.replace(old_prefix, new_prefix), encoding="utf-8")


def write_jsonl(path: pathlib.Path, rows: list[dict[str, Any]]) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--work-root", required=True)
    parser.add_argument("--merged-root", required=True)
    parser.add_argument("--summary-json", required=True)
    args = parser.parse_args()

    manifest = pathlib.Path(args.manifest).resolve()
    work_root = pathlib.Path(args.work_root).resolve()
    merged_root = pathlib.Path(args.merged_root).resolve()
    summary_json = pathlib.Path(args.summary_json).resolve()

    if not manifest.is_file():
        raise FileNotFoundError(manifest)
    if not work_root.is_dir():
        raise FileNotFoundError(work_root)
    if merged_root.exists():
        raise FileExistsError(f"Merged root already exists: {merged_root}")

    merged_root.mkdir(parents=True)
    merged_crop_root = merged_root / "locked_crops"
    merged_crop_root.mkdir()
    merged_fallback_root = merged_root / "full_image_fallback"

    canonical_rows: list[dict[str, Any]] = []
    alias_rows: list[dict[str, Any]] = []
    group_rows: list[dict[str, Any]] = []
    failure_rows: list[dict[str, Any]] = []
    candidate_uids: set[str] = set()
    shard_summaries: list[dict[str, Any]] = []

    shard_roots = sorted(path for path in (work_root / "shards").iterdir() if path.is_dir())
    for shard_index, shard_root in enumerate(shard_roots, start=1):
        render_root = shard_root / "render_output"
        if not render_root.is_dir():
            raise FileNotFoundError(render_root)

        shard_canonical = read_jsonl(render_root / "canonical_verifier_input.jsonl")
        shard_aliases = read_jsonl(render_root / "logical_to_canonical_aliases.jsonl")
        shard_groups = read_jsonl(render_root / "canonical_equivalence_groups.jsonl")
        shard_failures = read_jsonl(render_root / "crop_generation_failures.jsonl")
        old_crop_root = (render_root / "locked_crops").resolve()
        old_crop_prefix = str(old_crop_root)
        new_crop_prefix = str(merged_crop_root.resolve())
        old_fallback_root = (render_root / "full_image_fallback").resolve()
        old_fallback_prefix = str(old_fallback_root)
        new_fallback_prefix = str(merged_fallback_root.resolve())

        for row in shard_canonical:
            uid = str(row.get("candidate_uid") or "").strip()
            if not uid:
                raise ValueError(f"Shard {shard_root.name}: canonical row missing candidate_uid")
            if uid in candidate_uids:
                raise ValueError(f"Duplicate canonical candidate_uid across shards: {uid}")
            candidate_uids.add(uid)
            source_dir = render_root / "locked_crops" / uid
            destination_dir = merged_crop_root / uid
            if not source_dir.is_dir():
                raise FileNotFoundError(source_dir)
            shutil.copytree(source_dir, destination_dir)
            rewrite_text_files(destination_dir, old_crop_prefix, new_crop_prefix)

            rewritten_row = rewrite(row, old_crop_prefix, new_crop_prefix)

            if str(row.get("verification_mode") or "") in {"full_image_no_distinct_pair_fallback_v1", "full_image_no_usable_crop_fallback_v1"}:
                source_fallback_value = (
                    row.get("crop_path")
                    or row.get("rendered_or_copied_image_path")
                    or row.get("image_path")
                )
                if not source_fallback_value:
                    raise ValueError(
                        f"Shard {shard_root.name}: fallback row {uid} has no copied-image path"
                    )

                source_fallback = pathlib.Path(str(source_fallback_value)).resolve()
                try:
                    relative_fallback = source_fallback.relative_to(old_fallback_root)
                except ValueError as exc:
                    raise ValueError(
                        f"Shard {shard_root.name}: fallback copied image escapes shard fallback root: "
                        f"{source_fallback}"
                    ) from exc

                if not source_fallback.is_file():
                    raise FileNotFoundError(source_fallback)

                destination_fallback = merged_fallback_root / relative_fallback
                destination_fallback.parent.mkdir(parents=True, exist_ok=True)
                if destination_fallback.exists():
                    raise FileExistsError(
                        f"Duplicate fallback copied image across shards: {destination_fallback}"
                    )
                shutil.copy2(source_fallback, destination_fallback)

                rewrite_text_files(destination_dir, old_fallback_prefix, new_fallback_prefix)
                rewritten_row = rewrite(
                    rewritten_row,
                    old_fallback_prefix,
                    new_fallback_prefix,
                )

            canonical_rows.append(rewritten_row)

        for row in shard_aliases:
            rewritten = rewrite(row, old_crop_prefix, new_crop_prefix)
            alias_rows.append(rewrite(rewritten, old_fallback_prefix, new_fallback_prefix))
        for row in shard_groups:
            rewritten = rewrite(row, old_crop_prefix, new_crop_prefix)
            group_rows.append(rewrite(rewritten, old_fallback_prefix, new_fallback_prefix))
        for row in shard_failures:
            rewritten = rewrite(row, old_crop_prefix, new_crop_prefix)
            failure_rows.append(rewrite(rewritten, old_fallback_prefix, new_fallback_prefix))

        shard_summary_path = shard_root / "shard_execution.json"
        if shard_summary_path.is_file():
            shard_summaries.append(json.loads(shard_summary_path.read_text(encoding="utf-8")))

        print(
            f"[RTPT] Stage05 merge | shard {shard_index}/{len(shard_roots)} | "
            f"canonical={len(canonical_rows)} | aliases={len(alias_rows)}",
            flush=True,
        )

    canonical_rows.sort(key=lambda row: str(row.get("candidate_uid") or ""))
    alias_rows.sort(key=lambda row: json.dumps(row, ensure_ascii=False, sort_keys=True))
    group_rows.sort(key=lambda row: json.dumps(row, ensure_ascii=False, sort_keys=True))
    failure_rows.sort(key=lambda row: json.dumps(row, ensure_ascii=False, sort_keys=True))

    write_jsonl(merged_root / "canonical_verifier_input.jsonl", canonical_rows)
    write_jsonl(merged_root / "logical_to_canonical_aliases.jsonl", alias_rows)
    write_jsonl(merged_root / "canonical_equivalence_groups.jsonl", group_rows)
    write_jsonl(merged_root / "crop_generation_failures.jsonl", failure_rows)

    manifest_rows = read_jsonl(manifest)
    summary = {
        "status": "passed" if not failure_rows else "failed",
        "selected_logical_rows": len(manifest_rows),
        "equivalence_groups": len(group_rows),
        "canonical_rows_expected": len(canonical_rows),
        "canonical_rows_rendered": len(canonical_rows),
        "render_failures": len(failure_rows),
        "logical_alias_rows": len(alias_rows),
        "contact_sheet_rows": 0,
        "shard_count": len(shard_roots),
        "canonical_candidate_uids": sorted(candidate_uids),
    }
    (merged_root / "crop_generation_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    metadata_root = merged_root / "_shard_metadata"
    metadata_root.mkdir()
    for shard_root in shard_roots:
        destination = metadata_root / shard_root.name
        destination.mkdir()
        for name in ("input.jsonl", "shard_execution.json", "worker_console.log", "renderer_console.log"):
            source = shard_root / name
            if source.is_file():
                shutil.copy2(source, destination / name)

    merge_summary = {
        **summary,
        "manifest": str(manifest),
        "work_root": str(work_root),
        "merged_root": str(merged_root),
        "shard_summaries": shard_summaries,
    }
    summary_json.parent.mkdir(parents=True, exist_ok=True)
    summary_json.write_text(
        json.dumps(merge_summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    print("=" * 88)
    print(f"STAGE05_MERGE_STATUS={summary['status']}")
    print(f"LOGICAL_ROWS={len(manifest_rows)}")
    print(f"CANONICAL_ROWS={len(canonical_rows)}")
    print(f"ALIAS_ROWS={len(alias_rows)}")
    print(f"EQUIVALENCE_GROUPS={len(group_rows)}")
    print(f"FAILURE_ROWS={len(failure_rows)}")
    print(f"MERGED_ROOT={merged_root}")
    print("=" * 88)
    return 0 if not failure_rows else 1


if __name__ == "__main__":
    raise SystemExit(main())
