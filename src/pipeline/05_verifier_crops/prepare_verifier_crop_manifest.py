#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import pathlib
import re
from collections import Counter
from typing import Any

ALLOWED_FAMILIES = {"semantic", "spatial", "possessive"}
SAFE_COMPONENT_RE = re.compile(r"[^A-Za-z0-9._-]+")
OUTLINED_MODE = "outlined_pair_v1"
NO_PAIR_FALLBACK_MODE = "full_image_no_distinct_pair_fallback_v1"
VISUAL_FALLBACK_MODE = "full_image_no_usable_crop_fallback_v1"
NO_VALID_DISTINCT_PAIR_STATUS = "no_valid_distinct_subject_object_pair"
LOCKED_STAGE04_RESERVE = 20
LOCKED_RENDERED_TOP_K = 10
LOCKED_MIN_CROP_SIDE_PX = 96


def read_jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"Expected JSON object at {path}:{line_number}")
            rows.append(value)
    return rows


def read_json(path: pathlib.Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(value: Any) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def safe_component(value: Any, fallback: str) -> str:
    text = SAFE_COMPONENT_RE.sub("_", str(value or "")).strip("._-")
    return (text or fallback)[:160]


def integer_rank(value: Any, fallback: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return fallback


def load_module(path: pathlib.Path, module_name: str) -> Any:
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def validate_stage04_no_pair_contract(
    relation_id: str,
    relation_dir: pathlib.Path,
) -> tuple[dict[str, Any], pathlib.Path, dict[str, Any]]:
    stage04_summary_path = relation_dir / "stage04_relation_summary.json"
    cleaned_summary_path = relation_dir / "cleaned_pair_summary.json"
    if not stage04_summary_path.is_file():
        raise FileNotFoundError(stage04_summary_path)
    if not cleaned_summary_path.is_file():
        raise FileNotFoundError(cleaned_summary_path)
    stage04_summary = read_json(stage04_summary_path)
    cleaned_summary = read_json(cleaned_summary_path)
    stage03_root = pathlib.Path(str(stage04_summary.get("stage03_relation_root") or "")).resolve()
    stage03_summary_path = stage03_root / "recovery_summary.json"
    if not stage03_summary_path.is_file():
        raise FileNotFoundError(stage03_summary_path)
    stage03_summary = read_json(stage03_summary_path)
    if stage03_summary.get("relation_result_status") != NO_VALID_DISTINCT_PAIR_STATUS:
        raise ValueError(f"{relation_id}: Stage03 is not terminal no-pair")
    if cleaned_summary.get("relation_result_status") != NO_VALID_DISTINCT_PAIR_STATUS:
        raise ValueError(f"{relation_id}: Stage04 cleaned summary is not zero-pair terminal")
    if stage04_summary.get("status") != "complete":
        raise ValueError(f"{relation_id}: Stage04 relation summary is not complete")
    if cleaned_summary.get("duplicate_pair_fabricated") is not False:
        raise ValueError(f"{relation_id}: Stage04 summary does not prove no fabricated pair")
    top_k = cleaned_summary.get("top_k_contract", {})
    if (
        int(top_k.get("requested_top_k", -1)) != LOCKED_STAGE04_RESERVE
        or int(top_k.get("available_valid_pairs", -1)) != 0
        or int(top_k.get("selected_top_k", -1)) != 0
        or top_k.get("shortage") is not True
        or int(top_k.get("shortage_count", -1)) != LOCKED_STAGE04_RESERVE
    ):
        raise ValueError(f"{relation_id}: invalid Stage04 zero-pair contract")
    return stage04_summary, stage03_summary_path, stage03_summary


def build_no_pair_fallback_row(
    *,
    relation_id: str,
    relation_index: int,
    family: str,
    stage04_root: pathlib.Path,
    relation_dir: pathlib.Path,
    verifier_path: pathlib.Path,
) -> dict[str, Any]:
    stage04_summary, stage03_summary_path, stage03_summary = validate_stage04_no_pair_contract(
        relation_id, relation_dir
    )
    read_only_inputs = stage03_summary.get("read_only_inputs", {})
    image_path = pathlib.Path(
        str(read_only_inputs.get("image_path") or stage04_summary.get("image_path") or "")
    ).resolve()
    if not image_path.is_file():
        raise FileNotFoundError(image_path)
    candidate_uid = f"{relation_id}__{NO_PAIR_FALLBACK_MODE}"
    return {
        "candidate_uid": candidate_uid,
        "manifest_index": relation_index,
        "candidate_rank": 0,
        "pair_key": NO_PAIR_FALLBACK_MODE,
        "pipeline_item_id": relation_id,
        "relation_id": relation_id,
        "item_id": relation_id,
        "caption_id": stage03_summary.get("caption_id") or stage03_summary.get("caption_key_selected"),
        "source_key": stage03_summary.get("source_key") or stage03_summary.get("caption_key_selected"),
        "image_path": str(image_path),
        "original_image_path": str(image_path),
        "original_image_sha256": sha256_file(image_path),
        "caption": stage03_summary.get("caption"),
        "subject": stage03_summary.get("subject"),
        "relation": stage03_summary.get("relation"),
        "object": stage03_summary.get("object"),
        "relation_family": family,
        "verification_mode": NO_PAIR_FALLBACK_MODE,
        "upstream_relation_result_status": NO_VALID_DISTINCT_PAIR_STATUS,
        "upstream_terminal_reason": stage03_summary.get("terminal_result_reason"),
        "upstream_stage03_summary_path": str(stage03_summary_path),
        "upstream_stage04_summary_path": str(relation_dir / "stage04_relation_summary.json"),
        "upstream_stage03_summary_sha256": sha256_file(stage03_summary_path),
        "upstream_stage04_summary_sha256": sha256_file(relation_dir / "stage04_relation_summary.json"),
        "grounding_mode": "full_image_no_distinct_pair_fallback",
        "fallback_mode": True,
        "no_distinct_pair_fallback": True,
        "visual_usability_fallback": False,
        "duplicate_pair_fabricated": False,
        "subject_mask_path": None,
        "object_mask_path": None,
        "subject_mask_applicable": False,
        "object_mask_applicable": False,
        "_stage05_image_group_key": hashlib.sha256(str(image_path).encode("utf-8")).hexdigest(),
        "_stage05_stage04_verifier_input": str(verifier_path),
        "_stage05_stage04_verifier_input_sha256": sha256_file(verifier_path),
        "_stage05_stage04_root": str(stage04_root),
    }


def build_visual_fallback_row(
    *,
    relation_id: str,
    relation_index: int,
    family: str,
    stage04_root: pathlib.Path,
    relation_dir: pathlib.Path,
    verifier_path: pathlib.Path,
    source_rows: list[dict[str, Any]],
    rejected_rows: list[dict[str, Any]],
    min_crop_side_px: int,
) -> dict[str, Any]:
    template = dict(source_rows[0])
    image_path = pathlib.Path(str(template.get("image_path") or "")).resolve()
    if not image_path.is_file():
        raise FileNotFoundError(image_path)
    candidate_uid = f"{relation_id}__{VISUAL_FALLBACK_MODE}"
    return {
        "candidate_uid": candidate_uid,
        "manifest_index": relation_index,
        "candidate_rank": 0,
        "pair_key": VISUAL_FALLBACK_MODE,
        "pipeline_item_id": relation_id,
        "relation_id": relation_id,
        "item_id": relation_id,
        "caption_id": template.get("caption_id"),
        "source_key": template.get("source_key"),
        "image_path": str(image_path),
        "original_image_path": str(image_path),
        "original_image_sha256": sha256_file(image_path),
        "caption": template.get("caption"),
        "subject": template.get("subject"),
        "relation": template.get("relation") or template.get("predicate"),
        "object": template.get("object"),
        "relation_family": family,
        "verification_mode": VISUAL_FALLBACK_MODE,
        "fallback_mode": True,
        "no_distinct_pair_fallback": False,
        "visual_usability_fallback": True,
        "fallback_reason": "no_ranked_crop_meets_minimum_side_gate",
        "minimum_crop_side_px": min_crop_side_px,
        "rejected_ranked_candidate_count": len(rejected_rows),
        "rejected_ranked_candidate_ranks": [row["_stage05_candidate_rank"] for row in rejected_rows],
        "rejected_ranked_candidate_min_sides": [row["_stage05_crop_min_side"] for row in rejected_rows],
        "duplicate_pair_fabricated": False,
        "subject_mask_path": None,
        "object_mask_path": None,
        "subject_mask_applicable": False,
        "object_mask_applicable": False,
        "_stage05_image_group_key": hashlib.sha256(str(image_path).encode("utf-8")).hexdigest(),
        "_stage05_stage04_verifier_input": str(verifier_path),
        "_stage05_stage04_verifier_input_sha256": sha256_file(verifier_path),
        "_stage05_stage04_root": str(stage04_root),
        "_stage05_stage04_relation_dir": str(relation_dir),
    }


def exact_crop_geometry(
    row: dict[str, Any],
    renderer_module: Any,
    builder_module: Any,
) -> tuple[list[int], int, int, int]:
    image_path = pathlib.Path(str(row.get("image_path") or "")).resolve()
    subject_path = pathlib.Path(str(row.get("subject_mask_path") or "")).resolve()
    object_path = pathlib.Path(str(row.get("object_mask_path") or "")).resolve()
    for role, path in (("image", image_path), ("subject_mask", subject_path), ("object_mask", object_path)):
        if not path.is_file():
            raise FileNotFoundError(f"missing {role}: {path}")
    from PIL import Image
    with Image.open(image_path) as image:
        width, height = image.size
    subject_mask = renderer_module.load_bool_mask(subject_path)
    object_mask = renderer_module.load_bool_mask(object_path)
    if subject_mask.shape != (height, width) or object_mask.shape != (height, width):
        raise ValueError(f"Mask/image shape mismatch for {row.get('pipeline_item_id')}")
    crop_box = builder_module.union_crop_box(
        subject_mask,
        object_mask,
        width,
        height,
        pad_frac=renderer_module.LOCKED_PAD_FRAC,
        min_pad_px=renderer_module.LOCKED_MIN_PAD_PX,
    )
    x1, y1, x2, y2 = [int(value) for value in crop_box]
    crop_width, crop_height = x2 - x1, y2 - y1
    return [x1, y1, x2, y2], crop_width, crop_height, min(crop_width, crop_height)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage04-root", required=True)
    parser.add_argument("--stage03-manifest", required=True)
    parser.add_argument("--renderer", required=True)
    parser.add_argument("--builder", required=True)
    parser.add_argument("--output-jsonl", required=True)
    parser.add_argument("--summary-json", required=True)
    parser.add_argument("--configured-shards", type=int, default=4)
    parser.add_argument("--max-rendered-candidates-per-relation", type=int, default=10)
    parser.add_argument("--min-crop-side-px", type=int, default=96)
    args = parser.parse_args()

    if args.max_rendered_candidates_per_relation != LOCKED_RENDERED_TOP_K:
        raise ValueError("Stage05 rendered candidate count is locked to 10")
    if args.min_crop_side_px != LOCKED_MIN_CROP_SIDE_PX:
        raise ValueError("Stage05 minimum crop side is locked to 96")
    if args.configured_shards < 1:
        raise ValueError("configured-shards must be >= 1")

    stage04_root = pathlib.Path(args.stage04_root).resolve()
    stage03_manifest = pathlib.Path(args.stage03_manifest).resolve()
    renderer = pathlib.Path(args.renderer).resolve()
    builder = pathlib.Path(args.builder).resolve()
    output_jsonl = pathlib.Path(args.output_jsonl).resolve()
    summary_json = pathlib.Path(args.summary_json).resolve()
    for path in (stage03_manifest, renderer, builder):
        if not path.is_file():
            raise FileNotFoundError(path)
    relations_root = stage04_root / "relations"
    if not relations_root.is_dir():
        raise FileNotFoundError(relations_root)

    renderer_module = load_module(renderer, "stage05_locked_renderer")
    builder_module = load_module(builder, "stage05_locked_builder")

    family_map: dict[str, str] = {}
    for row in read_jsonl(stage03_manifest):
        relation_id = str(row.get("pipeline_item_id") or row.get("relation_id") or "").strip()
        family = str(row.get("relation_family") or "").strip().lower()
        if not relation_id or family not in ALLOWED_FAMILIES:
            raise ValueError(f"Invalid Stage03 relation-family row: {relation_id!r}/{family!r}")
        if relation_id in family_map and family_map[relation_id] != family:
            raise ValueError(f"Conflicting relation family for {relation_id}")
        family_map[relation_id] = family

    source_files: list[dict[str, Any]] = [
        {"role": "stage03_manifest", "path": str(stage03_manifest), "sha256": sha256_file(stage03_manifest), "size_bytes": stage03_manifest.stat().st_size},
        {"role": "renderer", "path": str(renderer), "sha256": sha256_file(renderer), "size_bytes": renderer.stat().st_size},
        {"role": "builder", "path": str(builder), "sha256": sha256_file(builder), "size_bytes": builder.stat().st_size},
    ]

    logical_rows: list[dict[str, Any]] = []
    relation_counts: Counter[str] = Counter()
    image_counts: Counter[str] = Counter()
    used_uids: set[str] = set()
    rejected_too_small = 0
    replacements_used = 0
    visual_fallback_relations = 0
    no_pair_fallback_relations = 0

    relation_dirs = sorted(path for path in relations_root.iterdir() if path.is_dir())
    for relation_index, relation_dir in enumerate(relation_dirs, start=1):
        relation_id = relation_dir.name
        verifier_path = relation_dir / "verifier_input.jsonl"
        if not verifier_path.is_file():
            raise FileNotFoundError(verifier_path)
        source_files.append({
            "role": "stage04_verifier_input",
            "relation_id": relation_id,
            "path": str(verifier_path),
            "sha256": sha256_file(verifier_path),
            "size_bytes": verifier_path.stat().st_size,
        })
        rows = read_jsonl(verifier_path)
        family = family_map.get(relation_id)
        if family is None:
            raise ValueError(f"No Stage03 relation-family mapping for {relation_id}")
        relation_counts.setdefault(relation_id, 0)

        if not rows:
            selected_rows = [build_no_pair_fallback_row(
                relation_id=relation_id,
                relation_index=relation_index - 1,
                family=family,
                stage04_root=stage04_root,
                relation_dir=relation_dir,
                verifier_path=verifier_path,
            )]
            no_pair_fallback_relations += 1
            rejected_rows: list[dict[str, Any]] = []
        else:
            ordered = sorted(
                (dict(row) for row in rows),
                key=lambda row: (integer_rank(row.get("candidate_rank"), 10**9), str(row.get("pair_key") or "")),
            )
            if len(ordered) > LOCKED_STAGE04_RESERVE:
                raise ValueError(f"{relation_id}: Stage04 reserve exceeds {LOCKED_STAGE04_RESERVE}: {len(ordered)}")
            usable_rows: list[dict[str, Any]] = []
            rejected_rows = []
            for local_index, row in enumerate(ordered):
                row_relation_id = str(row.get("pipeline_item_id") or relation_id)
                if row_relation_id != relation_id:
                    raise ValueError(f"{verifier_path}: pipeline_item_id mismatch")
                existing_family = str(row.get("relation_family") or "").strip().lower()
                if existing_family and existing_family != family:
                    raise ValueError(f"{relation_id}: Stage04 family conflict")
                crop_box, crop_width, crop_height, crop_min_side = exact_crop_geometry(
                    row, renderer_module, builder_module
                )
                row["_stage05_candidate_rank"] = integer_rank(row.get("candidate_rank"), local_index)
                row["_stage05_predicted_crop_box_px"] = crop_box
                row["_stage05_crop_width"] = crop_width
                row["_stage05_crop_height"] = crop_height
                row["_stage05_crop_min_side"] = crop_min_side
                if crop_min_side >= args.min_crop_side_px:
                    usable_rows.append(row)
                else:
                    rejected_rows.append(row)
            selected_rows = usable_rows[: args.max_rendered_candidates_per_relation]
            rejected_too_small += len(rejected_rows)
            def row_identity(value: dict[str, Any]) -> tuple[int, str]:
                return (
                    integer_rank(value.get("candidate_rank"), 10**9),
                    str(value.get("pair_key") or ""),
                )

            original_top10_ids = {
                row_identity(row) for row in ordered[:LOCKED_RENDERED_TOP_K]
            }
            replacements_used += sum(
                row_identity(row) not in original_top10_ids for row in selected_rows
            )
            if not selected_rows:
                selected_rows = [build_visual_fallback_row(
                    relation_id=relation_id,
                    relation_index=relation_index - 1,
                    family=family,
                    stage04_root=stage04_root,
                    relation_dir=relation_dir,
                    verifier_path=verifier_path,
                    source_rows=ordered,
                    rejected_rows=rejected_rows,
                    min_crop_side_px=args.min_crop_side_px,
                )]
                visual_fallback_relations += 1

        for local_index, source_row in enumerate(selected_rows):
            row = dict(source_row)
            mode = str(row.get("verification_mode") or OUTLINED_MODE)
            if mode in {NO_PAIR_FALLBACK_MODE, VISUAL_FALLBACK_MODE}:
                candidate_uid = str(row["candidate_uid"])
                image_path = pathlib.Path(str(row["original_image_path"])).resolve()
            else:
                image_path = pathlib.Path(str(row.get("image_path") or "")).resolve()
                subject_mask_path = pathlib.Path(str(row.get("subject_mask_path") or "")).resolve()
                object_mask_path = pathlib.Path(str(row.get("object_mask_path") or "")).resolve()
                for role, path in (("image", image_path), ("subject_mask", subject_mask_path), ("object_mask", object_mask_path)):
                    if not path.is_file():
                        raise FileNotFoundError(f"{relation_id}: missing {role}: {path}")
                rank = integer_rank(row.get("candidate_rank"), local_index)
                pair_key = safe_component(row.get("pair_key"), f"pair_{local_index:04d}")
                relation_component = safe_component(relation_id, f"relation_{relation_index:06d}")
                candidate_uid = f"{relation_component}__rank_{rank:04d}__{pair_key}"
                row.update({
                    "candidate_uid": candidate_uid,
                    "candidate_rank": rank,
                    "pipeline_item_id": relation_id,
                    "relation_id": relation_id,
                    "item_id": relation_id,
                    "relation_family": family,
                    "verification_mode": OUTLINED_MODE,
                    "image_path": str(image_path),
                    "subject_mask_path": str(subject_mask_path),
                    "object_mask_path": str(object_mask_path),
                    "stage05_visual_gate_passed": True,
                    "stage05_min_crop_side_px": args.min_crop_side_px,
                })
            if candidate_uid in used_uids:
                raise ValueError(f"Duplicate candidate_uid: {candidate_uid}")
            used_uids.add(candidate_uid)
            row.update({
                "candidate_uid": candidate_uid,
                "manifest_index": len(logical_rows),
                "pipeline_item_id": relation_id,
                "relation_id": relation_id,
                "item_id": relation_id,
                "relation_family": family,
                "_stage05_image_group_key": hashlib.sha256(str(image_path).encode("utf-8")).hexdigest(),
                "_stage05_stage04_verifier_input": str(verifier_path),
                "_stage05_stage04_verifier_input_sha256": sha256_file(verifier_path),
            })
            logical_rows.append(row)
            relation_counts[relation_id] += 1
            image_counts[str(image_path)] += 1

        print(
            f"[RTPT] Stage05 manifest | relation {relation_index}/{len(relation_dirs)} | "
            f"{relation_id} | selected={relation_counts[relation_id]} | "
            f"rejected_too_small={len(rejected_rows)} | logical_rows={len(logical_rows)}",
            flush=True,
        )

    logical_rows.sort(key=lambda row: (
        str(row["_stage05_image_group_key"]),
        str(row["pipeline_item_id"]),
        integer_rank(row.get("candidate_rank"), 0),
        str(row.get("pair_key") or ""),
        str(row["candidate_uid"]),
    ))
    for index, row in enumerate(logical_rows):
        row["manifest_index"] = index

    fingerprint_payload = {
        "stage": "05_verifier_crops",
        "source_files": sorted(source_files, key=lambda row: (row["role"], row.get("relation_id", ""), row["path"])),
        "logical_row_count": len(logical_rows),
        "relation_count": len(relation_counts),
        "image_group_count": len(image_counts),
        "configured_shards": args.configured_shards,
        "stage04_reserve": LOCKED_STAGE04_RESERVE,
        "max_rendered_candidates_per_relation": args.max_rendered_candidates_per_relation,
        "min_crop_side_px": args.min_crop_side_px,
        "candidate_uids_sha256": canonical_sha256([row["candidate_uid"] for row in logical_rows]),
    }
    fingerprint = canonical_sha256(fingerprint_payload)
    for row in logical_rows:
        row["_stage05_config_fingerprint"] = fingerprint

    active_shards = min(args.configured_shards, max(1, len(image_counts)))
    mode_counts = Counter(str(row.get("verification_mode") or OUTLINED_MODE) for row in logical_rows)
    summary = {
        "status": "passed",
        "stage": "05_verifier_crops",
        "stage04_root": str(stage04_root),
        "stage03_manifest": str(stage03_manifest),
        "renderer": str(renderer),
        "builder": str(builder),
        "stage04_reserve": LOCKED_STAGE04_RESERVE,
        "max_rendered_candidates_per_relation": args.max_rendered_candidates_per_relation,
        "min_crop_side_px": args.min_crop_side_px,
        "logical_row_count": len(logical_rows),
        "outlined_pair_rows": mode_counts.get(OUTLINED_MODE, 0),
        "full_image_fallback_rows": mode_counts.get(NO_PAIR_FALLBACK_MODE, 0) + mode_counts.get(VISUAL_FALLBACK_MODE, 0),
        "no_pair_terminal_relations": no_pair_fallback_relations,
        "visual_usability_fallback_relations": visual_fallback_relations,
        "rejected_too_small_candidates": rejected_too_small,
        "replacement_candidates_used": replacements_used,
        "total_verifier_rows": len(logical_rows),
        "verification_mode_counts": dict(sorted(mode_counts.items())),
        "relation_count": len(relation_counts),
        "image_group_count": len(image_counts),
        "configured_shards": args.configured_shards,
        "active_shards": active_shards,
        "relation_row_counts": dict(sorted(relation_counts.items())),
        "image_row_counts": dict(sorted(image_counts.items())),
        "config_fingerprint": fingerprint,
        "fingerprint_payload": fingerprint_payload,
    }

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    output_jsonl.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in logical_rows), encoding="utf-8")
    summary_json.parent.mkdir(parents=True, exist_ok=True)
    summary_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")

    print("=" * 96)
    print("STAGE05_MANIFEST_STATUS=passed")
    print(f"LOGICAL_ROWS={len(logical_rows)}")
    print(f"RELATIONS={len(relation_counts)}")
    print(f"REJECTED_TOO_SMALL={rejected_too_small}")
    print(f"REPLACEMENTS_USED={replacements_used}")
    print(f"VISUAL_FALLBACK_RELATIONS={visual_fallback_relations}")
    print(f"CONFIG_FINGERPRINT={fingerprint}")
    print(f"OUTPUT_JSONL={output_jsonl}")
    print(f"SUMMARY_JSON={summary_json}")
    print("=" * 96)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
