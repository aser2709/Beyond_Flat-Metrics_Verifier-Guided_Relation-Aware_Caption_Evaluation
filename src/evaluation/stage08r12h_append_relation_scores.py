#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

# Match the recovered frozen R12A-V5 import order using packaged dependencies.
_REPO_ROOT = Path(__file__).resolve().parents[2]
_RUNTIME_ROOT = Path(
    os.environ.get("HIFI_RUNTIME_ROOT", str(_REPO_ROOT / "src" / "hifi_runtime"))
).expanduser()
_LAVIS_ROOT = Path(
    os.environ.get("MODIFIED_LAVIS_ROOT", str(_REPO_ROOT / "third_party" / "lavis_patch"))
).expanduser()
for _path in reversed([str(_RUNTIME_ROOT), str(_LAVIS_ROOT)]):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import numpy as np
import torch
from PIL import Image
from lavis.models import load_model_and_preprocess

MARKER = "stage08r12a_v5_relation_augmented_generator"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Append R12 relation crop/phrase raw BLIP scores to an existing raw HiFi JSON.")
    p.add_argument("--base-json", required=True, type=Path)
    p.add_argument("--relation-map", required=True, type=Path)
    p.add_argument("--output-json", required=True, type=Path)
    p.add_argument("--audit-json", required=True, type=Path)
    p.add_argument("--model-type", default="vg_dense", choices=["pretrain", "vg_dense", "coco"])
    p.add_argument("--total-parts", type=int, default=1)
    p.add_argument("--cur-part", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--allowed-indices", default="", help="Comma-separated base row keys; optional parity/debug subset.")
    return p.parse_args()


def norm_text(value: Any) -> str:
    text = str(value or "").strip().lower().replace("-", " ")
    return re.sub(r"\s+", " ", text)


def key_sort(value: str) -> tuple[int, Any]:
    return (0, int(value)) if str(value).isdigit() else (1, str(value))


def load_base(path: Path) -> dict[str, dict[str, Any]]:
    obj = json.load(path.open(encoding="utf-8"))
    if isinstance(obj, list):
        return {str(i): row for i, row in enumerate(obj)}
    if isinstance(obj, dict):
        return {str(k): v for k, v in obj.items()}
    raise TypeError(type(obj))


def load_relation_map(path: Path) -> dict[int, list[dict[str, Any]]]:
    by_idx: dict[int, list[dict[str, Any]]] = {}
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            idx = int(row["idx"])
            crop = Path(str(row.get("crop_path", "")))
            if not crop.is_file():
                raise FileNotFoundError(f"Missing relation crop at map line {line_no}: {crop}")
            by_idx.setdefault(idx, []).append(row)
    return by_idx


def ensure_list(row: dict[str, Any], key: str, fallback: str | None = None) -> list[Any]:
    if key in row and isinstance(row[key], list):
        row[key] = list(row[key])
        return row[key]
    if fallback and isinstance(row.get(fallback), list):
        row[key] = list(row[fallback])
        return row[key]
    row[key] = []
    return row[key]


def reserve_score_slot(row: dict[str, Any], itc_placeholder: float = 0.0, itm_placeholder: float = 0.0) -> int:
    raw_itc = ensure_list(row, "itc", "itc_blip")
    raw_itm = ensure_list(row, "itm", "itm_blip")
    ensure_list(row, "itc_blip", "itc")
    ensure_list(row, "itm_blip", "itm")
    score_index = len(raw_itc)
    for key, value in [
        ("itc", itc_placeholder), ("itc_blip", itc_placeholder),
        ("itm", itm_placeholder), ("itm_blip", itm_placeholder),
    ]:
        ensure_list(row, key).append(value)
    for key, value in [
        ("itc_fid_geom", itc_placeholder), ("itc_fid_depth", itc_placeholder),
        ("itm_fid_geom", itm_placeholder), ("itm_fid_depth", itm_placeholder),
    ]:
        if key in row and isinstance(row[key], list):
            row[key] = list(row[key])
            row[key].append(value)
    return score_index


def set_score(row: dict[str, Any], score_index: int, itc: float, itm: float) -> None:
    for key, value in [
        ("itc", itc), ("itc_blip", itc),
        ("itm", itm), ("itm_blip", itm),
        ("itc_fid_geom", itc), ("itc_fid_depth", itc),
        ("itm_fid_geom", itm), ("itm_fid_depth", itm),
    ]:
        if key in row and isinstance(row[key], list):
            if score_index >= len(row[key]):
                raise RuntimeError(f"Reserved score index {score_index} missing in {key}")
            row[key][score_index] = float(value)


def choose_segment_id(id2info: dict[str, Any]) -> int:
    ids: list[int] = []
    for key in id2info:
        try:
            value = int(key)
        except Exception:
            continue
        if value >= 0:
            ids.append(value)
    return max(ids) + 1 if ids else 0


def append_debug_placeholders(row: dict[str, Any], old_grounded_count: int) -> None:
    # Preserve local debug-array alignment where practical. These fields are excluded from the locked formula.
    for key, value in list(row.items()):
        if not key.startswith("jigsaw_") or not isinstance(value, list):
            continue
        if len(value) != old_grounded_count:
            continue
        if value and all(isinstance(x, bool) for x in value):
            placeholder: Any = False
        elif value and all(isinstance(x, (int, float)) or x is None for x in value):
            placeholder = None
        elif "mode" in key or "type" in key or "source" in key or "reason" in key:
            placeholder = "r12_skip_jigsaw_synthetic_relation_slot"
        else:
            placeholder = None
        row[key] = list(value) + [placeholder]


def prepare_rows(
    base: dict[str, dict[str, Any]],
    relation_map: dict[int, list[dict[str, Any]]],
    selected_keys: list[str],
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    output: dict[str, dict[str, Any]] = {}
    tasks: list[dict[str, Any]] = []
    audit: dict[str, Any] = {
        "rows_in_part": len(selected_keys),
        "rows_with_map_entries": 0,
        "map_entries_seen": 0,
        "inserted_relation_tasks": 0,
        "skipped_already_grounded": 0,
        "skipped_missing_phrase_or_crop": 0,
    }

    for key in selected_keys:
        source_row = base[key]
        row = copy.deepcopy(source_row)
        output[key] = row
        try:
            idx = int(key)
        except Exception:
            continue
        entries = [dict(x) for x in relation_map.get(idx, [])]
        if not entries:
            continue
        audit["rows_with_map_entries"] += 1
        audit["map_entries_seen"] += len(entries)

        phrases = ensure_list(row, "phrases")
        phrase_ids = ensure_list(row, "phrase_ids")
        grounded_phrases = ensure_list(row, "grounded_phrases")
        grounded_phrase_idxs = ensure_list(row, "grounded_phrase_idxs")
        grounded_seg_idxs = ensure_list(row, "grounded_seg_idxs")
        saliency_weights = ensure_list(row, "saliency_weights")
        id2info_raw = row.get("id2info", {})
        if not isinstance(id2info_raw, dict):
            raise TypeError(f"Row {key}: id2info is not a dictionary")
        id2info = {str(k): copy.deepcopy(v) for k, v in id2info_raw.items()}
        row["id2info"] = id2info
        root = id2info.setdefault("-1", {"children": [], "depth": 0})
        root.setdefault("children", [])
        root.setdefault("depth", 0)

        raw_itc = row.get("itc_blip", row.get("itc"))
        raw_itm = row.get("itm_blip", row.get("itm"))
        if not isinstance(raw_itc, list) or not isinstance(raw_itm, list):
            raise RuntimeError(f"Row {key}: missing raw ITC/ITM arrays")
        if len(raw_itc) != len(grounded_seg_idxs) + 1 or len(raw_itm) != len(grounded_seg_idxs) + 1:
            raise RuntimeError(
                f"Row {key}: baseline raw-array contract failed: itc={len(raw_itc)} itm={len(raw_itm)} grounded={len(grounded_seg_idxs)}"
            )

        phrase_lookup = {norm_text(p): i for i, p in enumerate(phrases)}
        next_phrase_id = (max(int(x) for x in phrase_ids) + 1) if phrase_ids else 0
        next_seg_id = choose_segment_id(id2info)
        default_sal = float(np.mean(np.asarray(saliency_weights, dtype=float))) if saliency_weights else 1.0
        root_area = int(root.get("area") or 0)

        for entry in entries:
            phrase = " ".join(str(entry.get("relation_phrase", "")).split())
            crop_path = str(entry.get("crop_path", ""))
            if not phrase or not Path(crop_path).is_file():
                audit["skipped_missing_phrase_or_crop"] += 1
                continue

            phrase_key = norm_text(phrase)
            if phrase_key in phrase_lookup:
                phrase_idx = phrase_lookup[phrase_key]
            else:
                phrase_idx = len(phrases)
                phrases.append(phrase)
                phrase_ids.append(next_phrase_id)
                next_phrase_id += 1
                phrase_lookup[phrase_key] = phrase_idx

            if phrase_idx in {int(x) for x in grounded_phrase_idxs}:
                audit["skipped_already_grounded"] += 1
                continue

            old_grounded_count = len(grounded_seg_idxs)
            grounded_position = len(grounded_phrases)
            grounded_phrases.append(phrase)
            grounded_phrase_idxs.append(int(phrase_idx))
            seg_id = next_seg_id
            next_seg_id += 1
            grounded_seg_idxs.append([seg_id])

            id2info[str(seg_id)] = {
                "children": [],
                "depth": int(root.get("depth", 0)) + 1,
                "area": root_area,
                "source": MARKER,
                "phrase": phrase,
                "relation_id": str(entry.get("relation_id", "")),
                "candidate_uid": str(entry.get("candidate_uid", "")),
                "crop_path": crop_path,
            }
            if seg_id not in root["children"]:
                root["children"].append(seg_id)
            while len(saliency_weights) <= seg_id:
                saliency_weights.append(default_sal)
            saliency_weights[seg_id] = default_sal

            append_debug_placeholders(row, old_grounded_count)
            score_index = reserve_score_slot(row)
            tasks.append({
                "row_key": key,
                "score_index": score_index,
                "grounded_position": grounded_position,
                "phrase": phrase,
                "crop_path": crop_path,
                "relation_id": str(entry.get("relation_id", "")),
                "candidate_uid": str(entry.get("candidate_uid", "")),
            })
            audit["inserted_relation_tasks"] += 1

    return output, tasks, audit


def score_tasks(tasks: list[dict[str, Any]], rows: dict[str, dict[str, Any]], model_type: str, batch_size: int) -> None:
    if not tasks:
        return
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device != "cuda":
        raise RuntimeError("CUDA is required for relation crop/phrase scoring")

    model, vis_processors, txt_processors = load_model_and_preprocess(
        name="blip2", model_type=model_type, is_eval=True, device=device
    )
    model.eval()

    started = time.time()
    with torch.no_grad():
        for start in range(0, len(tasks), batch_size):
            batch = tasks[start:start + batch_size]
            image_tensors = []
            text_inputs = []
            for task in batch:
                image = Image.open(task["crop_path"]).convert("RGB")
                image_tensors.append(vis_processors["eval"](image).unsqueeze(0))
                text_inputs.append(txt_processors["eval"](task["phrase"]))

            image_tensor = torch.vstack(image_tensors).to(device)
            image_features = model.extract_image_features_yzw({"image": image_tensor})
            text_features = model.extract_text_features_yzw({"image": [], "text_input": text_inputs})

            text_proj = text_features["text_embeds_proj"][:, 0, :].unsqueeze(2)
            image_proj = image_features["image_embeds_proj"]
            itc = torch.bmm(image_proj, text_proj).squeeze(2).max(dim=1)[0]

            itm_output = model.compute_itm_yzw(
                image_inputs=image_features["vit_feat"].to(model.device),
                text_ids=text_features["text_ids"],
                text_atts=text_features["text_atts"],
            ).float()
            itm = torch.nn.functional.softmax(itm_output, dim=1)[:, 1]

            itc_values = itc.detach().cpu().tolist()
            itm_values = itm.detach().cpu().tolist()
            for task, itc_value, itm_value in zip(batch, itc_values, itm_values):
                set_score(rows[task["row_key"]], int(task["score_index"]), float(itc_value), float(itm_value))

            completed = min(start + len(batch), len(tasks))
            elapsed = time.time() - started
            rate = completed / elapsed if elapsed > 0 else 0.0
            remaining = (len(tasks) - completed) / rate if rate > 0 else math.inf
            print(
                f"[RTPT] relation scoring item={completed}/{len(tasks)} elapsed={elapsed:.1f}s "
                f"remaining={remaining:.1f}s",
                flush=True,
            )

    del model
    torch.cuda.empty_cache()


def validate_output(rows: dict[str, dict[str, Any]], tasks: list[dict[str, Any]]) -> dict[str, Any]:
    rows_with_nodes = 0
    nodes = 0
    contract_failures: list[dict[str, Any]] = []
    task_uids = {task["candidate_uid"] for task in tasks}
    found_uids: set[str] = set()

    for key, row in rows.items():
        synth_ids: set[int] = set()
        for node_id, node in (row.get("id2info") or {}).items():
            if isinstance(node, dict) and node.get("source") == MARKER:
                synth_ids.add(int(node_id))
                nodes += 1
                found_uids.add(str(node.get("candidate_uid", "")))
        if synth_ids:
            rows_with_nodes += 1
        grounded = row.get("grounded_seg_idxs", [])
        itc = row.get("itc_blip", row.get("itc", []))
        itm = row.get("itm_blip", row.get("itm", []))
        if len(itc) != len(grounded) + 1 or len(itm) != len(grounded) + 1:
            contract_failures.append({"row_key": key, "itc": len(itc), "itm": len(itm), "grounded": len(grounded)})
        sal = row.get("saliency_weights", [])
        if any(seg_id >= len(sal) for seg_id in synth_ids):
            contract_failures.append({"row_key": key, "reason": "synthetic_saliency_index_out_of_range"})

    missing_uids = sorted(task_uids - found_uids)
    if contract_failures or missing_uids:
        raise RuntimeError(f"Augmented output validation failed: contracts={len(contract_failures)} missing_uids={len(missing_uids)}")
    return {
        "rows_with_relation_nodes": rows_with_nodes,
        "relation_nodes": nodes,
        "raw_array_contract_failures": len(contract_failures),
        "task_candidate_uids": len(task_uids),
        "found_candidate_uids": len(found_uids),
    }


def main() -> None:
    args = parse_args()
    if args.total_parts <= 0 or not (0 <= args.cur_part < args.total_parts):
        raise ValueError("Invalid part configuration")
    for path in [args.base_json, args.relation_map]:
        if not path.is_file():
            raise FileNotFoundError(path)

    base = load_base(args.base_json)
    relation_map = load_relation_map(args.relation_map)
    keys = sorted(base, key=key_sort)

    if args.allowed_indices:
        allowed = {str(int(x.strip())) for x in args.allowed_indices.split(",") if x.strip()}
        keys = [key for key in keys if key in allowed]
    else:
        part_size = len(keys) // args.total_parts
        start = part_size * args.cur_part
        end = len(keys) if args.cur_part == args.total_parts - 1 else part_size * (args.cur_part + 1)
        keys = keys[start:end]

    rows, tasks, prep_audit = prepare_rows(base, relation_map, keys)
    score_tasks(tasks, rows, args.model_type, args.batch_size)
    validation = validate_output(rows, tasks)

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.audit_json.parent.mkdir(parents=True, exist_ok=True)
    with args.output_json.open("w", encoding="utf-8") as handle:
        json.dump(rows, handle, ensure_ascii=False, separators=(",", ":"))

    audit = {
        "base_json": str(args.base_json),
        "relation_map": str(args.relation_map),
        "output_json": str(args.output_json),
        "model_type": args.model_type,
        "total_parts": args.total_parts,
        "cur_part": args.cur_part,
        "allowed_indices": args.allowed_indices,
        **prep_audit,
        **validation,
    }
    args.audit_json.write_text(json.dumps(audit, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(audit, indent=2, sort_keys=True))
    print("APPEND_RELATION_SCORES_STATUS=PASS")


if __name__ == "__main__":
    main()
