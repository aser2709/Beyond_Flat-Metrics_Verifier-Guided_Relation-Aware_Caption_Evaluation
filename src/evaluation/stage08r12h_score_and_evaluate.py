#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import rankdata

MARKER = "stage08r12a_v5_relation_augmented_generator"
EPS = 1e-12
METRICS = ["raw_itc", "raw_itm", "raw_itc_itm"]
VARIANTS = [
    "BASE_RAW_NO_RELATION_INSERTION",
    "RELATION_INSERTED_RAW_NO_SIGNAL",
    "LOCKED_BOTH_STRONG_B020_G010",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Apply locked Stage 08R12F formula and evaluate Pascal or SugarCrepe.")
    p.add_argument("--dataset", required=True)
    p.add_argument("--eval-mode", required=True, choices=["pascal", "sugarcrepe"])
    p.add_argument("--base-json", required=True, type=Path)
    p.add_argument("--aug-json", required=True, type=Path)
    p.add_argument("--relation-map", required=True, type=Path)
    p.add_argument("--relation-row-map", required=True, type=Path)
    p.add_argument("--canonical-qwen-jsonl", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    return p.parse_args()


def load_rows(path: Path) -> dict[str, dict[str, Any]]:
    obj = json.load(path.open(encoding="utf-8"))
    if isinstance(obj, list):
        return {str(i): row for i, row in enumerate(obj)}
    if isinstance(obj, dict):
        return {str(k): v for k, v in obj.items()}
    raise TypeError(type(obj))


def key_sort(value: str) -> tuple[int, Any]:
    return (0, int(value)) if str(value).isdigit() else (1, str(value))


def to_int_id2info(id2info: dict[str, Any]) -> dict[int, dict[str, Any]]:
    out: dict[int, dict[str, Any]] = {}
    for key, value in (id2info or {}).items():
        ikey = int(key)
        node = dict(value)
        node["children"] = [int(x) for x in node.get("children", [])]
        if node.get("parent") is not None:
            try:
                node["parent"] = int(node["parent"])
            except Exception:
                pass
        out[ikey] = node
    return out


def calculate_tree_t2i(global_score: float, similarities: list[float], phrase_ids: list[int], alpha: float = 0.5) -> float:
    values: list[float] = []
    for phrase_id in sorted(set(phrase_ids)):
        group = [float(score) for score, pid in zip(similarities, phrase_ids) if int(pid) == int(phrase_id)]
        if len(group) > 1:
            values.append(alpha * group[0] + (1 - alpha) * sum(group[1:]) / (len(group) - 1))
        elif group:
            values.append(group[0])
    return alpha * float(global_score) + (1 - alpha) * (sum(values) / len(values) if values else 0.0)


def add_sim_to_id2info(similarities: list[float], grounded_seg_idxs: list[list[int]], id2info: dict[int, dict[str, Any]]) -> dict[int, dict[str, Any]]:
    seg_to_scores: dict[int, list[float]] = defaultdict(list)
    for local_pos, segs in enumerate(grounded_seg_idxs):
        for seg in segs:
            seg_to_scores[int(seg)].append(float(similarities[local_pos + 1]))
    for node in id2info.values():
        node["sim_score"] = 0.0
    id2info[-1]["sim_score"] = float(similarities[0])
    for seg, values in seg_to_scores.items():
        if seg in id2info:
            id2info[seg]["sim_score"] = sum(values) / len(values)
    return id2info


def calculate_total_confidence_saliency(
    id2info: dict[int, dict[str, Any]],
    node_id: int,
    alpha: float = 0.5,
    current_depth: int = 0,
    max_depth: int = 10,
    with_root: bool = True,
) -> float:
    node = id2info[node_id]
    sim = float(node.get("sim_score", 0.0))
    saliency = float(node.get("saliency_weight", 0.0))
    children = [int(x) for x in node.get("children", []) if int(x) in id2info]
    if current_depth >= max_depth or not children:
        return saliency * sim
    child_values = [
        calculate_total_confidence_saliency(
            id2info, child, alpha=alpha, current_depth=int(node.get("depth", 0)), max_depth=max_depth
        )
        for child in children
    ]
    avg_child = sum(child_values) / len(child_values) if child_values else 0.0
    if with_root is False and current_depth == 0:
        return avg_child
    return saliency * (alpha * sim + (1 - alpha) * avg_child)


def raw_vectors(row: dict[str, Any]) -> tuple[list[float], list[float]]:
    # Raw-only lock: never read fid_geom or fid_depth.
    itc = row.get("itc_blip", row.get("itc"))
    itm = row.get("itm_blip", row.get("itm"))
    if not isinstance(itc, list) or not isinstance(itm, list):
        raise RuntimeError("Missing raw ITC/ITM arrays")
    return [float(x) for x in itc], [float(x) for x in itm]


def score_one_raw(row: dict[str, Any]) -> dict[str, float]:
    itc, itm = raw_vectors(row)
    phrase_ids = [int(x) for x in row.get("phrase_ids", [])]
    grounded_phrase_idxs = [int(x) for x in row.get("grounded_phrase_idxs", [])]
    grounded_seg_idxs = [[int(x) for x in segs] for segs in row.get("grounded_seg_idxs", [])]
    if len(itc) != len(grounded_seg_idxs) + 1 or len(itm) != len(grounded_seg_idxs) + 1:
        raise RuntimeError(f"Raw array contract failed: itc={len(itc)} itm={len(itm)} grounded={len(grounded_seg_idxs)}")

    id2info = to_int_id2info(row.get("id2info", {}))
    saliency_weights = np.nan_to_num(np.asarray(row.get("saliency_weights", []), dtype=float)).tolist()
    for node_id in id2info:
        if node_id == -1:
            id2info[node_id]["saliency_weight"] = 1.0
        elif 0 <= node_id < len(saliency_weights):
            id2info[node_id]["saliency_weight"] = float(saliency_weights[node_id])
        else:
            id2info[node_id]["saliency_weight"] = 0.0

    empty_positions = [x for x in range(len(phrase_ids)) if x not in grounded_phrase_idxs]
    t2i_itc = itc[1:].copy()
    t2i_itm = itm[1:].copy()
    for position in sorted(empty_positions):
        t2i_itc.insert(position, 0.0)
        t2i_itm.insert(position, 0.0)

    itc_t2i = calculate_tree_t2i(itc[0], t2i_itc, phrase_ids)
    itm_t2i = calculate_tree_t2i(itm[0], t2i_itm, phrase_ids)
    max_depth = max((int(node.get("depth", 0)) for node in id2info.values()), default=0)

    import copy
    itc_tree = add_sim_to_id2info(itc, grounded_seg_idxs, copy.deepcopy(id2info))
    itm_tree = add_sim_to_id2info(itm, grounded_seg_idxs, copy.deepcopy(id2info))
    itc_i2t = calculate_total_confidence_saliency(itc_tree, -1, max_depth=max_depth)
    itm_i2t = calculate_total_confidence_saliency(itm_tree, -1, max_depth=max_depth)
    return {
        "raw_itc": itc_t2i + itc_i2t,
        "raw_itm": itm_t2i + itm_i2t,
        "raw_itc_itm": itc_t2i + itm_t2i + itc_i2t + itm_i2t,
    }


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line.strip():
                obj = json.loads(line)
                if isinstance(obj, dict):
                    rows.append(obj)
    return rows


def walk_dicts(obj: Any):
    if isinstance(obj, dict):
        yield obj
        for value in obj.values():
            yield from walk_dicts(value)
    elif isinstance(obj, list):
        for value in obj:
            yield from walk_dicts(value)


def first_value(obj: dict[str, Any], keys: list[str]) -> Any:
    for d in walk_dicts(obj):
        lower = {k.lower(): k for k in d}
        for key in keys:
            real = lower.get(key.lower())
            if real is not None and d.get(real) not in (None, ""):
                return d[real]
    return None


def extract_uid(obj: dict[str, Any]) -> str:
    value = first_value(obj, ["canonical_candidate_uid", "candidate_uid", "relation_candidate_uid", "uid"])
    return str(value or "").strip()


def relation_from_uid(uid: str) -> str:
    return uid.split("__rank_", 1)[0] if "__rank_" in uid else uid


def extract_relation_id(obj: dict[str, Any], uid: str) -> str:
    value = first_value(obj, ["relation_id", "rel_id", "relation_key"])
    return str(value or relation_from_uid(uid)).strip()


def extract_decision(obj: dict[str, Any]) -> str:
    value = first_value(obj, ["binary_decision", "final_decision", "decision", "verifier_decision", "answer", "verdict", "relation_status"])
    text = str(value or "").strip().upper()
    if re.search(r"\bYES\b", text) or text in {"TRUE", "CONFIRMED", "MATCHED"}:
        return "YES"
    if re.search(r"\bNO\b", text) or text in {"FALSE", "REJECTED", "CONTRADICTED", "NOT_CONFIRMED"}:
        return "NO"
    return "UNKNOWN"


def probability(value: Any) -> float | None:
    try:
        number = float(value)
    except Exception:
        return None
    if not math.isfinite(number):
        return None
    return max(0.0, min(1.0, number))


def extract_p_yes(obj: dict[str, Any], decision: str) -> float:
    p = probability(first_value(obj, ["yes_probability", "prob_yes", "p_yes", "yes_prob", "qwen_yes_probability", "group_mean_yes_probability"]))
    if p is not None:
        return p
    p_no = probability(first_value(obj, ["no_probability", "prob_no", "p_no", "no_prob", "qwen_no_probability"]))
    if p_no is not None:
        return 1.0 - p_no
    confidence = probability(first_value(obj, ["decision_confidence", "confidence"]))
    if confidence is not None:
        return confidence if decision == "YES" else 1.0 - confidence if decision == "NO" else 0.5
    return 1.0 if decision == "YES" else 0.0 if decision == "NO" else 0.5


def rank_from_uid(uid: str) -> int:
    match = re.search(r"__rank_(\d+)", uid)
    return int(match.group(1)) if match else 999


def load_relation_map(path: Path) -> tuple[dict[tuple[int, str], dict[str, Any]], dict[int, list[dict[str, Any]]]]:
    by_key: dict[tuple[int, str], dict[str, Any]] = {}
    by_idx: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in read_jsonl(path):
        idx = int(row["idx"])
        uid = str(row.get("candidate_uid", ""))
        by_key[(idx, uid)] = row
        by_idx[idx].append(row)
    return by_key, by_idx


def load_relation_row_map(path: Path) -> dict[str, int]:
    out: dict[str, int] = {}
    for row in read_jsonl(path):
        out[str(row["relation_id"])] = int(row["idx"])
    return out


def synthetic_nodes(row: dict[str, Any]) -> list[dict[str, Any]]:
    nodes = []
    for node_id, node in (row.get("id2info") or {}).items():
        if isinstance(node, dict) and node.get("source") == MARKER:
            nodes.append({"node_id": int(node_id), **node})
    return nodes


def build_all_no_by_row(canonical_path: Path, relation_row_map: dict[str, int]) -> tuple[dict[int, list[dict[str, Any]]], dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    counts = defaultdict(int)
    for obj in read_jsonl(canonical_path):
        uid = extract_uid(obj)
        rid = extract_relation_id(obj, uid)
        decision = extract_decision(obj)
        p_yes = extract_p_yes(obj, decision)
        grouped[rid].append({"decision": decision, "p_yes": p_yes, "p_no": 1.0 - p_yes, "uid": uid})
        counts[decision] += 1

    by_row: dict[int, list[dict[str, Any]]] = defaultdict(list)
    unresolved = 0
    for rid, records in grouped.items():
        recognized = [r for r in records if r["decision"] in {"YES", "NO"}]
        all_no = bool(recognized) and len(recognized) == len(records) and all(r["decision"] == "NO" for r in recognized)
        if not all_no:
            continue
        idx = relation_row_map.get(rid)
        if idx is None:
            unresolved += 1
            continue
        by_row[idx].append({
            "relation_id": rid,
            "max_p_no": max(r["p_no"] for r in records),
            "candidate_count": len(records),
        })
    audit = {
        "canonical_rows": sum(len(x) for x in grouped.values()),
        "canonical_relations": len(grouped),
        "decision_counts": dict(counts),
        "all_no_relations_mapped": sum(len(x) for x in by_row.values()),
        "all_no_relations_unresolved": unresolved,
    }
    return by_row, audit


def human_scalar(row: dict[str, Any]) -> float:
    value = row.get("human_score", row.get("score", 0))
    if isinstance(value, list):
        return float(value[0]) if value else 0.0
    return float(value)


def category_name(value: Any) -> str:
    text = str(value).strip().upper()
    aliases = {"1": "HC", "2": "HI", "3": "HM", "4": "MM"}
    return aliases.get(text, text if text in {"HC", "HI", "HM", "MM"} else text)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def evaluate_pascal(row_records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if len(row_records) % 2:
        raise RuntimeError("Pascal row count must be even")
    expected = {"HC": 59.3, "HI": 99.9, "HM": 97.6, "MM": 77.9}

    def preferred(pair_a: dict[str, Any], pair_b: dict[str, Any], zero_means_first: bool):
        label_a = int(round(human_scalar(pair_a["base_row"])))
        label_b = int(round(human_scalar(pair_b["base_row"])))
        if label_a != label_b or label_a not in {0, 1}:
            raise RuntimeError(f"Invalid duplicated Pascal label: {label_a}, {label_b}")
        first_is_preferred = (label_a == 0) if zero_means_first else (label_a == 1)
        return (pair_a, pair_b) if first_is_preferred else (pair_b, pair_a)

    def baseline_profile(zero_means_first: bool) -> dict[str, float]:
        counts = defaultdict(lambda: [0, 0])
        for i in range(0, len(row_records), 2):
            a, b = row_records[i], row_records[i + 1]
            pref, other = preferred(a, b, zero_means_first)
            cat = category_name(a["base_row"].get("category", ""))
            counts[cat][0] += int(pref["BASE_RAW_NO_RELATION_INSERTION"]["raw_itc_itm"] > other["BASE_RAW_NO_RELATION_INSERTION"]["raw_itc_itm"])
            counts[cat][1] += 1
        return {cat: 100.0 * correct / total for cat, (correct, total) in counts.items() if total}

    profiles = {True: baseline_profile(True), False: baseline_profile(False)}
    errors = {
        mode: sum(abs(profile.get(cat, -999.0) - target) for cat, target in expected.items())
        for mode, profile in profiles.items()
    }
    zero_means_first = min(errors, key=errors.get)
    chosen_profile = profiles[zero_means_first]
    max_abs_error = max(abs(chosen_profile.get(cat, -999.0) - target) for cat, target in expected.items())
    if max_abs_error > 0.25:
        raise RuntimeError(
            f"Could not reproduce locked Pascal baseline protocol. chosen={chosen_profile} expected={expected} max_abs_error={max_abs_error}"
        )

    accum = defaultdict(lambda: {"correct": 0, "ties": 0, "total": 0})
    for i in range(0, len(row_records), 2):
        a, b = row_records[i], row_records[i + 1]
        pref, other = preferred(a, b, zero_means_first)
        category = category_name(a["base_row"].get("category", ""))
        if category not in {"HC", "HI", "HM", "MM"}:
            raise RuntimeError(f"Unexpected Pascal category: {category!r}")
        for metric in METRICS:
            for variant in VARIANTS:
                margin = pref[variant][metric] - other[variant][metric]
                rec = accum[(metric, variant, category)]
                rec["correct"] += int(margin > 0.0)
                rec["ties"] += int(abs(margin) <= EPS)
                rec["total"] += 1

    output = []
    for (metric, variant, category), values in sorted(accum.items()):
        output.append({
            "metric": metric,
            "variant": variant,
            "category": category,
            **values,
            "value": 100.0 * values["correct"] / values["total"],
        })
    grouped = defaultdict(dict)
    for row in output:
        grouped[(row["metric"], row["variant"])][row["category"]] = row["value"]
    for (metric, variant), categories in sorted(grouped.items()):
        output.append({
            "metric": metric,
            "variant": variant,
            "category": "LOCAL_MEAN",
            "correct": "",
            "ties": "",
            "total": "",
            "value": float(np.mean([categories[x] for x in ["HC", "HI", "HM", "MM"]])),
        })
    audit = {
        "zero_means_first": zero_means_first,
        "candidate_profiles": {str(k): v for k, v in profiles.items()},
        "chosen_baseline_profile": chosen_profile,
        "baseline_protocol_max_abs_error": max_abs_error,
        "pairs": len(row_records) // 2,
    }
    return output, audit


def signed_rank_biserial(margins: list[float]) -> dict[str, Any]:
    nonzero = [float(x) for x in margins if abs(float(x)) > EPS]
    ties = len(margins) - len(nonzero)
    if not nonzero:
        return {"r_rb": 0.0, "w_plus": 0.0, "w_minus": 0.0, "positive_pairs": 0, "negative_pairs": 0, "ties": ties}
    ranks = rankdata(np.abs(nonzero), method="average")
    w_plus = float(sum(rank for rank, margin in zip(ranks, nonzero) if margin > 0))
    w_minus = float(sum(rank for rank, margin in zip(ranks, nonzero) if margin < 0))
    denom = w_plus + w_minus
    return {
        "r_rb": (w_plus - w_minus) / denom if denom else 0.0,
        "w_plus": w_plus,
        "w_minus": w_minus,
        "positive_pairs": sum(x > 0 for x in nonzero),
        "negative_pairs": sum(x < 0 for x in nonzero),
        "ties": ties,
    }


def explicit_correctness(row: dict[str, Any]) -> str:
    for key in ["label", "is_correct", "correct", "caption_label", "target", "gold"]:
        if key not in row:
            continue
        value = row[key]
        if isinstance(value, bool):
            return "correct" if value else "wrong"
        text = str(value).strip().lower()
        if text in {"1", "true", "correct", "positive", "pos", "right", "real"}:
            return "correct"
        if text in {"0", "false", "wrong", "negative", "neg", "incorrect", "foil"}:
            return "wrong"
    return ""


def evaluate_sugarcrepe(row_records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if len(row_records) % 2:
        raise RuntimeError("SugarCrepe row count must be even")
    margins = defaultdict(list)
    explicit_pairs = 0
    fallback_pairs = 0
    for i in range(0, len(row_records), 2):
        a, b = row_records[i], row_records[i + 1]
        la = explicit_correctness(a["base_row"])
        lb = explicit_correctness(b["base_row"])
        if la == "correct" and lb == "wrong":
            correct, wrong = a, b
            explicit_pairs += 1
        elif lb == "correct" and la == "wrong":
            correct, wrong = b, a
            explicit_pairs += 1
        else:
            correct, wrong = a, b
            fallback_pairs += 1
        for metric in METRICS:
            for variant in VARIANTS:
                margins[(metric, variant)].append(correct[variant][metric] - wrong[variant][metric])

    output = []
    for (metric, variant), values in sorted(margins.items()):
        stats = signed_rank_biserial(values)
        wins = stats["positive_pairs"]
        losses = stats["negative_pairs"]
        output.append({
            "metric": metric,
            "variant": variant,
            **stats,
            "pairs": len(values),
            "pair_concordance": (wins - losses) / len(values) if values else 0.0,
            "mean_margin": float(np.mean(values)) if values else 0.0,
            "median_margin": float(np.median(values)) if values else 0.0,
        })

    baseline_primary = next(
        row for row in output
        if row["metric"] == "raw_itc_itm" and row["variant"] == "BASE_RAW_NO_RELATION_INSERTION"
    )
    audit = {
        "pairs": len(row_records) // 2,
        "explicitly_labeled_pairs": explicit_pairs,
        "fallback_correct_first_pairs": fallback_pairs,
        "baseline_primary_positive_pairs": baseline_primary["positive_pairs"],
        "expected_historical_baseline_positive_pairs": 609,
        "historical_baseline_match": baseline_primary["positive_pairs"] == 609,
    }
    if baseline_primary["positive_pairs"] != 609:
        raise RuntimeError(
            f"SugarCrepe baseline protocol mismatch: got {baseline_primary['positive_pairs']}/768, expected 609/768"
        )
    return output, audit


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for path in [args.base_json, args.aug_json, args.relation_map, args.relation_row_map, args.canonical_qwen_jsonl]:
        if not path.is_file():
            raise FileNotFoundError(path)

    base = load_rows(args.base_json)
    aug = load_rows(args.aug_json)
    if set(base) != set(aug):
        raise RuntimeError(f"Base/aug key mismatch: base={len(base)} aug={len(aug)} common={len(set(base)&set(aug))}")

    relation_lookup, _ = load_relation_map(args.relation_map)
    relation_row_map = load_relation_row_map(args.relation_row_map)
    all_no_by_row, qwen_audit = build_all_no_by_row(args.canonical_qwen_jsonl, relation_row_map)
    if qwen_audit["all_no_relations_unresolved"] != 0:
        raise RuntimeError(
            f"All-NO Qwen relations without a row mapping: {qwen_audit['all_no_relations_unresolved']}"
        )

    records: list[dict[str, Any]] = []
    for key in sorted(base, key=key_sort):
        idx = int(key)
        base_row = base[key]
        aug_row = aug[key]
        base_scores = score_one_raw(base_row)
        aug_scores = score_one_raw(aug_row)
        nodes = synthetic_nodes(aug_row)
        q_values = []
        rank_weights = []
        node_map_hits = 0
        for node in nodes:
            uid = str(node.get("candidate_uid", ""))
            meta = relation_lookup.get((idx, uid))
            if meta:
                node_map_hits += 1
                q_values.append(float(meta.get("yes_probability", 1.0)))
                rank = int(meta.get("candidate_rank", rank_from_uid(uid)))
            else:
                q_values.append(1.0)
                rank = rank_from_uid(uid)
            rank_weights.append(max(0.25, 1.0 - min(rank, 10) / 10.0))
        c_yes = (sum(q_values) / len(q_values)) * (sum(rank_weights) / len(rank_weights)) if q_values else 0.0
        all_no = all_no_by_row.get(idx, [])
        c_no = max((x["max_p_no"] for x in all_no), default=0.0)
        records.append({
            "key": key,
            "idx": idx,
            "base_row": base_row,
            "aug_row": aug_row,
            "base_scores": base_scores,
            "aug_scores": aug_scores,
            "nodes": nodes,
            "node_map_hits": node_map_hits,
            "c_yes": c_yes,
            "c_no": c_no,
            "all_no_relations": all_no,
        })

    residual_scales: dict[str, float] = {}
    for metric in METRICS:
        positives = [
            max(0.0, rec["aug_scores"][metric] - rec["base_scores"][metric])
            for rec in records
            if rec["nodes"] and rec["aug_scores"][metric] - rec["base_scores"][metric] > EPS
        ]
        residual_scales[metric] = float(np.median(positives)) if positives else 0.001

    row_output = []
    evaluation_records = []
    for rec in records:
        variants = {
            "BASE_RAW_NO_RELATION_INSERTION": {},
            "RELATION_INSERTED_RAW_NO_SIGNAL": {},
            "LOCKED_BOTH_STRONG_B020_G010": {},
        }
        flat = {
            "idx": rec["idx"],
            "candidate": rec["base_row"].get("candidate", rec["base_row"].get("caption", "")),
            "image_path": rec["base_row"].get("image_path", rec["base_row"].get("image", "")),
            "human_score": json.dumps(rec["base_row"].get("human_score", "")),
            "category": rec["base_row"].get("category", ""),
            "relation_nodes": len(rec["nodes"]),
            "relation_nodes_in_map": rec["node_map_hits"],
            "c_yes": rec["c_yes"],
            "c_no": rec["c_no"],
            "all_no_relation_count": len(rec["all_no_relations"]),
        }
        for metric in METRICS:
            b = rec["base_scores"][metric]
            a = rec["aug_scores"][metric]
            r_pos = max(0.0, a - b)
            scale = residual_scales[metric]
            boost = 0.20 * rec["c_yes"] * scale
            penalty = 0.10 * rec["c_no"] * scale
            locked = b + r_pos + boost - penalty
            variants["BASE_RAW_NO_RELATION_INSERTION"][metric] = b
            variants["RELATION_INSERTED_RAW_NO_SIGNAL"][metric] = a
            variants["LOCKED_BOTH_STRONG_B020_G010"][metric] = locked
            flat.update({
                f"base_{metric}": b,
                f"relation_inserted_{metric}": a,
                f"residual_pos_{metric}": r_pos,
                f"residual_scale_{metric}": scale,
                f"boost_{metric}": boost,
                f"penalty_{metric}": penalty,
                f"locked_{metric}": locked,
                f"locked_delta_vs_base_{metric}": locked - b,
            })
        row_output.append(flat)
        evaluation_records.append({"base_row": rec["base_row"], **variants})

    if any(row["relation_nodes"] != row["relation_nodes_in_map"] for row in row_output):
        bad = sum(row["relation_nodes"] != row["relation_nodes_in_map"] for row in row_output)
        raise RuntimeError(f"Synthetic relation nodes missing from relation map: {bad} rows")

    if args.eval_mode == "pascal":
        eval_rows, eval_audit = evaluate_pascal(evaluation_records)
        eval_filename = "pascal_locked_results.csv"
    else:
        eval_rows, eval_audit = evaluate_sugarcrepe(evaluation_records)
        eval_filename = "sugarcrepe_rank_biserial_results.csv"

    write_csv(args.output_dir / "locked_row_scores.csv", row_output)
    write_csv(args.output_dir / eval_filename, eval_rows)
    (args.output_dir / "locked_results.json").write_text(json.dumps(eval_rows, indent=2, sort_keys=True), encoding="utf-8")

    summary = {
        "dataset": args.dataset,
        "eval_mode": args.eval_mode,
        "formula_name": "BOTH_STRONG_B020_G010",
        "formula": "S = B + max(0,A-B) + 0.20*C_yes*residual_scale - 0.10*C_no*residual_scale",
        "raw_only_rule": "Use only itc_blip/itm_blip, fallback itc/itm; exclude fid_geom and fid_depth.",
        "base_rows": len(base),
        "aug_rows": len(aug),
        "rows_with_relation_nodes": sum(bool(rec["nodes"]) for rec in records),
        "relation_nodes": sum(len(rec["nodes"]) for rec in records),
        "residual_scales": residual_scales,
        "qwen_audit": qwen_audit,
        "evaluation_audit": eval_audit,
        "results_file": str(args.output_dir / eval_filename),
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")

    report = [
        f"DATASET={args.dataset}",
        "FORMULA=BOTH_STRONG_B020_G010",
        f"BASE_ROWS={len(base)}",
        f"AUG_ROWS={len(aug)}",
        f"ROWS_WITH_RELATION_NODES={summary['rows_with_relation_nodes']}",
        f"RELATION_NODES={summary['relation_nodes']}",
        f"RESIDUAL_SCALES={json.dumps(residual_scales, sort_keys=True)}",
        f"EVALUATION_AUDIT={json.dumps(eval_audit, sort_keys=True)}",
        "",
    ]
    for row in eval_rows:
        report.append(json.dumps(row, sort_keys=True))
    (args.output_dir / "REPORT.txt").write_text("\n".join(report) + "\n", encoding="utf-8")

    print(json.dumps(summary, indent=2, sort_keys=True))
    print("SCORE_AND_EVALUATE_STATUS=PASS")


if __name__ == "__main__":
    main()
