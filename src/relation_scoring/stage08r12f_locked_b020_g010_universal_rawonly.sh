#!/usr/bin/env bash
set -Eeuo pipefail

# Universal raw-only locked scorer for Stage 08R12F-V2.
# Locked formula:
#   BOTH_STRONG_B020_G010
#
# For each metric M in {raw_itc, raw_itm, raw_itc_itm}:
#   B_i^M  = raw score from no-relation JSON
#   A_i^M  = raw score from relation-inserted JSON
#   R_i^+  = max(0, A_i^M - B_i^M)
#   C_yes  = mean(selected Qwen YES probability) * mean(rank_weight)
#   C_no   = max Qwen NO probability, ONLY for relations where all Stage06 candidates are NO
#   scale  = median positive R_i^+ among augmented rows for this metric/scope
#   S_i^M  = B_i^M + R_i^+ + 0.20*C_yes*scale - 0.10*C_no*scale
#
# Raw-only rule:
#   Uses itc_blip/itm_blip, fallback itc/itm.
#   Excludes fid_geom and fid_depth completely.

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/../.." && pwd -P)"
ROOT="${ROOT:-${HIFI_PIPELINE_WORKSPACE:-$REPO_ROOT}}"
DEV_ROOT="${DEV_ROOT:-${HIFI_OUTPUT_ROOT:-$REPO_ROOT/outputs}/relation_aware_hifi_v2_metric_development}"

DATASET="${DATASET:-generic}"
BASE_JSON="${BASE_JSON:-}"
AUG_JSON="${AUG_JSON:-}"
REL_MAP="${REL_MAP:-}"
QWEN_FULL_JSONL="${QWEN_FULL_JSONL:-}"
REFERENCE_JSON="${REFERENCE_JSON:-}"
EVAL_MODE="${EVAL_MODE:-auto}"       # auto | flickr_tau | pair_adjacent | none
POSITIVE_POSITION="${POSITIVE_POSITION:-first}"  # first | second, only for pair_adjacent
OUT_PARENT="${OUT_PARENT:-$DEV_ROOT}"

if [[ -z "$BASE_JSON" || ! -f "$BASE_JSON" ]]; then
  echo "ERROR: set BASE_JSON=/path/to/raw_no_relation.json"
  exit 1
fi
if [[ -z "$AUG_JSON" || ! -f "$AUG_JSON" ]]; then
  echo "ERROR: set AUG_JSON=/path/to/raw_with_relation_insertion.json"
  exit 1
fi
if [[ -z "$REL_MAP" || ! -f "$REL_MAP" ]]; then
  echo "ERROR: set REL_MAP=/path/to/relation_augment_map.jsonl"
  exit 1
fi
if [[ -z "$QWEN_FULL_JSONL" || ! -f "$QWEN_FULL_JSONL" ]]; then
  echo "ERROR: set QWEN_FULL_JSONL=/path/to/full_raw_qwen_output.jsonl"
  exit 1
fi
if [[ -n "$REFERENCE_JSON" && ! -f "$REFERENCE_JSON" ]]; then
  echo "ERROR: REFERENCE_JSON was set but does not exist: $REFERENCE_JSON"
  exit 1
fi

STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
OUT="$OUT_PARENT/stage08r12f_locked_b020_g010_${DATASET}_${STAMP}"
mkdir -p "$OUT"
exec > >(tee "$OUT/console.log") 2>&1
trap 'rc=$?; echo "STAGE08R12F_LOCKED_FAILED rc=$rc output=$OUT"; exit $rc' ERR

echo "============================================================"
echo "STAGE 08R12F LOCKED FORMULA — BOTH_STRONG_B020_G010"
echo "============================================================"
echo "DATASET=$DATASET"
echo "BASE_JSON=$BASE_JSON"
echo "AUG_JSON=$AUG_JSON"
echo "REL_MAP=$REL_MAP"
echo "QWEN_FULL_JSONL=$QWEN_FULL_JSONL"
echo "REFERENCE_JSON=$REFERENCE_JSON"
echo "EVAL_MODE=$EVAL_MODE"
echo "OUT=$OUT"
echo
echo "Raw-only rule: use itc_blip/itm_blip, fallback itc/itm. Exclude fid_geom/fid_depth."
echo

python3 - "$DATASET" "$BASE_JSON" "$AUG_JSON" "$REL_MAP" "$QWEN_FULL_JSONL" "$REFERENCE_JSON" "$EVAL_MODE" "$POSITIVE_POSITION" "$OUT" <<'PY'
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau

DATASET = sys.argv[1]
BASE_JSON = Path(sys.argv[2])
AUG_JSON = Path(sys.argv[3])
REL_MAP = Path(sys.argv[4])
QWEN_FULL_JSONL = Path(sys.argv[5])
REFERENCE_JSON_ARG = sys.argv[6]
REFERENCE_JSON = Path(REFERENCE_JSON_ARG) if REFERENCE_JSON_ARG else None
EVAL_MODE = sys.argv[7]
POSITIVE_POSITION = sys.argv[8]
OUT = Path(sys.argv[9])

MARKER = "stage08r12a_v5_relation_augmented_generator"
EPS = 1e-12


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_rows(path: Path):
    data = json.load(open(path, encoding="utf-8"))
    if isinstance(data, list):
        return {str(i): row for i, row in enumerate(data)}
    if isinstance(data, dict):
        return {str(k): v for k, v in data.items()}
    raise TypeError(type(data))


def norm_text(s):
    return " ".join(str(s or "").strip().split())


def human_values(row):
    hs = row.get("human_score", row.get("human_scores", row.get("score", 0.0)))
    if isinstance(hs, list):
        return [float(x) for x in hs]
    try:
        return [float(hs)]
    except Exception:
        return [0.0]


def human_avg(row):
    vals = human_values(row)
    return sum(vals) / len(vals) if vals else 0.0


def row_label(row):
    for k in ["label", "is_correct", "correct", "caption_label", "target", "gold"]:
        if k in row:
            v = row[k]
            if isinstance(v, bool):
                return "correct" if v else "wrong"
            s = str(v).strip().lower()
            if s in {"1", "true", "correct", "positive", "pos", "right", "real"}:
                return "correct"
            if s in {"0", "false", "wrong", "negative", "neg", "incorrect", "foil"}:
                return "wrong"
    return ""


def category_label(row, pair_index=None):
    for k in ["category", "pair_type", "type", "comparison_type", "hifi_category", "case_type", "split"]:
        if k in row and row[k] not in (None, ""):
            return str(row[k])
    if pair_index is not None:
        return "ALL"
    return "ALL"


def signature(row):
    return (
        os.path.basename(str(row.get("image_path", row.get("image", row.get("img_path", ""))))),
        norm_text(row.get("candidate", row.get("caption", row.get("text", "")))),
        tuple(round(float(x), 6) for x in human_values(row)),
    )


def build_sig_map(rows):
    m = defaultdict(list)
    for k, row in rows.items():
        m[signature(row)].append(k)
    return m


def key_sort(x):
    return int(x) if str(x).isdigit() else str(x)


def normalize_relation_id(value):
    s = str(value or "")
    # Candidate UIDs usually append "__rank_...." after the base relation id.
    if "__rank_" in s:
        s = s.split("__rank_")[0]
    # General relation id pattern used in this project: <dataset>_rel_<row>_r<relation>.
    m = re.search(r"([A-Za-z0-9_.\-]+_rel_\d+_r\d+)", s)
    if m:
        return m.group(1)
    return s


def rank_from_uid(uid):
    m = re.search(r"__rank_(\d+)", str(uid or ""))
    return int(m.group(1)) if m else 999


def relation_id_from_uid(uid):
    return normalize_relation_id(uid)


def row_index_from_relation_id(rid):
    rid = normalize_relation_id(rid)
    m = re.search(r"_rel_(\d+)_r\d+", str(rid or ""))
    return int(m.group(1)) if m else None


def flatten_items(obj, max_items=200000):
    stack = [obj]
    n = 0
    while stack and n < max_items:
        x = stack.pop()
        n += 1
        yield x
        if isinstance(x, dict):
            stack.extend(x.values())
        elif isinstance(x, list):
            stack.extend(x)


def find_string_matching(obj, pattern):
    rgx = re.compile(pattern)
    for x in flatten_items(obj):
        if isinstance(x, str):
            m = rgx.search(x)
            if m:
                return m.group(1) if m.groups() else m.group(0)
    return ""


def extract_uid(obj):
    if isinstance(obj, dict):
        for key in ["candidate_uid", "uid", "candidate_id", "relation_candidate_uid", "verifier_uid"]:
            v = obj.get(key)
            if isinstance(v, str) and "__rank_" in v:
                return v
    return find_string_matching(obj, r"([A-Za-z0-9_.\-]+_rel_\d+_r\d+__rank_\d+[A-Za-z0-9_.\-]*)")


def extract_relation_id(obj, uid=""):
    if isinstance(obj, dict):
        for key in ["relation_id", "rel_id", "relation_key"]:
            rid = normalize_relation_id(obj.get(key, ""))
            if "_rel_" in rid:
                return rid
    rid = relation_id_from_uid(uid)
    if rid:
        return rid
    return normalize_relation_id(find_string_matching(obj, r"([A-Za-z0-9_.\-]+_rel_\d+_r\d+)"))


def extract_decision(obj):
    if isinstance(obj, dict):
        for key in [
            "decision", "final_decision", "verifier_decision", "qwen_decision",
            "answer", "prediction", "pred", "label", "verdict", "relation_status"
        ]:
            if key in obj:
                v = str(obj.get(key, "")).strip().upper()
                if re.search(r"\bYES\b", v) or v in {"CONFIRMED", "TRUE", "MATCH", "MATCHED"}:
                    return "YES"
                if re.search(r"\bNO\b", v) or v in {"REJECTED", "FALSE", "MISMATCH", "NOT_CONFIRMED"}:
                    return "NO"
    for x in flatten_items(obj):
        if isinstance(x, str):
            v = x.strip().upper()
            if v in {"YES", "NO"}:
                return v
    return "UNKNOWN"


def extract_prob_yes(obj, decision):
    yes_keys = [
        "yes_probability", "prob_yes", "p_yes", "yes_prob", "qwen_yes_probability",
        "probability_yes", "confidence_yes", "p_yes_final"
    ]
    no_keys = [
        "no_probability", "prob_no", "p_no", "no_prob", "qwen_no_probability",
        "probability_no", "confidence_no", "p_no_final"
    ]

    def walk_dicts(x):
        if isinstance(x, dict):
            yield x
            for v in x.values():
                yield from walk_dicts(v)
        elif isinstance(x, list):
            for v in x:
                yield from walk_dicts(v)

    for d in walk_dicts(obj):
        for k in yes_keys:
            if k in d:
                try:
                    val = float(d[k])
                    if math.isfinite(val):
                        return max(0.0, min(1.0, val))
                except Exception:
                    pass
        for k, v in d.items():
            if str(k).strip().upper() == "YES":
                try:
                    val = float(v)
                    if math.isfinite(val):
                        return max(0.0, min(1.0, val))
                except Exception:
                    pass
        for k in no_keys:
            if k in d:
                try:
                    val = float(d[k])
                    if math.isfinite(val):
                        return max(0.0, min(1.0, 1.0 - val))
                except Exception:
                    pass

    # Conservative fallback when explicit probabilities are not stored.
    if decision == "YES":
        return 1.0
    if decision == "NO":
        return 0.0
    return 0.5


def load_qwen_full(path: Path):
    by_uid = {}
    by_relation = defaultdict(list)
    by_row = defaultdict(list)
    counts = defaultdict(int)
    with path.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except Exception:
                counts["bad_json"] += 1
                continue
            uid = extract_uid(obj)
            rid = extract_relation_id(obj, uid)
            if not uid or not rid:
                counts["missing_uid_or_relation"] += 1
                continue
            decision = extract_decision(obj)
            p_yes = extract_prob_yes(obj, decision)
            row_idx = row_index_from_relation_id(rid)
            rec = {
                "candidate_uid": uid,
                "relation_id": rid,
                "decision": decision,
                "p_yes": float(p_yes),
                "p_no": float(1.0 - p_yes),
                "rank": rank_from_uid(uid),
                "row_idx": row_idx,
            }
            by_uid[uid] = rec
            by_relation[rid].append(rec)
            if row_idx is not None:
                by_row[row_idx].append(rec)
            counts["total"] += 1
            counts[decision] += 1

    relation_summary = {}
    row_allno = defaultdict(list)
    for rid, recs in by_relation.items():
        decisions = [r["decision"] for r in recs]
        has_yes = any(d == "YES" for d in decisions)
        has_no = any(d == "NO" for d in decisions)
        all_no = bool(recs) and has_no and not has_yes and all(d == "NO" for d in decisions)
        top = min(recs, key=lambda r: r.get("rank", 999)) if recs else None
        summary = {
            "relation_id": rid,
            "n_candidates": len(recs),
            "has_yes": has_yes,
            "has_no": has_no,
            "all_no": all_no,
            "max_p_no": max([r["p_no"] for r in recs], default=0.0),
            "mean_p_no": sum(r["p_no"] for r in recs) / len(recs) if recs else 0.0,
            "top_decision": top["decision"] if top else "UNKNOWN",
            "top_p_no": top["p_no"] if top else 0.0,
            "top_rank": top["rank"] if top else 999,
            "row_idx": row_index_from_relation_id(rid),
        }
        relation_summary[rid] = summary
        if all_no and summary["row_idx"] is not None:
            row_allno[summary["row_idx"]].append(summary)

    counts["relations_total"] = len(relation_summary)
    counts["relations_all_no"] = sum(1 for x in relation_summary.values() if x["all_no"])
    counts["rows_with_all_no_relation"] = len(row_allno)
    return by_uid, by_relation, by_row, relation_summary, row_allno, dict(counts)


def load_rel_map(path: Path, qwen_by_uid):
    rel_lookup = {}
    q_source_counts = defaultdict(int)
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            rid = normalize_relation_id(r.get("relation_id", ""))
            uid = str(r.get("candidate_uid", ""))
            q = None
            for k in ["yes_probability", "prob_yes", "p_yes", "yes_prob", "qwen_yes_probability", "probability_yes"]:
                if k in r:
                    try:
                        q = float(r[k])
                        q_source_counts[f"rel_map:{k}"] += 1
                        break
                    except Exception:
                        pass
            if q is None and uid in qwen_by_uid:
                q = qwen_by_uid[uid]["p_yes"]
                q_source_counts["qwen_full_by_uid"] += 1
            if q is None:
                q = 1.0
                q_source_counts["fallback_selected_yes_1.0"] += 1
            rr = dict(r)
            rr["_rank"] = rank_from_uid(uid)
            rr["_yes_probability"] = max(0.0, min(1.0, float(q)))
            rel_lookup[(rid, uid)] = rr
    return rel_lookup, dict(q_source_counts)


def to_int_id2info(id2info):
    out = {}
    for k, v in (id2info or {}).items():
        try:
            ik = int(k)
        except Exception:
            ik = k
        vv = dict(v)
        vv["children"] = [int(x) for x in vv.get("children", [])]
        if "parent" in vv and vv["parent"] is not None:
            try:
                vv["parent"] = int(vv["parent"])
            except Exception:
                pass
        out[ik] = vv
    return out


def calculate_tree_t2i(global_score, similarities, phrase_ids, alpha=0.5):
    sims = list(map(float, similarities))
    ids = list(map(int, phrase_ids))
    vals = []
    for uid in sorted(set(ids)):
        group = [s for s, pid in zip(sims, ids) if pid == uid]
        if len(group) > 1:
            vals.append(alpha * group[0] + (1 - alpha) * (sum(group[1:]) / (len(group) - 1)))
        elif len(group) == 1:
            vals.append(group[0])
    return alpha * float(global_score) + (1 - alpha) * (sum(vals) / len(vals) if vals else 0.0)


def add_sim_to_id2info(similarities, grounded_seg_idxs, id2info):
    seg2sim = {}
    for phrase_i, segs in enumerate(grounded_seg_idxs):
        for one in segs:
            one = int(one)
            seg2sim.setdefault(one, []).append(float(similarities[phrase_i + 1]))
    for one in id2info:
        id2info[one]["sim_score"] = 0.0
    if -1 in id2info:
        id2info[-1]["sim_score"] = float(similarities[0])
    for one, vals in seg2sim.items():
        if one in id2info:
            id2info[one]["sim_score"] = sum(vals) / len(vals)
    return id2info


def calculate_total_confidence_saliency(id2info, node_id, alpha=0.5, current_depth=0, max_depth=10, with_root=True):
    node = id2info[node_id]
    sim = float(node.get("sim_score", 0.0))
    sal = float(node.get("saliency_weight", 0.0))
    children = node.get("children", [])
    if current_depth >= max_depth:
        return sal * sim
    if not children:
        return sal * sim
    child_vals = [
        calculate_total_confidence_saliency(id2info, int(child_id), alpha, current_depth=node.get("depth", 0), max_depth=max_depth)
        for child_id in children
        if int(child_id) in id2info
    ]
    avg_child = sum(child_vals) / len(child_vals) if child_vals else 0.0
    if with_root is False and current_depth == 0:
        return avg_child
    return sal * (alpha * sim + (1 - alpha) * avg_child)


def raw_vectors(row):
    # RAW ONLY. Do not use fid_geom or fid_depth.
    itc = row.get("itc_blip", row.get("itc"))
    itm = row.get("itm_blip", row.get("itm"))
    if itc is None or itm is None:
        raise KeyError("Missing raw itc_blip/itm_blip or itc/itm")
    return list(map(float, itc)), list(map(float, itm))


def score_one_raw(row):
    itc, itm = raw_vectors(row)
    phrase_ids = list(map(int, row["phrase_ids"]))
    grounded_phrase_idxs = list(map(int, row["grounded_phrase_idxs"]))
    grounded_seg_idxs = [[int(x) for x in segs] for segs in row["grounded_seg_idxs"]]
    id2info = to_int_id2info(row["id2info"])

    saliency_weights = np.nan_to_num(np.array(row["saliency_weights"], dtype=float)).tolist()
    for one in id2info:
        if one == -1:
            id2info[one]["saliency_weight"] = 1.0
        elif isinstance(one, int) and 0 <= one < len(saliency_weights):
            id2info[one]["saliency_weight"] = float(saliency_weights[one])
        else:
            id2info[one]["saliency_weight"] = 0.0

    empty_pos = [x for x in range(len(phrase_ids)) if x not in grounded_phrase_idxs]
    t2i_itc = itc[1:].copy()
    t2i_itm = itm[1:].copy()
    for index in sorted(empty_pos):
        t2i_itc.insert(index, 0.0)
        t2i_itm.insert(index, 0.0)

    itc_t2i = calculate_tree_t2i(itc[0], t2i_itc, phrase_ids, alpha=0.5)
    itm_t2i = calculate_tree_t2i(itm[0], t2i_itm, phrase_ids, alpha=0.5)

    max_depth = max([int(id2info[x].get("depth", 0)) for x in id2info]) if id2info else 0

    id2info_itc = to_int_id2info(json.loads(json.dumps({str(k): v for k, v in id2info.items()})))
    id2info_itc = add_sim_to_id2info(itc, grounded_seg_idxs, id2info_itc)
    itc_i2t = calculate_total_confidence_saliency(id2info_itc, -1, alpha=0.5, max_depth=max_depth, with_root=True)

    id2info_itm = to_int_id2info(json.loads(json.dumps({str(k): v for k, v in id2info.items()})))
    id2info_itm = add_sim_to_id2info(itm, grounded_seg_idxs, id2info_itm)
    itm_i2t = calculate_total_confidence_saliency(id2info_itm, -1, alpha=0.5, max_depth=max_depth, with_root=True)

    return {
        "raw_itc": itc_t2i + itc_i2t,
        "raw_itm": itm_t2i + itm_i2t,
        "raw_itc_itm": itc_t2i + itm_t2i + itc_i2t + itm_i2t,
    }


def synthetic_nodes_and_positions(row):
    nodes = []
    synth_ids = set()
    for k, v in row.get("id2info", {}).items():
        if isinstance(v, dict) and v.get("source") == MARKER:
            try:
                sid = int(k)
            except Exception:
                continue
            synth_ids.add(sid)
            nodes.append({
                "seg_id": sid,
                "phrase": v.get("phrase", ""),
                "relation_id": normalize_relation_id(v.get("relation_id", "")),
                "candidate_uid": v.get("candidate_uid", ""),
                "crop_path": v.get("crop_path", ""),
            })
    positions = []
    for local_i, segs in enumerate(row.get("grounded_seg_idxs", [])):
        if any(int(s) in synth_ids for s in segs):
            positions.append(local_i)
    return nodes, positions


def relation_features(row, aug_key, rel_lookup, row_allno):
    nodes, positions = synthetic_nodes_and_positions(row)
    qs, ranks = [], []
    hits = 0
    selected_rel_ids = set()
    row_idxs = set()

    for n in nodes:
        rid = normalize_relation_id(n["relation_id"])
        uid = n["candidate_uid"]
        selected_rel_ids.add(rid)
        row_idx = row_index_from_relation_id(rid)
        if row_idx is not None:
            row_idxs.add(row_idx)
        meta = rel_lookup.get((rid, uid))
        if meta is not None:
            hits += 1
            qs.append(float(meta["_yes_probability"]))
            ranks.append(int(meta["_rank"]))
        else:
            qs.append(1.0)
            ranks.append(rank_from_uid(uid))

    try:
        row_idxs.add(int(aug_key))
    except Exception:
        pass

    allno_rels = []
    for row_idx in row_idxs:
        for summary in row_allno.get(row_idx, []):
            if summary["relation_id"] not in selected_rel_ids:
                allno_rels.append(summary)

    rank_weights = [max(0.25, 1.0 - min(r, 10) / 10.0) for r in ranks]

    return {
        "augmented": bool(nodes),
        "num_relation_nodes": len(nodes),
        "relation_nodes_in_rel_map": hits,
        "relation_phrases": " || ".join(n["phrase"] for n in nodes),
        "relation_ids": " || ".join(n["relation_id"] for n in nodes),
        "candidate_uids": " || ".join(n["candidate_uid"] for n in nodes),
        "local_positions": " ".join(map(str, positions)),
        "q_yes_mean": sum(qs) / len(qs) if qs else 0.0,
        "rank_mean": sum(ranks) / len(ranks) if ranks else 999.0,
        "rank_weight": sum(rank_weights) / len(rank_weights) if rank_weights else 0.0,
        "allno_relation_count": len(allno_rels),
        "allno_relation_ids": " || ".join(x["relation_id"] for x in allno_rels),
        "allno_max_p_no": max([x["max_p_no"] for x in allno_rels], default=0.0),
        "allno_mean_p_no": sum(x["mean_p_no"] for x in allno_rels) / len(allno_rels) if allno_rels else 0.0,
    }


def confidence_yes(r):
    if not r["augmented"]:
        return 0.0
    return max(0.0, min(1.0, float(r["q_yes_mean"]))) * float(r["rank_weight"])


def confidence_no(r):
    # Corrected all-NO rule: only whole relation failure counts.
    return max(0.0, min(1.0, float(r.get("allno_max_p_no", 0.0))))


def make_pairs(base, aug, reference=None):
    missing = []
    ambiguous = []

    if reference:
        ref_sig = build_sig_map(reference)
        base_sig = build_sig_map(base)
        aug_sig = build_sig_map(aug)
        pairs = []
        for ref_key in sorted(reference.keys(), key=key_sort):
            ref_row = reference[ref_key]
            sig = signature(ref_row)
            bkeys = base_sig.get(sig, [])
            akeys = aug_sig.get(sig, [])
            if len(bkeys) == 1 and len(akeys) == 1:
                pairs.append((ref_key, ref_row, base[bkeys[0]], aug[akeys[0]], bkeys[0], akeys[0]))
            elif len(bkeys) == 0 or len(akeys) == 0:
                missing.append({"reference_key": ref_key, "base_matches": len(bkeys), "aug_matches": len(akeys), "signature": repr(sig)})
            else:
                ambiguous.append({"reference_key": ref_key, "base_matches": len(bkeys), "aug_matches": len(akeys), "signature": repr(sig)})
        return pairs, missing, ambiguous

    common_keys = sorted(set(base) & set(aug), key=key_sort)
    pairs = [(k, base[k], base[k], aug[k], k, k) for k in common_keys]
    return pairs, missing, ambiguous


def compute_rows(scope_name, pairs, rel_lookup, row_allno):
    rows = []
    for ref_key, ref_row, base_row, aug_row, base_key, aug_key in pairs:
        bs = score_one_raw(base_row)
        av = score_one_raw(aug_row)
        feats = relation_features(aug_row, aug_key, rel_lookup, row_allno)
        h = human_avg(ref_row)
        rec = {
            "scope": scope_name,
            "ref_key": ref_key,
            "base_key": base_key,
            "aug_key": aug_key,
            "human_avg": h,
            "human_group": "LOW" if h <= 1.3333334 else ("HIGH" if h >= 2.0 else "MID"),
            "label": row_label(ref_row),
            "category": category_label(ref_row),
            "candidate": ref_row.get("candidate", ref_row.get("caption", ref_row.get("text", aug_row.get("candidate", "")))),
            "image_path": ref_row.get("image_path", ref_row.get("image", aug_row.get("image_path", ""))),
            **feats,
        }
        for metric in ["raw_itc", "raw_itm", "raw_itc_itm"]:
            B = float(bs[metric])
            A = float(av[metric])
            rec[f"base_{metric}"] = B
            rec[f"relation_inserted_{metric}"] = A
            rec[f"residual_pos_{metric}"] = max(0.0, A - B)
        rows.append(rec)
    return rows


def add_locked_scores(rows):
    for metric in ["raw_itc", "raw_itm", "raw_itc_itm"]:
        positive_residuals = [r[f"residual_pos_{metric}"] for r in rows if r["augmented"] and r[f"residual_pos_{metric}"] > EPS]
        residual_scale = float(np.median(positive_residuals)) if positive_residuals else 0.001
        for r in rows:
            B = r[f"base_{metric}"]
            A = r[f"relation_inserted_{metric}"]
            Rpos = max(0.0, A - B)
            Cyes = confidence_yes(r)
            Cno = confidence_no(r)
            boost = 0.20 * Cyes * residual_scale
            penalty = 0.10 * Cno * residual_scale
            S = B + Rpos + boost - penalty
            r[f"locked_{metric}"] = S
            r[f"locked_delta_vs_base_{metric}"] = S - B
            r[f"boost_{metric}"] = boost
            r[f"penalty_{metric}"] = penalty
            r[f"residual_scale_{metric}"] = residual_scale


def tau_flickr(scores, rows):
    repeated_scores = []
    human = []
    for s, r in zip(scores, rows):
        vals = human_values(r)
        repeated_scores.extend([float(s)] * len(vals))
        human.extend(vals)
    return 100.0 * float(kendalltau(repeated_scores, human, variant="c")[0])


def evaluate_tau(rows):
    out = []
    for metric in ["raw_itc", "raw_itm", "raw_itc_itm"]:
        variants = {
            "BASE_RAW_NO_RELATION_INSERTION": [r[f"base_{metric}"] for r in rows],
            "RELATION_INSERTED_RAW_NO_SIGNAL": [r[f"relation_inserted_{metric}"] for r in rows],
            "LOCKED_BOTH_STRONG_B020_G010": [r[f"locked_{metric}"] for r in rows],
        }
        base_tau = tau_flickr(variants["BASE_RAW_NO_RELATION_INSERTION"], rows)
        for name, scores in variants.items():
            tau = tau_flickr(scores, rows)
            out.append({
                "metric": metric,
                "variant": name,
                "tau_c": tau,
                "delta_vs_base": tau - base_tau,
                "n_rows": len(rows),
            })
    return out


def evaluate_pair_adjacent(rows, positive_position="first"):
    out = []
    by_metric_variant_category = defaultdict(lambda: {"correct": 0, "total": 0})
    for i in range(0, len(rows) - 1, 2):
        a, b = rows[i], rows[i + 1]
        category = category_label(a, i // 2)
        for metric in ["raw_itc", "raw_itm", "raw_itc_itm"]:
            variants = {
                "BASE_RAW_NO_RELATION_INSERTION": (a[f"base_{metric}"], b[f"base_{metric}"]),
                "RELATION_INSERTED_RAW_NO_SIGNAL": (a[f"relation_inserted_{metric}"], b[f"relation_inserted_{metric}"]),
                "LOCKED_BOTH_STRONG_B020_G010": (a[f"locked_{metric}"], b[f"locked_{metric}"]),
            }
            for name, (sa, sb) in variants.items():
                ok = sa > sb if positive_position == "first" else sb > sa
                for cat in [category, "ALL"]:
                    d = by_metric_variant_category[(metric, name, cat)]
                    d["correct"] += int(ok)
                    d["total"] += 1

    for (metric, variant, category), d in sorted(by_metric_variant_category.items()):
        out.append({
            "metric": metric,
            "variant": variant,
            "category": category,
            "correct": d["correct"],
            "total": d["total"],
            "accuracy": d["correct"] / d["total"] if d["total"] else 0.0,
        })
    return out


def group_deltas(rows):
    out = []
    for metric in ["raw_itc", "raw_itm", "raw_itc_itm"]:
        for group in ["ALL", "AUGMENTED", "ALLNO", "AUGMENTED_AND_ALLNO", "LOW_AUGMENTED", "HIGH_AUGMENTED"]:
            selected = []
            for r in rows:
                ok = (
                    group == "ALL"
                    or (group == "AUGMENTED" and r["augmented"])
                    or (group == "ALLNO" and r["allno_relation_count"] > 0)
                    or (group == "AUGMENTED_AND_ALLNO" and r["augmented"] and r["allno_relation_count"] > 0)
                    or (group == "LOW_AUGMENTED" and r["augmented"] and r["human_group"] == "LOW")
                    or (group == "HIGH_AUGMENTED" and r["augmented"] and r["human_group"] == "HIGH")
                )
                if ok:
                    selected.append(r)
            vals = [r[f"locked_delta_vs_base_{metric}"] for r in selected]
            out.append({
                "metric": metric,
                "group": group,
                "n": len(selected),
                "increased": sum(v > EPS for v in vals),
                "decreased": sum(v < -EPS for v in vals),
                "unchanged": sum(abs(v) <= EPS for v in vals),
                "mean_delta": float(np.mean(vals)) if vals else 0.0,
                "median_delta": float(np.median(vals)) if vals else 0.0,
                "min_delta": min(vals) if vals else 0.0,
                "max_delta": max(vals) if vals else 0.0,
            })
    return out


def write_csv(path, rows):
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        fields = list(rows[0].keys())
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


base = load_rows(BASE_JSON)
aug = load_rows(AUG_JSON)
reference = load_rows(REFERENCE_JSON) if REFERENCE_JSON else None

qwen_by_uid, qwen_by_relation, qwen_by_row, relation_summary, row_allno, qwen_counts = load_qwen_full(QWEN_FULL_JSONL)
rel_lookup, rel_q_source_counts = load_rel_map(REL_MAP, qwen_by_uid)

pairs, missing, ambiguous = make_pairs(base, aug, reference)
rows = compute_rows("MAIN", pairs, rel_lookup, row_allno)
add_locked_scores(rows)

# Choose evaluation mode.
resolved_eval = EVAL_MODE
if resolved_eval == "auto":
    if reference is not None and DATASET.lower().startswith("flickr"):
        resolved_eval = "flickr_tau"
    else:
        resolved_eval = "none"

tau_results = evaluate_tau(rows) if resolved_eval == "flickr_tau" else []
pair_results = evaluate_pair_adjacent(rows, POSITIVE_POSITION) if resolved_eval == "pair_adjacent" else []
deltas = group_deltas(rows)

write_csv(OUT / "locked_row_scores.csv", rows)
write_csv(OUT / "locked_tau_results.csv", tau_results)
write_csv(OUT / "locked_pair_adjacent_results.csv", pair_results)
write_csv(OUT / "locked_group_deltas.csv", deltas)
write_csv(OUT / "match_missing.csv", missing)
write_csv(OUT / "match_ambiguous.csv", ambiguous)
write_csv(OUT / "allno_relation_summary.csv", list(relation_summary.values()))

summary = {
    "dataset": DATASET,
    "base_json_no_relation_insertion": str(BASE_JSON),
    "base_sha256": sha256(BASE_JSON),
    "relation_inserted_json": str(AUG_JSON),
    "relation_inserted_sha256": sha256(AUG_JSON),
    "relation_map": str(REL_MAP),
    "relation_map_sha256": sha256(REL_MAP),
    "qwen_full_jsonl": str(QWEN_FULL_JSONL),
    "qwen_full_sha256": sha256(QWEN_FULL_JSONL),
    "reference_json": str(REFERENCE_JSON) if REFERENCE_JSON else "",
    "rows_total": len(rows),
    "base_rows_total": len(base),
    "aug_rows_total": len(aug),
    "reference_rows_total": len(reference) if reference else 0,
    "match_missing": len(missing),
    "match_ambiguous": len(ambiguous),
    "augmented_rows": sum(r["augmented"] for r in rows),
    "relation_nodes": sum(r["num_relation_nodes"] for r in rows),
    "relation_nodes_in_rel_map": sum(r["relation_nodes_in_rel_map"] for r in rows),
    "rows_with_allno_relation": sum(r["allno_relation_count"] > 0 for r in rows),
    "allno_relation_instances": sum(r["allno_relation_count"] for r in rows),
    "qwen_counts": qwen_counts,
    "relation_map_probability_source_counts": rel_q_source_counts,
    "eval_mode": resolved_eval,
    "locked_formula_name": "BOTH_STRONG_B020_G010",
    "locked_formula": "S = B + max(0,A-B) + 0.20*C_yes*residual_scale - 0.10*C_no*residual_scale",
    "C_yes": "mean selected Qwen YES probability multiplied by rank weight",
    "C_no": "max Qwen NO probability only for relations where all candidates for that relation_id are NO",
    "residual_scale": "median positive max(0,A-B) among augmented rows for the metric/scope",
    "raw_only_rule": "Use only itc_blip/itm_blip, fallback itc/itm. Exclude fid_geom and fid_depth.",
}
(OUT / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

report = []
report.append("STAGE 08R12F LOCKED FORMULA — BOTH_STRONG_B020_G010")
report.append("=" * 100)
report.append("")
report.append("Locked formula:")
report.append("  B = raw score from no-relation JSON")
report.append("  A = raw score from relation-inserted JSON")
report.append("  R+ = max(0, A-B)")
report.append("  C_yes = mean selected Qwen YES probability * rank weight")
report.append("  C_no = max Qwen NO probability, only for all-NO relations")
report.append("  residual_scale = median positive R+ among augmented rows")
report.append("  S = B + R+ + 0.20*C_yes*residual_scale - 0.10*C_no*residual_scale")
report.append("")
report.append("Raw-only rule:")
report.append("  Uses raw ITC, raw ITM, and raw ITC+ITM only.")
report.append("  Excludes fid_geom and fid_depth.")
report.append("")
report.append(f"DATASET={DATASET}")
report.append(f"BASE_JSON={BASE_JSON}")
report.append(f"AUG_JSON={AUG_JSON}")
report.append(f"REL_MAP={REL_MAP}")
report.append(f"QWEN_FULL_JSONL={QWEN_FULL_JSONL}")
report.append(f"REFERENCE_JSON={REFERENCE_JSON if REFERENCE_JSON else ''}")
report.append(f"EVAL_MODE={resolved_eval}")
report.append("")
report.append(f"rows_total={len(rows)}")
report.append(f"base_rows_total={len(base)}")
report.append(f"aug_rows_total={len(aug)}")
report.append(f"reference_rows_total={len(reference) if reference else 0}")
report.append(f"match_missing={len(missing)}")
report.append(f"match_ambiguous={len(ambiguous)}")
report.append(f"augmented_rows={summary['augmented_rows']}")
report.append(f"relation_nodes={summary['relation_nodes']}")
report.append(f"relation_nodes_in_rel_map={summary['relation_nodes_in_rel_map']}")
report.append(f"rows_with_allno_relation={summary['rows_with_allno_relation']}")
report.append(f"allno_relation_instances={summary['allno_relation_instances']}")
report.append("")
report.append(f"qwen_counts={dict(qwen_counts)}")
report.append(f"relation_map_probability_source_counts={dict(rel_q_source_counts)}")
report.append("")

if tau_results:
    report.append("Tau-c results:")
    for r in tau_results:
        report.append(f"  {r['metric']} | {r['variant']}: tau_c={r['tau_c']:.6f}, delta_vs_base={r['delta_vs_base']:.6f}")
    report.append("")

if pair_results:
    report.append("Pair-adjacent accuracy results:")
    for r in pair_results:
        report.append(f"  {r['metric']} | {r['variant']} | {r['category']}: {r['correct']}/{r['total']} = {r['accuracy']:.6f}")
    report.append("")

report.append("Output files:")
report.append("  REPORT.txt")
report.append("  summary.json")
report.append("  locked_row_scores.csv")
report.append("  locked_tau_results.csv")
report.append("  locked_pair_adjacent_results.csv")
report.append("  locked_group_deltas.csv")
report.append("  match_missing.csv")
report.append("  match_ambiguous.csv")
report.append("  allno_relation_summary.csv")
(OUT / "REPORT.txt").write_text("\n".join(report) + "\n", encoding="utf-8")

print("\n".join(report))
PY

(
  cd "$OUT"
  find . -type f ! -name '*.tar.gz' ! -name '*.tar.gz.sha256' -print0 | sort -z | xargs -0 sha256sum
) > "$OUT/generated_files.relative.sha256"

ARCHIVE="$OUT.tar.gz"
tar -C "$OUT_PARENT" -czf "$ARCHIVE" "$(basename "$OUT")"
sha256sum "$ARCHIVE" > "$ARCHIVE.sha256"

echo
echo "============================================================"
echo "STAGE 08R12F LOCKED FORMULA FINISHED"
echo "============================================================"
echo "Report:  $OUT/REPORT.txt"
echo "Summary: $OUT/summary.json"
echo "Archive: $ARCHIVE"
echo "Archive SHA256:"
cat "$ARCHIVE.sha256"
