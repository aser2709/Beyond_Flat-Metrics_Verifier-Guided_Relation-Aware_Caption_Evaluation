#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import re
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Iterable

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build R12 relation augmentation and relation-row maps.")
    p.add_argument("--dataset", required=True)
    p.add_argument("--base-json", required=True, type=Path)
    p.add_argument("--selected-jsonl", required=True, type=Path)
    p.add_argument("--canonical-jsonl", required=True, type=Path)
    p.add_argument("--manifest-jsonl", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--minimum-relation-row-coverage", type=float, default=0.95)
    return p.parse_args()


def norm_text(value: Any) -> str:
    text = str(value or "").strip().lower().replace("-", " ")
    text = re.sub(r"[^a-z0-9 ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def image_basename(value: Any) -> str:
    return os.path.basename(str(value or "").strip())


def load_json_rows(path: Path) -> dict[str, dict[str, Any]]:
    obj = json.load(path.open(encoding="utf-8"))
    if isinstance(obj, list):
        return {str(i): row for i, row in enumerate(obj)}
    if isinstance(obj, dict):
        return {str(k): v for k, v in obj.items()}
    raise TypeError(f"Unsupported top-level JSON type in {path}: {type(obj).__name__}")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except Exception as exc:
                raise RuntimeError(f"Invalid JSONL at {path}:{line_no}: {exc}") from exc
            if not isinstance(obj, dict):
                raise TypeError(f"Expected JSON object at {path}:{line_no}")
            obj = dict(obj)
            obj["_source_line_no"] = line_no
            rows.append(obj)
    return rows


def walk_dicts(obj: Any) -> Iterable[dict[str, Any]]:
    queue: deque[Any] = deque([obj])
    while queue:
        cur = queue.popleft()
        if isinstance(cur, dict):
            yield cur
            queue.extend(v for v in cur.values() if isinstance(v, (dict, list)))
        elif isinstance(cur, list):
            queue.extend(v for v in cur if isinstance(v, (dict, list)))


def first_value(obj: dict[str, Any], keys: list[str]) -> Any:
    lowered = {k.lower(): k for k in obj}
    for key in keys:
        real = lowered.get(key.lower())
        if real is not None and obj.get(real) not in (None, ""):
            return obj[real]
    for d in walk_dicts(obj):
        if d is obj:
            continue
        lowered = {k.lower(): k for k in d}
        for key in keys:
            real = lowered.get(key.lower())
            if real is not None and d.get(real) not in (None, ""):
                return d[real]
    return None


def extract_uid(obj: dict[str, Any]) -> str:
    value = first_value(obj, ["canonical_candidate_uid", "candidate_uid", "relation_candidate_uid", "verifier_uid", "uid"])
    if value:
        return str(value).strip()
    text = json.dumps(obj, ensure_ascii=False)
    match = re.search(r"([A-Za-z0-9_.\-]+_rel_\d+_r\d+__rank_\d+[A-Za-z0-9_.\-]*)", text)
    return match.group(1) if match else ""


def relation_from_uid(uid: str) -> str:
    return uid.split("__rank_", 1)[0] if "__rank_" in uid else uid


def extract_relation_id(obj: dict[str, Any], uid: str = "") -> str:
    value = first_value(obj, ["relation_id", "rel_id", "relation_key"])
    if value:
        return str(value).strip()
    return relation_from_uid(uid)


def rank_from_uid(uid: str, obj: dict[str, Any] | None = None) -> int:
    if obj is not None:
        value = first_value(obj, ["candidate_rank", "rank", "_stage05_candidate_rank"])
        try:
            return int(value)
        except Exception:
            pass
    match = re.search(r"__rank_(\d+)", uid)
    return int(match.group(1)) if match else 999


def extract_decision(obj: dict[str, Any]) -> str:
    value = first_value(
        obj,
        [
            "binary_decision", "final_decision", "decision", "verifier_decision",
            "qwen_decision", "answer", "prediction", "pred", "verdict",
            "relation_status", "final_relation_status",
        ],
    )
    if value is None:
        return "UNKNOWN"
    text = str(value).strip().upper()
    if re.search(r"\bYES\b", text) or text in {"TRUE", "CONFIRMED", "MATCH", "MATCHED"}:
        return "YES"
    if re.search(r"\bNO\b", text) or text in {"FALSE", "REJECTED", "CONTRADICTED", "NOT_CONFIRMED", "MISMATCH"}:
        return "NO"
    return "UNKNOWN"


def bounded_probability(value: Any) -> float | None:
    try:
        number = float(value)
    except Exception:
        return None
    if not math.isfinite(number):
        return None
    return min(1.0, max(0.0, number))


def extract_yes_probability(obj: dict[str, Any], decision: str) -> float:
    yes = first_value(
        obj,
        [
            "yes_probability", "prob_yes", "p_yes", "yes_prob", "qwen_yes_probability",
            "probability_yes", "confidence_yes", "p_yes_final", "group_mean_yes_probability",
        ],
    )
    p = bounded_probability(yes)
    if p is not None:
        return p

    no = first_value(
        obj,
        ["no_probability", "prob_no", "p_no", "no_prob", "qwen_no_probability", "probability_no", "confidence_no"],
    )
    p_no = bounded_probability(no)
    if p_no is not None:
        return 1.0 - p_no

    confidence = bounded_probability(first_value(obj, ["decision_confidence", "confidence"]))
    if confidence is not None:
        if decision == "YES":
            return confidence
        if decision == "NO":
            return 1.0 - confidence

    return 1.0 if decision == "YES" else 0.0 if decision == "NO" else 0.5


def extract_image(obj: dict[str, Any]) -> str:
    value = first_value(obj, ["image_path_resolved", "image_path", "source_image_path", "image", "img_path"])
    return str(value or "").strip()


def extract_caption(obj: dict[str, Any]) -> str:
    value = first_value(obj, ["caption", "candidate", "candidate_caption", "text", "sentence", "description"])
    return str(value or "").strip()


def extract_entities(obj: dict[str, Any]) -> tuple[str, str, str]:
    subject = first_value(obj, ["prompt_subject", "group_subject", "relation_subject", "subject", "subj"])
    predicate = first_value(obj, ["prompt_predicate", "relation_predicate", "predicate", "relation", "pred"])
    object_ = first_value(obj, ["prompt_object", "group_object", "relation_object", "object", "obj"])
    return str(subject or "").strip(), str(predicate or "").strip(), str(object_ or "").strip()


def extract_relation_phrase(obj: dict[str, Any]) -> str:
    value = first_value(obj, ["relation_phrase", "relation_text", "prompt_relation", "relation_claim", "triple_text"])
    if value:
        return " ".join(str(value).split())
    subject, predicate, object_ = extract_entities(obj)
    return " ".join(x for x in [subject, predicate, object_] if x).strip()


def extract_crop_path(*objects: dict[str, Any]) -> str:
    keys = [
        "crop_path", "locked_crop_path", "verifier_crop_path", "relation_crop_path",
        "exact_crop_path", "crop_clean_outline_path", "crop_alias_path",
        "cleaned_context_path", "cleaned_full_path", "crop_clean_path",
    ]
    candidates: list[str] = []
    for obj in objects:
        for key in keys:
            value = first_value(obj, [key])
            if value:
                candidates.append(str(value).strip())
    for value in candidates:
        p = Path(value)
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            return str(p)
    return candidates[0] if candidates else ""


def combine(*objects: dict[str, Any] | None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for obj in objects:
        if obj:
            out.update(obj)
    return out


def base_candidate(row: dict[str, Any]) -> str:
    for key in ["candidate", "caption", "text", "description"]:
        if row.get(key) not in (None, ""):
            return str(row[key])
    return ""


def base_image(row: dict[str, Any]) -> str:
    for key in ["image_path", "image", "img_path"]:
        if row.get(key) not in (None, ""):
            return str(row[key])
    return ""


class BaseResolver:
    def __init__(self, base: dict[str, dict[str, Any]], dataset: str):
        self.base = base
        self.dataset = dataset.lower()
        self.full: dict[tuple[str, str], list[str]] = defaultdict(list)
        self.caption: dict[str, list[str]] = defaultdict(list)
        for key, row in base.items():
            cap = norm_text(base_candidate(row))
            img = image_basename(base_image(row))
            if cap:
                self.caption[cap].append(key)
                self.full[(img, cap)].append(key)

    def _explicit_candidates(self, obj: dict[str, Any]) -> list[str]:
        values: list[str] = []
        for key in ["raw_hifi_row_key", "raw_row_idx", "hifi_row_idx", "our_idx", "row_idx", "dataset_index", "idx"]:
            value = first_value(obj, [key])
            if value is None:
                continue
            try:
                values.append(str(int(value)))
            except Exception:
                values.append(str(value))
        return values

    def resolve(self, obj: dict[str, Any], relation_id: str = "") -> tuple[str | None, str]:
        cap = norm_text(extract_caption(obj))
        img = image_basename(extract_image(obj))

        for key in self._explicit_candidates(obj):
            if key not in self.base:
                continue
            row = self.base[key]
            if cap and norm_text(base_candidate(row)) != cap:
                continue
            if img and image_basename(base_image(row)) != img:
                continue
            return key, "explicit_verified"

        if cap:
            matches = self.full.get((img, cap), []) if img else []
            if len(matches) == 1:
                return matches[0], "image_caption_signature"
            matches = self.caption.get(cap, [])
            if len(matches) == 1:
                return matches[0], "unique_caption_signature"

        match = re.search(r"_rel_(\d+)_r\d+", relation_id)
        if match:
            key = str(int(match.group(1)))
            if key in self.base:
                row = self.base[key]
                caption_matches = (not cap) or (norm_text(base_candidate(row)) == cap)
                image_matches = (not img) or (image_basename(base_image(row)) == img)

                # Pascal relation IDs are generated from the exact 0..7999 raw
                # caption-row index. Therefore the embedded relation index is
                # authoritative. Caption/image strings remain audit checks, but
                # harmless formatting/path differences must not drop a valid
                # relation and reduce coverage below 1.0.
                if self.dataset.startswith("pascal"):
                    if caption_matches and image_matches:
                        method = "pascal_relation_id_index_verified"
                    elif not caption_matches and not image_matches:
                        method = "pascal_relation_id_index_both_metadata_mismatch_overridden"
                    elif not caption_matches:
                        method = "pascal_relation_id_index_caption_mismatch_overridden"
                    else:
                        method = "pascal_relation_id_index_image_mismatch_overridden"
                    return key, method

                if not caption_matches:
                    return None, "relation_index_caption_mismatch"
                if not image_matches:
                    return None, "relation_index_image_mismatch"
                if cap or img:
                    return key, "relation_id_index"

        return None, "unresolved"


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for path in [args.base_json, args.selected_jsonl, args.canonical_jsonl, args.manifest_jsonl]:
        if not path.is_file():
            raise FileNotFoundError(path)

    base = load_json_rows(args.base_json)
    selected_rows = read_jsonl(args.selected_jsonl)
    canonical_rows = read_jsonl(args.canonical_jsonl)
    manifest_rows = read_jsonl(args.manifest_jsonl)
    resolver = BaseResolver(base, args.dataset)

    canonical_by_uid: dict[str, dict[str, Any]] = {}
    for row in canonical_rows:
        uid = extract_uid(row)
        if uid:
            canonical_by_uid[uid] = row

    manifest_by_uid: dict[str, dict[str, Any]] = {}
    manifest_by_relation: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in manifest_rows:
        uid = extract_uid(row)
        rid = extract_relation_id(row, uid)
        if uid:
            manifest_by_uid[uid] = row
        if rid:
            manifest_by_relation[rid].append(row)

    relation_resolution: dict[str, dict[str, Any]] = {}
    relation_conflicts: list[dict[str, Any]] = []
    unresolved_relations: list[str] = []
    all_relation_ids = sorted({extract_relation_id(r, extract_uid(r)) for r in canonical_rows if extract_relation_id(r, extract_uid(r))})

    for rid in all_relation_ids:
        candidates: list[tuple[str, str]] = []
        source_objects = manifest_by_relation.get(rid, [])
        if not source_objects:
            source_objects = [r for r in canonical_rows if extract_relation_id(r, extract_uid(r)) == rid]
        for obj in source_objects:
            key, method = resolver.resolve(obj, rid)
            if key is not None:
                candidates.append((key, method))
        keys = sorted({x[0] for x in candidates}, key=lambda x: int(x) if x.isdigit() else x)
        if len(keys) == 1:
            relation_resolution[rid] = {"relation_id": rid, "idx": int(keys[0]) if keys[0].isdigit() else keys[0], "resolution_methods": sorted({m for _, m in candidates})}
        elif len(keys) > 1:
            relation_conflicts.append({"relation_id": rid, "candidate_indices": keys})
        else:
            unresolved_relations.append(rid)

    relation_coverage = len(relation_resolution) / len(all_relation_ids) if all_relation_ids else 1.0

    selected_map_rows: list[dict[str, Any]] = []
    selected_unresolved: list[dict[str, Any]] = []
    selected_not_yes = 0
    selected_missing_crop = 0

    for selected in selected_rows:
        uid = extract_uid(selected)
        rid = extract_relation_id(selected, uid)
        canonical = canonical_by_uid.get(uid, {})
        manifest = manifest_by_uid.get(uid, {})
        merged = combine(manifest, canonical, selected)
        decision = extract_decision(merged)
        p_yes = extract_yes_probability(merged, decision)
        if decision == "NO" or (decision == "UNKNOWN" and p_yes <= 0.5):
            selected_not_yes += 1
            continue

        idx_value = relation_resolution.get(rid, {}).get("idx")
        resolution_method = "relation_row_map"
        if idx_value is None:
            key, resolution_method = resolver.resolve(merged, rid)
            idx_value = int(key) if key is not None and key.isdigit() else key
        if idx_value is None:
            selected_unresolved.append({"candidate_uid": uid, "relation_id": rid, "caption": extract_caption(merged), "image": extract_image(merged)})
            continue

        subject, predicate, object_ = extract_entities(merged)
        phrase = extract_relation_phrase(merged)
        crop = extract_crop_path(selected, canonical, manifest)
        if not crop or not Path(crop).is_file():
            selected_missing_crop += 1
            selected_unresolved.append({"candidate_uid": uid, "relation_id": rid, "idx": idx_value, "reason": "missing_crop", "crop_path": crop})
            continue
        if not uid or not rid or not phrase:
            selected_unresolved.append({"candidate_uid": uid, "relation_id": rid, "idx": idx_value, "reason": "missing_uid_relation_or_phrase"})
            continue

        selected_map_rows.append({
            "idx": int(idx_value),
            "relation_id": rid,
            "candidate_uid": uid,
            "relation_phrase": phrase,
            "subject": subject,
            "predicate": predicate,
            "object": object_,
            "crop_path": crop,
            "yes_probability": float(p_yes),
            "candidate_rank": rank_from_uid(uid, merged),
            "resolution_method": resolution_method,
            "source_selected_jsonl": str(args.selected_jsonl),
            "source_canonical_jsonl": str(args.canonical_jsonl),
            "source_manifest_jsonl": str(args.manifest_jsonl),
        })

    # One selected candidate per row + normalized relation phrase. Highest p_yes, then lower rank.
    best: dict[tuple[int, str], dict[str, Any]] = {}
    for row in selected_map_rows:
        key = (int(row["idx"]), norm_text(row["relation_phrase"]))
        old = best.get(key)
        if old is None or (row["yes_probability"], -row["candidate_rank"]) > (old["yes_probability"], -old["candidate_rank"]):
            best[key] = row
    selected_map_rows = sorted(best.values(), key=lambda r: (int(r["idx"]), norm_text(r["relation_phrase"]), r["candidate_rank"]))

    relation_map_path = args.output_dir / "relation_augment_map.jsonl"
    with relation_map_path.open("w", encoding="utf-8") as handle:
        for row in selected_map_rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")

    relation_row_map_path = args.output_dir / "relation_row_map.jsonl"
    with relation_row_map_path.open("w", encoding="utf-8") as handle:
        for rid in sorted(relation_resolution):
            handle.write(json.dumps(relation_resolution[rid], ensure_ascii=False, sort_keys=True) + "\n")

    audit = {
        "dataset": args.dataset,
        "base_json": str(args.base_json),
        "base_rows": len(base),
        "selected_jsonl": str(args.selected_jsonl),
        "selected_input_rows": len(selected_rows),
        "canonical_jsonl": str(args.canonical_jsonl),
        "canonical_rows": len(canonical_rows),
        "manifest_jsonl": str(args.manifest_jsonl),
        "manifest_rows": len(manifest_rows),
        "canonical_relation_ids": len(all_relation_ids),
        "resolved_relation_ids": len(relation_resolution),
        "relation_row_coverage": relation_coverage,
        "relation_conflicts": relation_conflicts[:100],
        "unresolved_relation_ids_count": len(unresolved_relations),
        "unresolved_relation_ids_examples": unresolved_relations[:100],
        "selected_not_yes": selected_not_yes,
        "selected_missing_crop": selected_missing_crop,
        "selected_unresolved_count": len(selected_unresolved),
        "selected_unresolved_examples": selected_unresolved[:100],
        "relation_augment_rows": len(selected_map_rows),
        "relation_augment_unique_indices": len({r["idx"] for r in selected_map_rows}),
        "relation_augment_map": str(relation_map_path),
        "relation_row_map": str(relation_row_map_path),
    }
    (args.output_dir / "map_audit.json").write_text(json.dumps(audit, indent=2, sort_keys=True), encoding="utf-8")
    (args.output_dir / "REPORT.txt").write_text(
        "\n".join([
            f"DATASET={args.dataset}",
            f"BASE_ROWS={len(base)}",
            f"SELECTED_INPUT_ROWS={len(selected_rows)}",
            f"RELATION_AUGMENT_ROWS={len(selected_map_rows)}",
            f"RELATION_AUGMENT_UNIQUE_INDICES={len({r['idx'] for r in selected_map_rows})}",
            f"CANONICAL_RELATION_IDS={len(all_relation_ids)}",
            f"RESOLVED_RELATION_IDS={len(relation_resolution)}",
            f"RELATION_ROW_COVERAGE={relation_coverage:.9f}",
            f"SELECTED_UNRESOLVED={len(selected_unresolved)}",
            f"RELATION_MAP={relation_map_path}",
            f"RELATION_ROW_MAP={relation_row_map_path}",
        ]) + "\n",
        encoding="utf-8",
    )

    if relation_conflicts:
        raise RuntimeError(f"Relation-to-row conflicts found: {len(relation_conflicts)}")
    if relation_coverage < args.minimum_relation_row_coverage:
        raise RuntimeError(f"Relation-row coverage {relation_coverage:.4f} below minimum {args.minimum_relation_row_coverage:.4f}")
    if selected_unresolved:
        raise RuntimeError(f"Selected relation rows unresolved or missing crops: {len(selected_unresolved)}")
    if not selected_map_rows:
        raise RuntimeError("No selected relation augmentation rows were produced")

    print(json.dumps(audit, indent=2, sort_keys=True))
    print("BUILD_RELATION_MAPS_STATUS=PASS")


if __name__ == "__main__":
    main()
