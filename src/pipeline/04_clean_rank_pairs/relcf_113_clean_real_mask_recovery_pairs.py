#!/usr/bin/env python3
"""Clean an existing-artifact GLIP recovery pool and render highlighted pairs.

This is a post-processing smoke test. It reads the separate v1_5_9 real-mask recovery
folder and writes a new, separate v1_5_10 folder. No model is rerun and none of
the original GLIP, GLIP+SAM, SAM, OneFormer, or depth artifacts are modified.

The script:
  * repairs proposal source provenance from existing metadata and paths;
  * clusters near-duplicate masks within each role;
  * keeps a deterministic cluster medoid / best-supported representative;
  * removes only near-identical cross-role subject/object masks;
  * preserves the established lexicographic pair ranking;
  * renders full, contextual, and isolated highlighted views for current,
    cleaned, and rejected-near-duplicate pairs;
  * writes verifier input only from the cleaned top pairs.
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import math
import os
import re
import shutil
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np


LOCKED_TOP_K = 20
NO_VALID_DISTINCT_PAIR_STATUS = "no_valid_distinct_subject_object_pair"


def safe_name(value: Any) -> str:
    text = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value or ""))
    return text.strip("_") or "item"


def norm_text(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(value or "").lower()).strip()


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise TypeError(f"Expected JSON object at {path}:{line_number}")
            rows.append(value)
    return rows


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_csv(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: List[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def as_float(value: Any, default: float = 0.0) -> float:
    try:
        if value in (None, "", "None", "nan", "NaN"):
            return default
        return float(value)
    except Exception:
        return default


def infer_source_kind(row: Dict[str, Any]) -> str:
    existing = norm_text(row.get("source_kind"))
    if existing and existing != "unknown":
        return existing.replace(" ", "_")
    joined = " ".join(
        str(row.get(key) or "")
        for key in (
            "source", "candidate_source", "mask_source", "proposal_source",
            "original_mask_path", "record_source_file", "mask_path",
        )
    ).lower()
    if "glip" in joined and "sam" in joined:
        if "independent" in joined:
            return "existing_independent_glip_sam"
        return "original_relation_glip_sam"
    if "oneformer" in joined and "sam" in joined:
        return "sam_oneformer_existing_glip_recovered"
    if "oneformer" in joined:
        return "oneformer_existing_glip_recovered"
    if "sam" in joined:
        return "sam_existing_glip_recovered"
    return "unknown_existing_glip_recovered"


def load_mask(path: str) -> np.ndarray:
    value = np.load(path, allow_pickle=True)
    if isinstance(value, np.ndarray) and value.dtype == object and value.shape == ():
        value = value.item()
    if isinstance(value, dict):
        for key in ("segmentation", "mask", "binary_mask"):
            if key in value:
                value = value[key]
                break
        else:
            if len(value) == 1:
                value = next(iter(value.values()))
    mask = np.asarray(value).squeeze().astype(bool)
    if mask.ndim != 2:
        raise ValueError(f"Expected 2D mask: {path}, shape={mask.shape}")
    return mask


def mask_bbox(mask: np.ndarray) -> Tuple[int, int, int, int]:
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return 0, 0, 1, 1
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def centroid(mask: np.ndarray) -> Tuple[float, float]:
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return 0.0, 0.0
    return float(xs.mean()), float(ys.mean())


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = int(np.logical_and(a, b).sum())
    union = int(np.logical_or(a, b).sum())
    return inter / max(1, union)


def overlap_metrics(a: np.ndarray, b: np.ndarray) -> Dict[str, float]:
    inter = int(np.logical_and(a, b).sum())
    area_a = int(a.sum())
    area_b = int(b.sum())
    union = area_a + area_b - inter
    ax, ay = centroid(a)
    bx, by = centroid(b)
    h, w = a.shape
    diag = max(1.0, math.hypot(w, h))
    return {
        "mask_iou": inter / max(1, union),
        "a_contained_in_b": inter / max(1, area_a),
        "b_contained_in_a": inter / max(1, area_b),
        "area_ratio": min(area_a, area_b) / max(1, max(area_a, area_b)),
        "normalized_center_distance": math.hypot(ax - bx, ay - by) / diag,
    }


def component_metrics(mask: np.ndarray) -> Dict[str, float]:
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    areas = [int(stats[index, cv2.CC_STAT_AREA]) for index in range(1, count)]
    total = int(mask.sum())
    largest = max(areas, default=0)
    x1, y1, x2, y2 = mask_bbox(mask)
    bbox_area = max(1, (x2 - x1) * (y2 - y1))
    return {
        "area": total,
        "component_count": len(areas),
        "largest_component_ratio": largest / max(1, total),
        "bbox_fill": total / bbox_area,
    }


def same_instance(
    a: np.ndarray,
    b: np.ndarray,
    cluster_iou: float,
    cluster_containment: float,
    cluster_center: float,
    cluster_area_ratio: float,
) -> Tuple[bool, Dict[str, float]]:
    metrics = overlap_metrics(a, b)
    direct = metrics["mask_iou"] >= cluster_iou
    nested_similar = (
        min(metrics["a_contained_in_b"], metrics["b_contained_in_a"]) >= cluster_containment
        and metrics["area_ratio"] >= cluster_area_ratio
        and metrics["normalized_center_distance"] <= cluster_center
    )
    return bool(direct or nested_similar), metrics


def union_find_clusters(adjacency: Sequence[Sequence[int]], size: int) -> List[List[int]]:
    parent = list(range(size))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for left, neighbors in enumerate(adjacency):
        for right in neighbors:
            union(left, right)
    groups: Dict[int, List[int]] = {}
    for index in range(size):
        groups.setdefault(find(index), []).append(index)
    return list(groups.values())


SOURCE_TRUST = {
    "original_relation_glip_sam": 1.00,
    "existing_independent_glip_sam": 0.94,
    "sam_oneformer_existing_glip_recovered": 0.90,
    "sam_existing_glip_recovered": 0.84,
    "oneformer_existing_glip_recovered": 0.80,
    "unknown_existing_glip_recovered": 0.68,
}


def cluster_role_candidates(
    candidates: Sequence[Dict[str, Any]],
    role: str,
    output_root: Path,
    cluster_iou: float,
    cluster_containment: float,
    cluster_center: float,
    cluster_area_ratio: float,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    masks = [load_mask(str(row["mask_path"])) for row in candidates]
    adjacency: List[List[int]] = [[] for _ in candidates]
    pair_cache: Dict[Tuple[int, int], Dict[str, float]] = {}
    for left in range(len(candidates)):
        for right in range(left + 1, len(candidates)):
            matched, metrics = same_instance(
                masks[left], masks[right], cluster_iou, cluster_containment,
                cluster_center, cluster_area_ratio,
            )
            pair_cache[(left, right)] = metrics
            if matched:
                adjacency[left].append(right)
                adjacency[right].append(left)
    clusters = union_find_clusters(adjacency, len(candidates))
    retained_dir = output_root / "retained_candidate_masks"
    retained_dir.mkdir(parents=True, exist_ok=True)
    retained: List[Dict[str, Any]] = []
    audit: List[Dict[str, Any]] = []

    for cluster_number, indices in enumerate(clusters):
        member_scores: List[Tuple[float, int, Dict[str, float]]] = []
        for index in indices:
            row = candidates[index]
            mask = masks[index]
            component = component_metrics(mask)
            if len(indices) == 1:
                mean_agreement = 1.0
            else:
                agreements = []
                for other in indices:
                    if other == index:
                        continue
                    key = (min(index, other), max(index, other))
                    agreements.append(pair_cache[key]["mask_iou"])
                mean_agreement = float(np.mean(agreements)) if agreements else 1.0
            source = infer_source_kind(row)
            entity_support = max(
                as_float(row.get("entity_score")),
                as_float(row.get("recovery_score")),
                as_float(row.get("glip_score")),
            )
            quality = (
                0.36 * SOURCE_TRUST.get(source, 0.60)
                + 0.30 * min(1.0, max(0.0, entity_support))
                + 0.24 * mean_agreement
                + 0.10 * component["largest_component_ratio"]
            )
            member_scores.append((quality, index, {**component, "mean_cluster_iou": mean_agreement}))
        member_scores.sort(key=lambda item: (-item[0], candidates[item[1]].get("candidate_id", "")))
        quality, selected_index, selected_metrics = member_scores[0]
        selected = dict(candidates[selected_index])
        selected_source = infer_source_kind(selected)
        new_id = f"clean_{role[0]}{len(retained):02d}"
        saved_path = retained_dir / f"{new_id}.npy"
        np.save(saved_path, masks[selected_index])
        selected.update({
            "original_candidate_id": selected.get("candidate_id"),
            "candidate_id": new_id,
            "role": role,
            "source_kind": selected_source,
            "mask_path": str(saved_path),
            "cluster_id": f"{role}_cluster_{cluster_number:02d}",
            "cluster_size": len(indices),
            "cluster_quality_score": quality,
            **selected_metrics,
        })
        retained.append(selected)
        member_ids = [str(candidates[index].get("candidate_id")) for index in indices]
        for score, index, metrics in member_scores:
            row = candidates[index]
            audit.append({
                "role": role,
                "cluster_id": selected["cluster_id"],
                "cluster_size": len(indices),
                "member_candidate_id": row.get("candidate_id"),
                "member_source_kind_before": row.get("source_kind"),
                "member_source_kind_fixed": infer_source_kind(row),
                "member_mask_path": row.get("mask_path"),
                "member_original_mask_path": row.get("original_mask_path", ""),
                "selected_candidate_id": selected["candidate_id"],
                "selected_original_candidate_id": selected["original_candidate_id"],
                "selected": index == selected_index,
                "quality_score": score,
                "cluster_members": "|".join(member_ids),
                **metrics,
            })
    return retained, audit


def edge_gap(a: np.ndarray, b: np.ndarray) -> float:
    if np.logical_and(a, b).any():
        return 0.0
    distance = cv2.distanceTransform((~a).astype(np.uint8), cv2.DIST_L2, 5)
    values = distance[b]
    return float(values.min()) if values.size else float("inf")


def load_depth(path: Optional[str], height: int, width: int) -> Optional[np.ndarray]:
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        return None
    value = np.load(p, allow_pickle=True)
    if isinstance(value, np.ndarray) and value.dtype == object and value.shape == ():
        value = value.item()
    if isinstance(value, dict):
        for key in ("depth", "predicted_depth", "array"):
            if key in value:
                value = value[key]
                break
    depth = np.asarray(value).squeeze().astype(np.float32)
    if depth.shape != (height, width):
        depth = cv2.resize(depth, (width, height), interpolation=cv2.INTER_CUBIC)
    return depth


def depth_stat(depth: Optional[np.ndarray], mask: np.ndarray) -> Optional[float]:
    if depth is None or not mask.any():
        return None
    values = depth[mask]
    values = values[np.isfinite(values)]
    return float(np.median(values)) if values.size else None


def pair_metrics(subject: np.ndarray, obj: np.ndarray, depth: Optional[np.ndarray]) -> Dict[str, Any]:
    h, w = subject.shape
    diag = max(1.0, math.hypot(w, h))
    sx, sy = centroid(subject)
    ox, oy = centroid(obj)
    sdepth = depth_stat(depth, subject)
    odepth = depth_stat(depth, obj)
    if depth is not None:
        finite = depth[np.isfinite(depth)]
        low, high = np.percentile(finite, [5, 95]) if finite.size else (0.0, 1.0)
        depth_scale = max(1e-6, float(high - low))
    else:
        depth_scale = 1.0
    overlap = overlap_metrics(subject, obj)
    return {
        "normalized_edge_gap": edge_gap(subject, obj) / diag,
        "normalized_center_distance": math.hypot(sx - ox, sy - oy) / diag,
        "normalized_depth_difference": (
            abs(sdepth - odepth) / depth_scale
            if sdepth is not None and odepth is not None else 0.0
        ),
        "mask_iou": overlap["mask_iou"],
        "subject_contained_in_object": overlap["a_contained_in_b"],
        "object_contained_in_subject": overlap["b_contained_in_a"],
        "area_ratio": overlap["area_ratio"],
        "subject_depth_median": sdepth,
        "object_depth_median": odepth,
    }


def cross_role_near_duplicate(
    metrics: Dict[str, Any],
    duplicate_iou: float,
    duplicate_containment: float,
    duplicate_area_ratio: float,
    duplicate_center: float,
) -> Tuple[bool, str]:
    if as_float(metrics.get("mask_iou")) >= duplicate_iou:
        return True, "cross_role_iou"
    if (
        as_float(metrics.get("subject_contained_in_object")) >= duplicate_containment
        and as_float(metrics.get("object_contained_in_subject")) >= duplicate_containment
        and as_float(metrics.get("area_ratio")) >= duplicate_area_ratio
        and as_float(metrics.get("normalized_center_distance")) <= duplicate_center
    ):
        return True, "cross_role_bidirectional_containment"
    return False, ""


def ranking_key(row: Dict[str, Any]) -> Tuple[Any, ...]:
    return (
        as_float(row.get("normalized_edge_gap"), float("inf")),
        as_float(row.get("normalized_center_distance"), float("inf")),
        as_float(row.get("normalized_depth_difference"), float("inf")),
        -as_float(row.get("entity_pair_score")),
        str(row.get("pair_key", "")),
    )


def build_top_k_contract(
    available_valid_pairs: int,
) -> Dict[str, Any]:
    available = max(0, int(available_valid_pairs))
    selected = min(LOCKED_TOP_K, available)

    return {
        "requested_top_k": LOCKED_TOP_K,
        "available_valid_pairs": available,
        "selected_top_k": selected,
        "shortage": available < LOCKED_TOP_K,
        "shortage_count": max(
            0,
            LOCKED_TOP_K - available,
        ),
    }


def annotate(canvas: np.ndarray, lines: Sequence[str]) -> np.ndarray:
    output = canvas.copy()
    y = 24
    for line in lines:
        cv2.putText(output, line[:155], (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(output, line[:155], (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (15, 15, 15), 1, cv2.LINE_AA)
        y += 20
    return output


def overlay_pair(image: np.ndarray, subject: np.ndarray, obj: np.ndarray) -> np.ndarray:
    canvas = image.copy()
    red = np.array([0, 0, 255], dtype=np.float32)
    blue = np.array([255, 0, 0], dtype=np.float32)
    canvas[subject] = (0.55 * canvas[subject] + 0.45 * red).astype(np.uint8)
    canvas[obj] = (0.55 * canvas[obj] + 0.45 * blue).astype(np.uint8)
    overlap = np.logical_and(subject, obj)
    canvas[overlap] = np.array([255, 0, 255], dtype=np.uint8)
    for mask, color in ((subject, (0, 0, 255)), (obj, (255, 0, 0))):
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(canvas, contours, -1, color, 2)
    return canvas


def isolated_pair(image: np.ndarray, subject: np.ndarray, obj: np.ndarray) -> np.ndarray:
    canvas = np.full_like(image, 255)
    union = np.logical_or(subject, obj)
    canvas[union] = image[union]
    return overlay_pair(canvas, subject, obj)


def crop_union(view: np.ndarray, subject: np.ndarray, obj: np.ndarray, padding: float = 0.18) -> np.ndarray:
    union = np.logical_or(subject, obj)
    x1, y1, x2, y2 = mask_bbox(union)
    h, w = union.shape
    pad = max(20, int(round(max(x2 - x1, y2 - y1) * padding)))
    return view[max(0, y1 - pad):min(h, y2 + pad), max(0, x1 - pad):min(w, x2 + pad)]


def render_pair_views(
    image: np.ndarray,
    subject: np.ndarray,
    obj: np.ndarray,
    row: Dict[str, Any],
    output_dir: Path,
    prefix: str,
) -> Dict[str, str]:
    lines = [
        f"{prefix} rank={row.get('candidate_rank', '')} pair={row.get('pair_key', '')}",
        f"S={row.get('subject_source_kind', '')} | O={row.get('object_source_kind', '')}",
        (
            f"edge={as_float(row.get('normalized_edge_gap')):.4f} "
            f"center={as_float(row.get('normalized_center_distance')):.4f} "
            f"depth={as_float(row.get('normalized_depth_difference')):.4f} "
            f"IoU={as_float(row.get('mask_iou')):.3f}"
        ),
    ]
    stem = f"rank_{int(row.get('candidate_rank', 0)):04d}_{safe_name(row.get('pair_key'))}"
    raw_overlay = overlay_pair(image, subject, obj)
    full = annotate(raw_overlay, lines)
    context = annotate(crop_union(raw_overlay, subject, obj), lines)
    isolated = annotate(isolated_pair(image, subject, obj), lines)
    paths: Dict[str, str] = {}
    for name, view in (("full", full), ("context", context), ("isolated", isolated)):
        path = output_dir / f"{stem}_{name}.jpg"
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), view, [cv2.IMWRITE_JPEG_QUALITY, 92])
        paths[f"{prefix}_{name}_path"] = str(path)
    return paths


def make_contact_sheet(rows: Sequence[Dict[str, Any]], image_key: str, output: Path, title: str, limit: int = 20) -> None:
    selected = list(rows[:limit])
    if not selected:
        canvas = np.full((240, 600, 3), 255, dtype=np.uint8)
        cv2.putText(canvas, "No pairs", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 2)
        output.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output), canvas)
        return
    tiles: List[np.ndarray] = []
    for row in selected:
        image = cv2.imread(str(row.get(image_key, "")))
        if image is None:
            continue
        image = cv2.resize(image, (420, max(1, int(image.shape[0] * 420 / image.shape[1]))))
        header = np.full((52, 420, 3), 255, dtype=np.uint8)
        cv2.putText(header, f"rank {row.get('candidate_rank')} {row.get('pair_key')}", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(header, f"IoU={as_float(row.get('mask_iou')):.3f} {row.get('rejection_reason','')}", (8, 39), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 1, cv2.LINE_AA)
        tiles.append(np.vstack([header, image]))
    columns = 2
    tile_height = max(tile.shape[0] for tile in tiles)
    rows_count = math.ceil(len(tiles) / columns)
    sheet = np.full((70 + rows_count * tile_height, columns * 420, 3), 238, dtype=np.uint8)
    cv2.putText(sheet, title[:100], (12, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2, cv2.LINE_AA)
    for index, tile in enumerate(tiles):
        r, c = divmod(index, columns)
        sheet[70 + r * tile_height:70 + r * tile_height + tile.shape[0], c * 420:(c + 1) * 420] = tile
    output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])


def relative(path: str, root: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(root.resolve()))
    except Exception:
        return path


def build_html(
    output_root: Path,
    summary: Dict[str, Any],
    current_rows: Sequence[Dict[str, Any]],
    cleaned_rows: Sequence[Dict[str, Any]],
    rejected_rows: Sequence[Dict[str, Any]],
) -> None:
    browser: List[Dict[str, Any]] = []
    for category, rows in (("current", current_rows), ("cleaned", cleaned_rows), ("rejected", rejected_rows)):
        for row in rows:
            record = dict(row)
            record["category"] = category
            for key in list(record):
                if key.endswith("_path") and record[key]:
                    record[key] = relative(str(record[key]), output_root)
            browser.append(record)
    page = f"""<!doctype html><html><head><meta charset='utf-8'><title>Cleaned recovery pair smoke</title>
<style>
body{{margin:0;font-family:Arial,sans-serif;background:#10161d;color:#edf2f7}}header{{position:sticky;top:0;background:#1a2632;padding:12px;z-index:10;border-bottom:1px solid #40515f}}main{{max-width:1600px;margin:auto;padding:18px}}section{{background:#17212b;border:1px solid #354554;border-radius:12px;padding:16px;margin:16px 0}}button,select{{padding:8px;background:#293947;color:white;border:1px solid #607080;border-radius:6px}}.viewer{{display:grid;grid-template-columns:2fr 1fr;gap:16px}}img{{width:100%;max-height:820px;object-fit:contain;background:white}}table{{width:100%;border-collapse:collapse}}td,th{{padding:6px;border-bottom:1px solid #354554;text-align:left;vertical-align:top}}pre{{white-space:pre-wrap;background:#0c1218;padding:12px;border-radius:8px}}.grid{{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}}@media(max-width:900px){{.viewer,.grid{{grid-template-columns:1fr}}}}
</style></head><body>
<header><button onclick='prev()'>← Previous</button> <button onclick='next()'>Next →</button>
<select id='category' onchange='filterRows()'><option value='cleaned'>Cleaned</option><option value='current'>Current</option><option value='rejected'>Rejected near-duplicate</option><option value='all'>All</option></select>
<select id='view' onchange='render()'><option value='context'>Context crop</option><option value='full'>Full image</option><option value='isolated'>Isolated masks</option></select>
<select id='jump' onchange='jumpTo(this.value)'></select><span id='status'></span></header>
<main><section><h1>Existing-artifact recovery: current vs cleaned highlighted pairs</h1><p>Red = subject, blue = object, magenta = overlap. No model was rerun.</p><pre>{html.escape(json.dumps(summary, indent=2, ensure_ascii=False))}</pre></section>
<section><h2>Top-20 contact sheets</h2><div class='grid'><a href='current_top20_contact_sheet.jpg'><img src='current_top20_contact_sheet.jpg'></a><a href='cleaned_top20_contact_sheet.jpg'><img src='cleaned_top20_contact_sheet.jpg'></a><a href='rejected_top20_contact_sheet.jpg'><img src='rejected_top20_contact_sheet.jpg'></a></div></section>
<section><h2>Pair browser</h2><div class='viewer'><div><a id='link' target='_blank'><img id='image'></a></div><div><h3 id='title'></h3><table id='details'></table></div></div></section></main>
<script>
const all={json.dumps(browser, ensure_ascii=False)};let visible=[];let index=0;
function filterRows(){{const c=document.getElementById('category').value;visible=c==='all'?[...all]:all.filter(r=>r.category===c);index=0;populate();render();}}
function populate(){{const s=document.getElementById('jump');s.innerHTML='';visible.forEach((r,i)=>{{const o=document.createElement('option');o.value=i;o.textContent=`${{r.category}} rank=${{r.candidate_rank}} ${{r.pair_key}}`;s.appendChild(o)}})}}
function pathFor(r){{const v=document.getElementById('view').value;return r[`${{r.category}}_${{v}}_path`]||r[`cleaned_${{v}}_path`]||r[`current_${{v}}_path`]||r[`rejected_${{v}}_path`]}}
function render(){{if(!visible.length){{document.getElementById('status').textContent=' no rows';return}}const r=visible[index];document.getElementById('jump').value=index;const p=pathFor(r);document.getElementById('image').src=p;document.getElementById('link').href=p;document.getElementById('title').textContent=`${{r.category}} rank=${{r.candidate_rank}} ${{r.pair_key}}`;document.getElementById('status').textContent=` ${{index+1}}/${{visible.length}}`;const keys=['subject_candidate_id','object_candidate_id','subject_source_kind','object_source_kind','normalized_edge_gap','normalized_center_distance','normalized_depth_difference','mask_iou','subject_contained_in_object','object_contained_in_subject','area_ratio','entity_pair_score','rejection_reason'];document.getElementById('details').innerHTML=keys.map(k=>`<tr><th>${{k}}</th><td>${{r[k]??''}}</td></tr>`).join('')}}
function prev(){{if(!visible.length)return;index=(index-1+visible.length)%visible.length;render()}}function next(){{if(!visible.length)return;index=(index+1)%visible.length;render()}}function jumpTo(v){{index=Number(v);render()}}document.addEventListener('keydown',e=>{{if(e.key==='ArrowLeft')prev();if(e.key==='ArrowRight')next()}});filterRows();
</script></body></html>"""
    (output_root / "index.html").write_text(page, encoding="utf-8")


def is_no_valid_pair_summary(summary: Dict[str, Any]) -> bool:
    return (
        summary.get("relation_result_status")
        == NO_VALID_DISTINCT_PAIR_STATUS
        and summary.get("duplicate_pair_fabricated") is False
    )


def write_no_valid_pair_outputs(
    output_root: Path,
    source_root: Path,
    source_summary: Dict[str, Any],
    diagnostics: Dict[str, Any],
) -> None:
    write_jsonl(output_root / "retained_subject_candidates_cleaned.jsonl", [])
    write_jsonl(output_root / "retained_object_candidates_cleaned.jsonl", [])
    write_csv(output_root / "candidate_cluster_audit.csv", [])
    write_csv(output_root / "all_current_pairs.csv", [])
    write_csv(output_root / "all_cleaned_pairs.csv", [])
    write_csv(output_root / "rejected_near_duplicate_pairs.csv", [])
    write_csv(output_root / "top_cleaned_pairs.csv", [])
    write_jsonl(output_root / "verifier_input.jsonl", [])
    make_contact_sheet([], "current_context_path", output_root / "current_top20_contact_sheet.jpg", "Current augmented top 20", 20)
    make_contact_sheet([], "cleaned_context_path", output_root / "cleaned_top20_contact_sheet.jpg", "Cleaned top 20", 20)
    make_contact_sheet([], "rejected_context_path", output_root / "rejected_top20_contact_sheet.jpg", "Rejected cross-role near-duplicates", 20)
    top_k_contract = build_top_k_contract(0)
    summary = {
        "pipeline_item_id": source_summary.get("pipeline_item_id"),
        "relation_id": source_summary.get("relation_id") or source_summary.get("pipeline_item_id"),
        "caption": source_summary.get("caption"),
        "caption_id": source_summary.get("caption_id") or source_summary.get("caption_key_selected"),
        "source_key": source_summary.get("source_key") or source_summary.get("caption_key_selected"),
        "subject": source_summary.get("subject"),
        "relation": source_summary.get("relation"),
        "object": source_summary.get("object"),
        "relation_family": source_summary.get("relation_family"),
        "image_path": source_summary.get("read_only_inputs", {}).get("image_path"),
        "relation_result_status": NO_VALID_DISTINCT_PAIR_STATUS,
        "upstream_relation_result_status": source_summary.get("relation_result_status"),
        "upstream_terminal_result": True,
        "upstream_terminal_reason": source_summary.get("terminal_result_reason"),
        "duplicate_pair_fabricated": False,
        "important": (
            "Stage03 reported no valid distinct subject-object pair; "
            "Stage04 preserves the relation as a deterministic zero-pair shortage."
        ),
        "read_only_input_root": str(source_root),
        "separate_output_root": str(output_root),
        "input_mask_loading_diagnostics": diagnostics,
        "top_k_contract": top_k_contract,
        "counts": {
            "requested_top_k": top_k_contract["requested_top_k"],
            "available_valid_pairs": 0,
            "selected_top_k": 0,
            "top_k_shortage": 1,
            "top_k_shortage_count": top_k_contract["shortage_count"],
            "input_subject_candidates": 0,
            "input_object_candidates": 0,
            "cleaned_subject_instances": 0,
            "cleaned_object_instances": 0,
            "current_pairs": 0,
            "cleaned_pairs": 0,
            "rejected_cross_role_near_duplicates": 0,
            "top_pairs_for_verifier": 0,
            "current_pairs_rendered": 0,
            "cleaned_pairs_rendered": 0,
            "rejected_pairs_rendered": 0,
        },
        "outputs": {
            "candidate_cluster_audit": str(output_root / "candidate_cluster_audit.csv"),
            "all_current_pairs": str(output_root / "all_current_pairs.csv"),
            "all_cleaned_pairs": str(output_root / "all_cleaned_pairs.csv"),
            "rejected_pairs": str(output_root / "rejected_near_duplicate_pairs.csv"),
            "top_cleaned_pairs": str(output_root / "top_cleaned_pairs.csv"),
            "verifier_input": str(output_root / "verifier_input.jsonl"),
            "review_html": str(output_root / "index.html"),
        },
    }
    (output_root / "cleaned_pair_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    build_html(output_root, summary, [], [], [])
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def is_within(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except Exception:
        return False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--existing_recovery_root", required=True)
    parser.add_argument("--output_root", required=True)
    parser.add_argument("--cluster_iou", type=float, default=0.72)
    parser.add_argument("--cluster_containment", type=float, default=0.88)
    parser.add_argument("--cluster_center", type=float, default=0.025)
    parser.add_argument("--cluster_area_ratio", type=float, default=0.62)
    parser.add_argument("--cross_role_duplicate_iou", type=float, default=0.85)
    parser.add_argument("--cross_role_duplicate_containment", type=float, default=0.94)
    parser.add_argument("--cross_role_duplicate_area_ratio", type=float, default=0.75)
    parser.add_argument("--cross_role_duplicate_center", type=float, default=0.015)
    parser.add_argument(
        "--top_pairs",
        type=int,
        default=LOCKED_TOP_K,
    )
    parser.add_argument("--render_pair_limit", type=int, default=1000)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if args.top_pairs != LOCKED_TOP_K:
        raise ValueError(
            f"Stage04 Top-K is locked to {LOCKED_TOP_K}; "
            f"received {args.top_pairs}"
        )

    source_root = Path(args.existing_recovery_root).resolve()
    output_root = Path(args.output_root).resolve()
    if output_root == source_root or is_within(output_root, source_root):
        raise RuntimeError("Output must be a separate sibling folder, not inside the real-mask recovery input folder")
    if output_root.exists():
        if not args.force:
            raise FileExistsError(f"Output exists: {output_root}; use --force")
        shutil.rmtree(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    required = {
        "summary": source_root / "recovery_summary.json",
        "subjects": source_root / "retained_subject_candidates.jsonl",
        "objects": source_root / "retained_object_candidates.jsonl",
        "pairs": source_root / "all_augmented_pair_metrics.csv",
    }
    for path in required.values():
        if not path.exists():
            raise FileNotFoundError(path)
    source_summary = json.loads(required["summary"].read_text(encoding="utf-8"))
    diagnostics = source_summary.get("mask_loading_diagnostics", {})
    if int(diagnostics.get("box_fallback_masks_created", -1)) != 0:
        raise RuntimeError(
            "Input recovery is unsafe: expected box_fallback_masks_created == 0; "
            f"got {diagnostics.get('box_fallback_masks_created')}"
        )
    subjects = read_jsonl(required["subjects"])
    objects = read_jsonl(required["objects"])
    current_rows = read_csv(required["pairs"])
    if is_no_valid_pair_summary(source_summary):
        if subjects or objects or current_rows:
            raise RuntimeError(
                "Terminal no-pair Stage03 input has nonempty candidate or pair files"
            )
        write_no_valid_pair_outputs(
            output_root,
            source_root,
            source_summary,
            diagnostics,
        )
        return
    if not current_rows:
        raise RuntimeError("No current pairs")
    image_path = Path(str(current_rows[0]["image_path"])).resolve()
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(image_path)
    height, width = image.shape[:2]
    depth_path = source_summary.get("read_only_inputs", {}).get("depth_path")
    depth = load_depth(depth_path, height, width)

    fixed_subjects = [{**row, "source_kind": infer_source_kind(row)} for row in subjects]
    fixed_objects = [{**row, "source_kind": infer_source_kind(row)} for row in objects]
    clean_subjects, subject_audit = cluster_role_candidates(
        fixed_subjects, "subject", output_root, args.cluster_iou,
        args.cluster_containment, args.cluster_center, args.cluster_area_ratio,
    )
    clean_objects, object_audit = cluster_role_candidates(
        fixed_objects, "object", output_root, args.cluster_iou,
        args.cluster_containment, args.cluster_center, args.cluster_area_ratio,
    )
    write_jsonl(output_root / "retained_subject_candidates_cleaned.jsonl", clean_subjects)
    write_jsonl(output_root / "retained_object_candidates_cleaned.jsonl", clean_objects)
    write_csv(output_root / "candidate_cluster_audit.csv", subject_audit + object_audit)

    # Reconstruct current pair overlap metrics and render the current ranking.
    current_pair_rows: List[Dict[str, Any]] = []
    for rank, raw in enumerate(sorted(current_rows, key=ranking_key)):
        row = dict(raw)
        row["candidate_rank"] = rank
        smask = load_mask(str(row["subject_mask_path"]))
        omask = load_mask(str(row["object_mask_path"]))
        row.update(pair_metrics(smask, omask, depth))
        row["subject_source_kind"] = infer_source_kind({
            "source_kind": row.get("subject_source_kind"),
            "source": row.get("subject_source"),
            "mask_path": row.get("subject_mask_path"),
        })
        row["object_source_kind"] = infer_source_kind({
            "source_kind": row.get("object_source_kind"),
            "source": row.get("object_source"),
            "mask_path": row.get("object_mask_path"),
        })
        if rank < args.render_pair_limit:
            row.update(render_pair_views(image, smask, omask, row, output_root / "current_pairs", "current"))
        current_pair_rows.append(row)

    cleaned_rows: List[Dict[str, Any]] = []
    rejected_rows: List[Dict[str, Any]] = []
    for subject in clean_subjects:
        smask = load_mask(str(subject["mask_path"]))
        for obj in clean_objects:
            omask = load_mask(str(obj["mask_path"]))
            metrics = pair_metrics(smask, omask, depth)
            pair_key = f"{subject['candidate_id']}_{obj['candidate_id']}"
            base = {
                "pipeline_item_id": source_summary.get("pipeline_item_id"),
                "pair_key": pair_key,
                "subject_candidate_id": subject["candidate_id"],
                "object_candidate_id": obj["candidate_id"],
                "subject_original_candidate_id": subject.get("original_candidate_id"),
                "object_original_candidate_id": obj.get("original_candidate_id"),
                "subject": source_summary.get("subject"),
                "relation": source_summary.get("relation"),
                "predicate": source_summary.get("relation"),
                "object": source_summary.get("object"),
                "caption": current_rows[0].get("caption"),
                "image_path": str(image_path),
                "subject_mask_path": subject["mask_path"],
                "object_mask_path": obj["mask_path"],
                "subject_source": subject.get("source"),
                "object_source": obj.get("source"),
                "subject_source_kind": subject.get("source_kind"),
                "object_source_kind": obj.get("source_kind"),
                "subject_entity_score": max(as_float(subject.get("entity_score")), as_float(subject.get("recovery_score"))),
                "object_entity_score": max(as_float(obj.get("entity_score")), as_float(obj.get("recovery_score"))),
                "entity_pair_score": min(
                    max(as_float(subject.get("entity_score")), as_float(subject.get("recovery_score"))),
                    max(as_float(obj.get("entity_score")), as_float(obj.get("recovery_score"))),
                ),
                **metrics,
            }
            duplicate, reason = cross_role_near_duplicate(
                base, args.cross_role_duplicate_iou,
                args.cross_role_duplicate_containment,
                args.cross_role_duplicate_area_ratio,
                args.cross_role_duplicate_center,
            )
            if duplicate:
                base["rejection_reason"] = reason
                rejected_rows.append(base)
            else:
                cleaned_rows.append(base)

    cleaned_rows.sort(key=ranking_key)
    rejected_rows.sort(key=ranking_key)
    for rank, row in enumerate(cleaned_rows):
        row["candidate_rank"] = rank
        if rank < args.render_pair_limit:
            row.update(render_pair_views(
                image, load_mask(str(row["subject_mask_path"])), load_mask(str(row["object_mask_path"])),
                row, output_root / "cleaned_pairs", "cleaned",
            ))
    for rank, row in enumerate(rejected_rows):
        row["candidate_rank"] = rank
        if rank < args.render_pair_limit:
            row.update(render_pair_views(
                image, load_mask(str(row["subject_mask_path"])), load_mask(str(row["object_mask_path"])),
                row, output_root / "rejected_near_duplicate_pairs", "rejected",
            ))

    write_csv(output_root / "all_current_pairs.csv", current_pair_rows)
    write_csv(output_root / "all_cleaned_pairs.csv", cleaned_rows)
    write_csv(output_root / "rejected_near_duplicate_pairs.csv", rejected_rows)
    top_k_contract = build_top_k_contract(
        len(cleaned_rows)
    )
    top_cleaned = [
        dict(row)
        for row in cleaned_rows[
            : top_k_contract["selected_top_k"]
        ]
    ]
    write_csv(output_root / "top_cleaned_pairs.csv", top_cleaned)
    write_jsonl(output_root / "verifier_input.jsonl", top_cleaned)

    make_contact_sheet(current_pair_rows, "current_context_path", output_root / "current_top20_contact_sheet.jpg", "Current augmented top 20", 20)
    make_contact_sheet(cleaned_rows, "cleaned_context_path", output_root / "cleaned_top20_contact_sheet.jpg", "Cleaned top 20", 20)
    make_contact_sheet(rejected_rows, "rejected_context_path", output_root / "rejected_top20_contact_sheet.jpg", "Rejected cross-role near-duplicates", 20)

    summary = {
        "pipeline_item_id": source_summary.get("pipeline_item_id"),
        "architecture": "v1_5_9 existing-artifact real-mask recovery -> provenance repair -> within-role clustering -> cross-role near-duplicate safety -> unchanged ranking -> final verifier",
        "important": "No model rerun; original preprocessing folders and v1_5_9 folder are read-only",
        "read_only_input_root": str(source_root),
        "separate_output_root": str(output_root),
        "input_mask_loading_diagnostics": diagnostics,
        "thresholds": {
            "cluster_iou": args.cluster_iou,
            "cluster_containment": args.cluster_containment,
            "cluster_center": args.cluster_center,
            "cluster_area_ratio": args.cluster_area_ratio,
            "cross_role_duplicate_iou": args.cross_role_duplicate_iou,
            "cross_role_duplicate_containment": args.cross_role_duplicate_containment,
            "cross_role_duplicate_area_ratio": args.cross_role_duplicate_area_ratio,
            "cross_role_duplicate_center": args.cross_role_duplicate_center,
        },
        "top_k_contract": top_k_contract,
        "ranking_contract": [
            "normalized_edge_gap_ascending",
            "normalized_center_distance_ascending",
            "normalized_depth_difference_ascending",
            "entity_pair_score_descending",
            "pair_key_ascending_stable_tiebreak",
        ],
        "counts": {
            "requested_top_k": (
                top_k_contract["requested_top_k"]
            ),
            "available_valid_pairs": (
                top_k_contract["available_valid_pairs"]
            ),
            "selected_top_k": (
                top_k_contract["selected_top_k"]
            ),
            "top_k_shortage": int(
                top_k_contract["shortage"]
            ),
            "top_k_shortage_count": (
                top_k_contract["shortage_count"]
            ),
            "input_subject_candidates": len(subjects),
            "input_object_candidates": len(objects),
            "cleaned_subject_instances": len(clean_subjects),
            "cleaned_object_instances": len(clean_objects),
            "current_pairs": len(current_pair_rows),
            "cleaned_pairs": len(cleaned_rows),
            "rejected_cross_role_near_duplicates": len(rejected_rows),
            "top_pairs_for_verifier": len(top_cleaned),
            "current_pairs_rendered": min(len(current_pair_rows), args.render_pair_limit),
            "cleaned_pairs_rendered": min(len(cleaned_rows), args.render_pair_limit),
            "rejected_pairs_rendered": min(len(rejected_rows), args.render_pair_limit),
        },
        "ranking_method": "unchanged edge gap -> centre distance -> depth difference -> entity score -> stable pair_key tie-break",
        "outputs": {
            "candidate_cluster_audit": str(output_root / "candidate_cluster_audit.csv"),
            "all_current_pairs": str(output_root / "all_current_pairs.csv"),
            "all_cleaned_pairs": str(output_root / "all_cleaned_pairs.csv"),
            "rejected_pairs": str(output_root / "rejected_near_duplicate_pairs.csv"),
            "top_cleaned_pairs": str(output_root / "top_cleaned_pairs.csv"),
            "verifier_input": str(output_root / "verifier_input.jsonl"),
            "review_html": str(output_root / "index.html"),
        },
    }
    (output_root / "cleaned_pair_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    build_html(output_root, summary, current_pair_rows, cleaned_rows, rejected_rows)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
