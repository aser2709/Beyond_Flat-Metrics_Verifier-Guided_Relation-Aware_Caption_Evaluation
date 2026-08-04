#!/usr/bin/env python3
"""
Build OpenImages-style no-background outline relation crops for standard benchmarks.

Input:
  relation JSONL from relcf_50.

Output:
  JSONL for VLM verifier with:
    crop_path = crop_outline_nobg_outline_pad022_ctx012_edge03.jpg

For each relation folder, creates:
  crop_clean_nobg.jpg
  crop_clean_nobg.png
  crop_boxes_only.jpg
  subject_mask.npy
  object_mask.npy
  crop_clean_nobg_outline_pad022_ctx012_edge03.jpg
  crop_outline_nobg_outline_pad022_ctx012_edge03.jpg
  metadata.json
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


STUFF_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush", "banner", "blanket", "bridge", "cardboard",
    "counter", "curtain", "door-stuff", "floor-wood", "flower", "fruit",
    "gravel", "house", "light", "mirror-stuff", "net", "pillow", "platform",
    "playingfield", "railroad", "river", "road", "roof", "sand", "sea", "shelf",
    "snow", "stairs", "tent", "towel", "wall-brick", "wall-stone", "wall-tile",
    "wall-wood", "water-other", "window-blind", "window-other", "tree-merged",
    "fence-merged", "ceiling-merged", "sky-other-merged", "cabinet-merged",
    "table-merged", "floor-other-merged", "pavement-merged", "mountain-merged",
    "grass-merged", "dirt-merged", "paper-merged", "food-other-merged",
    "building-other-merged", "rock-merged", "wall-other-merged", "rug-merged",
]


STOPWORDS = {
    "a", "an", "the", "one", "two", "three", "four", "five", "six", "seven",
    "first", "second", "third", "fourth", "fifth",
    "young", "little", "large", "small", "big", "clear", "blue", "red", "green",
    "yellow", "black", "white", "brown", "gray", "grey", "colorful", "rusty",
    "furry", "wooden", "bright", "brightly", "painted", "custom",
    "of", "with", "in", "on", "at", "by", "near",
}


def norm_text(x: Any) -> str:
    x = str(x).lower()
    x = x.replace("_", " ").replace("-", " ")
    x = re.sub(r"[^a-z0-9\s]", " ", x)
    return " ".join(x.split())


def content_tokens(x: Any) -> List[str]:
    toks = []
    for t in norm_text(x).split():
        if t in STOPWORDS:
            continue
        if t.endswith("s") and len(t) > 3:
            t = t[:-1]
        toks.append(t)
    return toks


def token_score(query: str, candidate: str) -> float:
    qn = norm_text(query)
    cn = norm_text(candidate)

    if not qn or not cn:
        return 0.0

    if qn == cn:
        return 10.0
    if qn in cn or cn in qn:
        return 7.0

    qt = set(content_tokens(qn))
    ct = set(content_tokens(cn))

    if not qt or not ct:
        return 0.0

    inter = len(qt & ct)
    if inter == 0:
        return 0.0

    return 4.0 * inter / max(len(qt), len(ct))


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if not isinstance(obj, dict):
                raise ValueError(f"Expected JSON object at {path}:{line_no}")
            rows.append(obj)
    return rows


def mask_bbox(mask: np.ndarray) -> Optional[List[int]]:
    mask = np.asarray(mask).astype(bool)
    if mask.sum() == 0:
        return None
    ys, xs = np.where(mask)
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def find_bbox_from_mask(mask: np.ndarray) -> List[int]:
    bb = mask_bbox(mask)
    if bb is None:
        return [0, 0, 1, 1]
    x1, y1, x2, y2 = bb
    return [x1, y1, max(1, x2 - x1), max(1, y2 - y1)]


def iou(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a).astype(bool)
    b = np.asarray(b).astype(bool)
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter / union) if union else 0.0


def max_filter_bool(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask.astype(bool)
    img = Image.fromarray((mask.astype(np.uint8) * 255), mode="L")
    size = 2 * int(radius) + 1
    return np.array(img.filter(ImageFilter.MaxFilter(size=size))) > 0


def min_filter_bool(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask.astype(bool)
    img = Image.fromarray((mask.astype(np.uint8) * 255), mode="L")
    size = 2 * int(radius) + 1
    return np.array(img.filter(ImageFilter.MinFilter(size=size))) > 0


def make_boundary(mask: np.ndarray, outline_px: int = 3) -> np.ndarray:
    mask = mask.astype(bool)
    dil = max_filter_bool(mask, outline_px)
    ero = min_filter_bool(mask, outline_px)
    return np.logical_and(dil, np.logical_not(ero))


def make_outer_outline(mask: np.ndarray, outline_px: int = 3, gap_px: int = 2) -> np.ndarray:
    """
    Outside-only outline.

    Instead of drawing directly on the mask boundary, this draws a ring outside the object:
      outer = dilate(mask, gap + outline)
      inner = dilate(mask, gap)
      outline = outer - inner

    This leaves a small visual gap between the object pixels and the colored outline,
    so the outline does not cover important details such as hands, held objects, or contact areas.
    """
    mask = mask.astype(bool)
    inner = max_filter_bool(mask, max(0, int(gap_px)))
    outer = max_filter_bool(mask, max(0, int(gap_px)) + max(1, int(outline_px)))
    return np.logical_and(outer, np.logical_not(inner))


def crop_outline_pixel_counts(
    subj_mask: np.ndarray,
    obj_mask: np.ndarray,
    crop_box: List[int],
    outline_px: int,
    gap_px: int,
) -> Tuple[int, int]:
    x1, y1, x2, y2 = crop_box
    subj_crop = subj_mask[y1:y2, x1:x2].astype(bool)
    obj_crop = obj_mask[y1:y2, x1:x2].astype(bool)

    subj_edge = make_outer_outline(subj_crop, outline_px=outline_px, gap_px=gap_px)
    obj_edge = make_outer_outline(obj_crop, outline_px=outline_px, gap_px=gap_px)

    return int(subj_edge.sum()), int(obj_edge.sum())


def union_crop_box(
    mask_a: np.ndarray,
    mask_b: np.ndarray,
    w: int,
    h: int,
    pad_frac: float = 0.22,
    min_pad_px: int = 12,
) -> List[int]:
    bb_a = mask_bbox(mask_a)
    bb_b = mask_bbox(mask_b)

    boxes = [b for b in [bb_a, bb_b] if b is not None]
    if not boxes:
        return [0, 0, w, h]

    x1 = min(b[0] for b in boxes)
    y1 = min(b[1] for b in boxes)
    x2 = max(b[2] for b in boxes)
    y2 = max(b[3] for b in boxes)

    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    pad = max(min_pad_px, int(round(max(bw, bh) * pad_frac)))

    return [
        max(0, x1 - pad),
        max(0, y1 - pad),
        min(w, x2 + pad),
        min(h, y2 + pad),
    ]


def convert_oneformer_format_to_sam(oneformer_res: Any) -> List[Dict[str, Any]]:
    total_mask, segments_info = oneformer_res

    if hasattr(total_mask, "cpu"):
        total_mask = total_mask.cpu().numpy()
    else:
        total_mask = np.asarray(total_mask)

    out = []
    for one in segments_info:
        mask_id = one["id"]
        m = total_mask == mask_id
        area = int(m.sum())
        if area <= 0:
            continue

        cid = int(one.get("category_id", -1))
        cat = STUFF_CLASSES[cid] if 0 <= cid < len(STUFF_CLASSES) else str(cid)

        out.append({
            "segmentation": m.astype(bool),
            "area": area,
            "bbox": find_bbox_from_mask(m),
            "category": cat,
            "source": "oneformer",
            "glip_grounded_bboxes": [],
        })

    return out


def clean_sam_masks(sam_masks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for m in sam_masks:
        mm = dict(m)
        seg = np.asarray(mm["segmentation"]).astype(bool)
        mm["segmentation"] = seg
        mm["area"] = int(mm.get("area", seg.sum()))
        mm["bbox"] = mm.get("bbox", find_bbox_from_mask(seg))
        mm["source"] = mm.get("source", "sam")
        mm["glip_grounded_bboxes"] = []
        out.append(mm)
    return out


def merge_sam_and_oneformer(
    sam_masks: List[Dict[str, Any]],
    oneformer_masks: List[Dict[str, Any]],
    same_threshold: float = 0.85,
) -> List[Dict[str, Any]]:
    sam_clean = clean_sam_masks(sam_masks)

    found_oneformer = set()
    for i, om in enumerate(oneformer_masks):
        for j, sm in enumerate(sam_clean):
            if iou(om["segmentation"], sm["segmentation"]) >= same_threshold:
                sam_clean[j] = om
                found_oneformer.add(i)
                break

    return sam_clean + [m for i, m in enumerate(oneformer_masks) if i not in found_oneformer]


def best_hpg_mask_for(mask: np.ndarray, all_masks: List[Dict[str, Any]]) -> Tuple[Optional[np.ndarray], int, float]:
    best_i = -1
    best_score = -1.0
    for i, m in enumerate(all_masks):
        sc = iou(mask, m["segmentation"])
        if sc > best_score:
            best_score = sc
            best_i = i

    if best_i < 0:
        return None, -1, 0.0

    return all_masks[best_i]["segmentation"].astype(bool), best_i, float(best_score)


def find_existing_file(candidates: List[Path]) -> Path:
    for p in candidates:
        if p.exists() or p.is_symlink():
            return p
    raise FileNotFoundError("None of these files exist:\n" + "\n".join(str(p) for p in candidates))


def load_sam_masks(sam_dir: Path, image_name: str, stem: str) -> List[Dict[str, Any]]:
    p = find_existing_file([
        sam_dir / f"{image_name}_sam_result.npy",
        sam_dir / f"{image_name}_sam.npy",
        sam_dir / f"{stem}_sam_result.npy",
        sam_dir / f"{stem}_sam.npy",
        sam_dir / f"{stem}.npy",
    ])
    obj = np.load(p, allow_pickle=True).item()

    if image_name in obj:
        return obj[image_name]
    if stem in obj:
        return obj[stem]
    return next(iter(obj.values()))


def load_oneformer_masks(oneformer_dir: Path, stem: str) -> List[Dict[str, Any]]:
    p = find_existing_file([
        oneformer_dir / f"{stem}.npy",
        oneformer_dir / f"{stem}_oneformer.npy",
    ])
    obj = np.load(p, allow_pickle=True).item()

    if stem in obj:
        res = obj[stem]
    else:
        res = next(iter(obj.values()))

    return convert_oneformer_format_to_sam(res)


def load_glip_with_sam(glip_dir: Path, stem: str) -> Dict[str, Any]:
    p = find_existing_file([
        glip_dir / f"{stem}.npy",
        glip_dir / f"{stem}_glip_with_sam.npy",
    ])
    return np.load(p, allow_pickle=True).item()


def find_candidate_result(glip_with_sam: Dict[str, Any], caption: str) -> Optional[Dict[str, Any]]:
    if caption in glip_with_sam:
        return glip_with_sam[caption]

    cap_norm = norm_text(caption)
    for k, v in glip_with_sam.items():
        if norm_text(k) == cap_norm:
            return v

    return None


def mask_from_entity_masks(ms: Any, scores: Any = None) -> Optional[np.ndarray]:
    arr = np.asarray(ms)
    if arr.size == 0:
        return None

    if arr.ndim == 4:
        arr = arr[:, 0, :, :]
    elif arr.ndim == 3:
        pass
    elif arr.ndim == 2:
        arr = arr[None, :, :]
    else:
        return None

    if len(arr) == 0:
        return None

    chosen = 0
    if isinstance(scores, (list, tuple)) and len(scores) == len(arr):
        try:
            chosen = int(np.argmax(scores))
        except Exception:
            chosen = 0

    return arr[chosen].astype(bool)


def select_mask_candidates(cand_res: Dict[str, Any], query: str) -> List[Tuple[float, np.ndarray, Dict[str, Any]]]:
    phrases = cand_res.get("grounded_phrases", [])
    entities_all = cand_res.get("grounded_phrase_entities", [])
    masks_all = cand_res.get("grounded_phrase_masks", [])
    scores_all = cand_res.get("grounded_scores", [])

    candidates = []

    for pi, phrase in enumerate(phrases):
        phrase_score = token_score(query, phrase)

        entities = entities_all[pi] if pi < len(entities_all) else []
        phrase_masks = masks_all[pi] if pi < len(masks_all) else []
        phrase_scores = scores_all[pi] if pi < len(scores_all) else []

        for ei, ent in enumerate(entities):
            ent_score = token_score(query, ent)
            score = max(ent_score, 0.65 * phrase_score)

            if score <= 0:
                continue
            if ei >= len(phrase_masks):
                continue

            scores = phrase_scores[ei] if ei < len(phrase_scores) else None
            m = mask_from_entity_masks(phrase_masks[ei], scores=scores)
            if m is None:
                continue

            candidates.append((
                float(score),
                m,
                {
                    "phrase_position": pi,
                    "entity_position": ei,
                    "entity_text": ent,
                    "phrase_text": phrase,
                    "entity_score": ent_score,
                    "phrase_score": phrase_score,
                    "selection_score": float(score),
                    "source": "glip_with_sam_entity",
                }
            ))

    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates


def split_composite_entity(query: str) -> List[str]:
    q = norm_text(query)
    parts = re.split(r"\band\b|,", q)
    parts = [" ".join(p.split()) for p in parts if " ".join(p.split())]
    if len(parts) >= 2:
        return parts
    return []


def select_entity_mask(cand_res: Dict[str, Any], query: str, min_entity_score: float) -> Tuple[Optional[np.ndarray], Optional[Dict[str, Any]]]:
    # First try direct candidate.
    candidates = select_mask_candidates(cand_res, query)
    if candidates and candidates[0][0] >= min_entity_score:
        sc, m, meta = candidates[0]
        return m, meta

    # Then try composite union, e.g. "man and woman".
    parts = split_composite_entity(query)
    if parts:
        masks = []
        metas = []
        for part in parts:
            cand = select_mask_candidates(cand_res, part)
            if cand and cand[0][0] >= min_entity_score:
                masks.append(cand[0][1])
                metas.append(cand[0][2])

        if masks:
            union = np.logical_or.reduce([m.astype(bool) for m in masks])
            return union.astype(bool), {
                "source": "glip_with_sam_composite_union",
                "parts": parts,
                "parts_selected": metas,
                "selection_score": min([m.get("selection_score", 0.0) for m in metas]) if metas else 0.0,
            }

    return None, None


def make_clean_nobg_crop(
    img: Image.Image,
    subj_mask: np.ndarray,
    obj_mask: np.ndarray,
    crop_box: List[int],
    context_px: int = 12,
    transparent: bool = False,
) -> Image.Image:
    x1, y1, x2, y2 = crop_box
    crop = img.crop(tuple(crop_box)).convert("RGB")
    arr = np.array(crop)

    subj_crop = subj_mask[y1:y2, x1:x2].astype(bool)
    obj_crop = obj_mask[y1:y2, x1:x2].astype(bool)

    keep = np.logical_or(subj_crop, obj_crop)
    keep = max_filter_bool(keep, context_px)

    if transparent:
        rgba = np.zeros((arr.shape[0], arr.shape[1], 4), dtype=np.uint8)
        rgba[keep, :3] = arr[keep, :3]
        rgba[keep, 3] = 255
        return Image.fromarray(rgba, mode="RGBA")

    out = np.ones_like(arr, dtype=np.uint8) * 255
    out[keep] = arr[keep]
    return Image.fromarray(out, mode="RGB")


def make_boxes_only_crop(
    img: Image.Image,
    subj_mask: np.ndarray,
    obj_mask: np.ndarray,
    crop_box: List[int],
    context_px: int = 12,
) -> Image.Image:
    out = make_clean_nobg_crop(img, subj_mask, obj_mask, crop_box, context_px=context_px)
    draw = ImageDraw.Draw(out)
    x1, y1, _, _ = crop_box

    def shifted_box(mask: np.ndarray) -> Optional[List[int]]:
        bb = mask_bbox(mask)
        if bb is None:
            return None
        return [bb[0] - x1, bb[1] - y1, bb[2] - x1, bb[3] - y1]

    sb = shifted_box(subj_mask)
    ob = shifted_box(obj_mask)

    if sb:
        draw.rectangle(sb, outline=(255, 0, 0), width=3)
        draw.text((max(0, sb[0]), max(0, sb[1] - 18)), "SUBJECT", fill=(255, 0, 0))
    if ob:
        draw.rectangle(ob, outline=(0, 80, 255), width=3)
        draw.text((max(0, ob[0]), max(0, ob[1] - 18)), "OBJECT", fill=(0, 80, 255))

    return out


def make_nobg_outline_crop(
    img: Image.Image,
    subj_mask: np.ndarray,
    obj_mask: np.ndarray,
    crop_box: List[int],
    context_px: int = 12,
    outline_px: int = 3,
    outline_gap_px: int = 2,
    outline_alpha: float = 0.85,
) -> Image.Image:
    x1, y1, x2, y2 = crop_box
    crop = img.crop(tuple(crop_box)).convert("RGB")
    arr = np.array(crop).astype(np.float32)

    subj_crop = subj_mask[y1:y2, x1:x2].astype(bool)
    obj_crop = obj_mask[y1:y2, x1:x2].astype(bool)

    keep = np.logical_or(subj_crop, obj_crop)
    keep = max_filter_bool(keep, context_px)

    out = np.ones_like(arr, dtype=np.float32) * 255.0
    out[keep] = arr[keep]

    # Outside-only outlines:
    # red ring around subject, blue ring around object, with a small gap.
    subj_edge = make_outer_outline(
        subj_crop,
        outline_px=outline_px,
        gap_px=outline_gap_px,
    )
    obj_edge = make_outer_outline(
        obj_crop,
        outline_px=outline_px,
        gap_px=outline_gap_px,
    )

    red = np.array([255.0, 0.0, 0.0], dtype=np.float32)
    blue = np.array([0.0, 80.0, 255.0], dtype=np.float32)

    out[subj_edge] = (1.0 - outline_alpha) * out[subj_edge] + outline_alpha * red
    out[obj_edge] = (1.0 - outline_alpha) * out[obj_edge] + outline_alpha * blue

    out = np.clip(out, 0, 255).astype(np.uint8)
    return Image.fromarray(out, mode="RGB")


def get_image_path(r: Dict[str, Any]) -> Path:
    for key in ["image_path", "image_path_abs", "image_path_rel", "img_path"]:
        if r.get(key):
            p = Path(str(r[key]))
            if p.exists() or p.is_symlink():
                return p
    raise FileNotFoundError(f"Cannot find image path in row {r.get('relation_id')}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_jsonl", required=True)
    ap.add_argument("--output_jsonl", required=True)
    ap.add_argument("--crop_root", required=True)

    ap.add_argument("--sam_dir", required=True)
    ap.add_argument("--oneformer_dir", required=True)
    ap.add_argument("--glip_with_sam_dir", required=True)

    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--min_entity_score", type=float, default=1.0)
    ap.add_argument("--min_hpg_iou", type=float, default=0.10)
    ap.add_argument("--pad_frac", type=float, default=0.22)
    ap.add_argument("--context_px", type=int, default=12)
    ap.add_argument("--outline_px", type=int, default=3)
    ap.add_argument("--outline_gap_px", type=int, default=2)
    ap.add_argument("--min_pad_px", type=int, default=12)
    ap.add_argument("--outline_alpha", type=float, default=0.85)
    ap.add_argument("--reject_same_mask_iou", type=float, default=0.95)
    ap.add_argument("--min_outline_pixels", type=int, default=20)

    args = ap.parse_args()

    input_path = Path(args.input_jsonl)
    output_path = Path(args.output_jsonl)
    crop_root = Path(args.crop_root)

    sam_dir = Path(args.sam_dir)
    oneformer_dir = Path(args.oneformer_dir)
    glip_dir = Path(args.glip_with_sam_dir)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    crop_root.mkdir(parents=True, exist_ok=True)

    rows = read_jsonl(input_path)
    if args.limit and args.limit > 0:
        rows = rows[:args.limit]

    tag = f"outline_pad{int(args.pad_frac * 100):03d}_ctx{args.context_px:03d}_edge{args.outline_px:02d}"

    out_rows = []
    stats = Counter()
    cache = {}

    for i, r in enumerate(rows, start=1):
        stats["total"] += 1

        rr = dict(r)
        rid = str(r["relation_id"])
        d = crop_root / rid
        d.mkdir(parents=True, exist_ok=True)

        rr["crop_generation_method"] = "standard_bench_GLIP_WITH_SAM_snapped_to_SAM_OneFormer_HPG_masks_outline"
        rr["score_reliable"] = True
        rr["low_confidence_grounding"] = False
        rr["grounding_warnings"] = []

        try:
            img_path = get_image_path(r)
            img = Image.open(img_path).convert("RGB")
            w, h = img.size
            image_name = img_path.name
            stem = img_path.stem

            if stem not in cache:
                sam_masks = load_sam_masks(sam_dir, image_name, stem)
                oneformer_masks = load_oneformer_masks(oneformer_dir, stem)
                all_masks = merge_sam_and_oneformer(sam_masks, oneformer_masks, same_threshold=0.85)
                glip_with_sam = load_glip_with_sam(glip_dir, stem)

                cache[stem] = {
                    "all_masks": all_masks,
                    "glip_with_sam": glip_with_sam,
                }

            all_masks = cache[stem]["all_masks"]
            glip_with_sam = cache[stem]["glip_with_sam"]

            caption = r["caption"]
            cand_res = find_candidate_result(glip_with_sam, caption)
            if cand_res is None:
                stats["caption_not_found_in_glip_with_sam"] += 1
                raise RuntimeError("caption_not_found_in_glip_with_sam")

            subj_glip, subj_meta = select_entity_mask(cand_res, r["subject"], args.min_entity_score)
            obj_glip, obj_meta = select_entity_mask(cand_res, r["object"], args.min_entity_score)

            if subj_glip is None:
                stats["subject_not_found"] += 1
                raise RuntimeError(f"subject_not_found_in_glip_with_sam: {r['subject']}")

            if obj_glip is None:
                stats["object_not_found"] += 1
                raise RuntimeError(f"object_not_found_in_glip_with_sam: {r['object']}")

            subj_hpg, subj_idx, subj_iou = best_hpg_mask_for(subj_glip, all_masks)
            obj_hpg, obj_idx, obj_iou = best_hpg_mask_for(obj_glip, all_masks)

            if subj_hpg is None or obj_hpg is None:
                stats["hpg_mapping_failed"] += 1
                raise RuntimeError("could_not_map_subject_or_object_to_hpg")

            if subj_iou < args.min_hpg_iou:
                rr["grounding_warnings"].append(f"low_subject_hpg_iou={subj_iou:.4f}")
                rr["low_confidence_grounding"] = True
                stats["low_subject_iou"] += 1

            if obj_iou < args.min_hpg_iou:
                rr["grounding_warnings"].append(f"low_object_hpg_iou={obj_iou:.4f}")
                rr["low_confidence_grounding"] = True
                stats["low_object_iou"] += 1

            subj_obj_iou = iou(subj_hpg, obj_hpg)
            rr["subject_object_mask_iou"] = subj_obj_iou

            if subj_obj_iou >= args.reject_same_mask_iou:
                stats["rejected_same_mask"] += 1
                raise RuntimeError(
                    f"subject_object_masks_nearly_identical_iou={subj_obj_iou:.4f}"
                )

            if subj_obj_iou > 0.85:
                rr["grounding_warnings"].append(
                    f"subject_object_masks_high_overlap_iou={subj_obj_iou:.4f}"
                )
                rr["low_confidence_grounding"] = True
                stats["subject_object_masks_high_overlap"] += 1

            crop_box = union_crop_box(
                subj_hpg,
                obj_hpg,
                w,
                h,
                pad_frac=args.pad_frac,
                min_pad_px=args.min_pad_px,
            )

            subj_outline_pixels, obj_outline_pixels = crop_outline_pixel_counts(
                subj_hpg,
                obj_hpg,
                crop_box,
                outline_px=args.outline_px,
                gap_px=args.outline_gap_px,
            )
            rr["subject_outline_pixels"] = subj_outline_pixels
            rr["object_outline_pixels"] = obj_outline_pixels

            if subj_outline_pixels < args.min_outline_pixels:
                stats["rejected_subject_outline_too_small"] += 1
                raise RuntimeError(
                    f"subject_outline_too_small_pixels={subj_outline_pixels}"
                )

            if obj_outline_pixels < args.min_outline_pixels:
                stats["rejected_object_outline_too_small"] += 1
                raise RuntimeError(
                    f"object_outline_too_small_pixels={obj_outline_pixels}"
                )

            clean_jpg = make_clean_nobg_crop(
                img, subj_hpg, obj_hpg, crop_box, context_px=args.context_px, transparent=False
            )
            clean_png = make_clean_nobg_crop(
                img, subj_hpg, obj_hpg, crop_box, context_px=args.context_px, transparent=True
            )
            boxes_only = make_boxes_only_crop(
                img, subj_hpg, obj_hpg, crop_box, context_px=args.context_px
            )
            clean_outline = make_nobg_outline_crop(
                img, subj_hpg, obj_hpg, crop_box,
                context_px=args.context_px,
                outline_px=args.outline_px,
                outline_gap_px=args.outline_gap_px,
                outline_alpha=args.outline_alpha,
            )
            outline = clean_outline

            crop_clean_path = d / "crop_clean_nobg.jpg"
            crop_clean_transparent_path = d / "crop_clean_nobg.png"
            crop_boxes_path = d / "crop_boxes_only.jpg"
            subj_mask_path = d / "subject_mask.npy"
            obj_mask_path = d / "object_mask.npy"

            clean_outline_path = d / f"crop_clean_nobg_{tag}.jpg"
            outline_path = d / f"crop_outline_nobg_{tag}.jpg"
            metadata_path = d / "metadata.json"

            clean_jpg.save(crop_clean_path, quality=95)
            clean_png.save(crop_clean_transparent_path)
            boxes_only.save(crop_boxes_path, quality=95)
            clean_outline.save(clean_outline_path, quality=95)
            outline.save(outline_path, quality=95)
            np.save(subj_mask_path, subj_hpg.astype(bool))
            np.save(obj_mask_path, obj_hpg.astype(bool))

            rr["image_path_resolved"] = str(img_path)
            rr["crop_clean_path"] = str(crop_clean_path)
            rr["crop_clean_transparent_path"] = str(crop_clean_transparent_path)
            rr["crop_boxes_only_path"] = str(crop_boxes_path)
            rr["crop_mask_overlay_path"] = str(crop_boxes_path)
            rr["crop_clean_outline_path"] = str(clean_outline_path)
            rr["crop_path"] = str(outline_path)
            rr["subject_mask_path"] = str(subj_mask_path)
            rr["object_mask_path"] = str(obj_mask_path)
            rr["crop_box_px"] = crop_box
            rr["crop_visualization_style"] = "background_removed_mask_outline_only"
            rr["pad_frac"] = args.pad_frac
            rr["mask_context_px"] = args.context_px
            rr["outline_px"] = args.outline_px
            rr["outline_gap_px"] = args.outline_gap_px
            rr["outline_alpha"] = args.outline_alpha
            rr["verifier_subject_marker"] = "red outline"
            rr["verifier_object_marker"] = "blue outline"

            rr["subject_grounding"] = {
                "hpg_mask_index": subj_idx,
                "hpg_iou": subj_iou,
                "selection": subj_meta,
            }
            rr["object_grounding"] = {
                "hpg_mask_index": obj_idx,
                "hpg_iou": obj_iou,
                "selection": obj_meta,
            }

            rr["metadata_path"] = str(metadata_path)
            metadata_path.write_text(json.dumps(rr, indent=2, ensure_ascii=False), encoding="utf-8")

            if rr["low_confidence_grounding"]:
                stats["created_low_confidence"] += 1
            else:
                stats["created_reliable"] += 1

        except Exception as e:
            stats["failed"] += 1
            rr["score_reliable"] = False
            rr["low_confidence_grounding"] = True
            rr["error"] = str(e)

        out_rows.append(rr)

        if i % 25 == 0 or i == len(rows):
            print(f"processed {i}/{len(rows)}", flush=True)

    # v3 post-filter:
    # Reject cases where the exact same visual subject/object mask pair is reused
    # for different textual entities inside the same image+caption.
    #
    # Example:
    #   diningtable --near--> road
    #   diningtable --near--> first chair
    #   diningtable --near--> second chair
    #
    # If these all point to the same subject HPG index and same object HPG index,
    # the verifier would see duplicated visual evidence for different relations.
    visual_pair_groups = {}
    for idx, rr in enumerate(out_rows):
        if not rr.get("score_reliable"):
            continue
        if not rr.get("crop_path"):
            continue

        sg = rr.get("subject_grounding") or {}
        og = rr.get("object_grounding") or {}
        sidx = sg.get("hpg_mask_index")
        oidx = og.get("hpg_mask_index")

        if sidx is None or oidx is None:
            continue

        image_key = rr.get("image_path_resolved") or rr.get("image_path") or rr.get("image_path_abs") or ""
        caption_key = rr.get("caption_id") or norm_text(rr.get("caption", ""))

        key = (str(image_key), str(caption_key), int(sidx), int(oidx))
        visual_pair_groups.setdefault(key, []).append(idx)

    duplicate_visual_pair_rejects = 0

    for key, idxs in visual_pair_groups.items():
        if len(idxs) <= 1:
            continue

        subj_texts = {norm_text(out_rows[i].get("subject", "")) for i in idxs}
        obj_texts = {norm_text(out_rows[i].get("object", "")) for i in idxs}

        # If the same visual pair is reused for different subject/object text,
        # reject all members of this conflict group.
        # Same subject+same object with different relation words is allowed.
        if len(subj_texts) <= 1 and len(obj_texts) <= 1:
            continue

        for i in idxs:
            rr = out_rows[i]

            if rr.get("score_reliable") and not rr.get("low_confidence_grounding"):
                stats["created_reliable"] -= 1
            elif rr.get("score_reliable") and rr.get("low_confidence_grounding"):
                stats["created_low_confidence"] -= 1

            rr["duplicate_visual_pair_conflict"] = True
            rr["duplicate_visual_pair_conflict_group_size"] = len(idxs)
            rr["duplicate_visual_pair_conflict_subject_texts"] = sorted(subj_texts)
            rr["duplicate_visual_pair_conflict_object_texts"] = sorted(obj_texts)
            rr["debug_crop_path_before_duplicate_rejection"] = rr.get("crop_path")

            rr["score_reliable"] = False
            rr["low_confidence_grounding"] = True
            rr["crop_path"] = None
            rr["error"] = "duplicate_visual_pair_conflict_same_masks_for_different_text_entities"

            warnings = rr.get("grounding_warnings") or []
            warnings.append("duplicate_visual_pair_conflict_same_masks_for_different_text_entities")
            rr["grounding_warnings"] = warnings

            duplicate_visual_pair_rejects += 1

    if duplicate_visual_pair_rejects:
        stats["failed"] += duplicate_visual_pair_rejects
        stats["rejected_duplicate_visual_pair_conflict"] += duplicate_visual_pair_rejects

    with output_path.open("w", encoding="utf-8") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print("=" * 100)
    print("DONE")
    print("input:", input_path)
    print("output:", output_path)
    print("crop_root:", crop_root)
    print("rows:", len(out_rows))
    print("stats:")
    for k, v in stats.most_common():
        print(f"  {k}: {v}")

    reliable_clean = sum(1 for r in out_rows if r.get("score_reliable") and not r.get("low_confidence_grounding"))
    usable = sum(1 for r in out_rows if r.get("score_reliable"))
    print("usable:", usable, "/", len(out_rows))
    print("reliable_clean:", reliable_clean, "/", len(out_rows))


if __name__ == "__main__":
    main()
