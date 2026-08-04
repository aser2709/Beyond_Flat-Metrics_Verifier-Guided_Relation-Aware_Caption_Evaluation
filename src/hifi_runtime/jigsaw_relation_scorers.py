#jigsaw_relations_scorers.py
import numpy as np
from PIL import Image
import os
from bbox import get_union_bbox
from text_hsg import Textual_HSG_new, clothing
import inflect
p = inflect.engine()
import math
from mask_utils import background_classes
import cv2

from jigsaw_role_resolver import (
    resolve_relation_roles,
    reorder_by_roles,
)
from jigsaw_relation_registry import match_relation_family
from jigsaw_relation_policies import GEOM_REL_POLICIES, DEPTH_REL_POLICIES
# -----------------------------
# JIGSAW geometry relation helpers
# strict + reward/penalty fusion version
# -----------------------------
def _clamp01(x):
    return max(0.0, min(1.0, float(x)))

def _smooth_score(x, lo, hi):
    if x <= lo:
        return 0.0
    if x >= hi:
        return 1.0
    return float((x - lo) / (hi - lo))

def _bbox_center(box):
    return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)

def _bbox_area(box):
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])

def _h_overlap_ratio(a, b):
    inter = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    denom = max(1.0, min(a[2] - a[0], b[2] - b[0]))
    return _clamp01(inter / denom)

def _edge_gap(a, b):
    dx = max(0.0, max(a[0] - b[2], b[0] - a[2]))
    dy = max(0.0, max(a[1] - b[3], b[1] - a[3]))
    return float(np.sqrt(dx * dx + dy * dy))

def detect_geom_relation(phrase):
    rel = match_relation_family(phrase, kind="geom")
    if rel is not None:
        return rel

    s = _normalize_vocab_text(phrase)

    # generic surface/support "on" only after all specific families failed
    if " on " in f" {s} ":
        return "on"

    # wearable/accessory "with" is treated as a wearing-style relation;
    # later gating keeps only the clean cases
    if " with " in f" {s} ":
        return "with_wearing"

    return None


def compute_geom_relation_score(rel_type, subj_box, obj_box, img_w, img_h, subj_mask=None, obj_mask=None, subj_name=None, obj_name=None):
    """
    Returns a score in [0, 1].
    Assumes entity order = [subject, object].

    Tuned mask-only Jigsaw scoring:
    - require valid subject/object masks
    - use mask centroid / area / overlap / edge gap only
    - no bbox fallback inside relation scoring

    Note: subj_box / obj_box remain in the signature only to avoid changing the
    surrounding paper-core pipeline. They are not used for the Jigsaw score.
    """
    img_w = max(float(img_w), 1.0)
    img_h = max(float(img_h), 1.0)
    img_diag = max(float(np.sqrt(img_w * img_w + img_h * img_h)), 1.0)

    subj_mask = _ensure_bool_mask(subj_mask, img_h=int(round(img_h)), img_w=int(round(img_w)))
    obj_mask  = _ensure_bool_mask(obj_mask,  img_h=int(round(img_h)), img_w=int(round(img_w)))

    if subj_mask is None or obj_mask is None:
        return None

    cx_s, cy_s = mask_centroid(subj_mask)
    cx_o, cy_o = mask_centroid(obj_mask)
    if cx_s is None or cx_o is None:
        return None

    dx = (cx_o - cx_s) / img_w
    dy = (cy_o - cy_s) / img_h

    subj_area = mask_area(subj_mask)
    obj_area = mask_area(obj_mask)
    if subj_area <= 0.0 or obj_area <= 0.0:
        return None
    area_ratio_obj_to_subj = obj_area / max(subj_area, 1.0)

    h_ov = _mask_h_overlap_ratio(subj_mask, obj_mask)
    gap = _mask_edge_gap(subj_mask, obj_mask)

    x_align = _clamp01(1.0 - abs(cx_s - cx_o) / (0.35 * img_w))
    y_align = _clamp01(1.0 - abs(cy_s - cy_o) / (0.25 * img_h))
    close = _clamp01(
        1.0 - (np.sqrt((cx_s - cx_o) ** 2 + (cy_s - cy_o) ** 2) / img_diag) / 0.35
    )

    if rel_type == 'left_of':
        return _clamp01(0.80 * _smooth_score(dx, 0.00, 0.18) + 0.20 * y_align)

    if rel_type == 'right_of':
        return _clamp01(0.80 * _smooth_score(-dx, 0.00, 0.18) + 0.20 * y_align)

    if rel_type == 'above':
        return _clamp01(0.80 * _smooth_score(dy, 0.00, 0.18) + 0.20 * x_align)

    if rel_type == 'under':
        if h_ov is None:
            return None
        return _clamp01(
            0.60 * _smooth_score(-dy, 0.02, 0.18) +
            0.25 * x_align +
            0.15 * h_ov
        )

    if rel_type == 'across':
        if h_ov is None:
            return None

        # subject should move over / across a path-like object
        gap_ok = 0.0 if gap is None else _clamp01(1.0 - float(gap) / (0.16 * img_diag))
        obj_bigger = _clamp01(area_ratio_obj_to_subj / 3.5)

        return _clamp01(
            0.35 * gap_ok +
            0.30 * h_ov +
            0.20 * y_align +
            0.15 * obj_bigger
        )
    if rel_type == 'next_to':
        side_sep = max(_smooth_score(dx, 0.03, 0.28), _smooth_score(-dx, 0.03, 0.28))
        return _clamp01(0.45 * close + 0.35 * side_sep + 0.20 * y_align)

    if rel_type == 'holding':
        if gap is None:
            return None
        contact_relaxed = _clamp01(1.0 - float(gap) / (0.14 * img_diag))
        obj_smaller = _clamp01((1.5 - area_ratio_obj_to_subj) / 1.5)
        return _clamp01(0.35 * contact_relaxed + 0.40 * close + 0.25 * obj_smaller)

    if rel_type == 'in_mouth':
        inter_ratio = _mask_intersection_ratio(subj_mask, obj_mask)
        if inter_ratio is None:
            inter_ratio = 0.0
        if gap is None:
            return None

        contact_tight = _clamp01(1.0 - float(gap) / (0.08 * img_diag))
        obj_smaller = _clamp01((0.60 - area_ratio_obj_to_subj) / 0.60)

        return _clamp01(
            0.35 * contact_tight +
            0.25 * close +
            0.20 * obj_smaller +
            0.20 * inter_ratio
        )

    if rel_type == 'wearing':
        inter_ratio = _mask_intersection_ratio(subj_mask, obj_mask)
        contain_obj_in_subj = _mask_containment_ratio(obj_mask, subj_mask)

        if inter_ratio is None:
            inter_ratio = 0.0
        if contain_obj_in_subj is None:
            contain_obj_in_subj = 0.0
        if gap is None:
            return None

        contact_relaxed = _clamp01(1.0 - float(gap) / (0.10 * img_diag))

        # For wearing, the wearable is usually smaller than or at most similar to the wearer
        obj_not_too_big = _clamp01((1.10 - area_ratio_obj_to_subj) / 1.10)

        return _clamp01(
            0.35 * contain_obj_in_subj +
            0.25 * inter_ratio +
            0.20 * contact_relaxed +
            0.20 * obj_not_too_big
        )
    if rel_type == 'contains':
        # subject contains object, e.g. flowerpot contains houseplant
        inter_ratio = _mask_intersection_ratio(obj_mask, subj_mask)
        contain_obj_in_subj = _mask_containment_ratio(obj_mask, subj_mask)
        centroid_inside = _centroid_inside_mask_bounds(obj_mask, subj_mask)

        if inter_ratio is None:
            inter_ratio = 0.0
        if contain_obj_in_subj is None:
            contain_obj_in_subj = 0.0
        if centroid_inside is None:
            centroid_inside = 0.0

        contact_relaxed = 0.0 if gap is None else _clamp01(1.0 - float(gap) / (0.12 * img_diag))
        subj_bigger = _clamp01(1.0 / max(area_ratio_obj_to_subj, 1e-6))

        return _clamp01(
            0.35 * contain_obj_in_subj +
            0.25 * centroid_inside +
            0.20 * contact_relaxed +
            0.20 * subj_bigger
        )

    if rel_type == 'inside_of':
        rel_type = 'in'

    if rel_type == 'in':
        inter_ratio = _mask_intersection_ratio(subj_mask, obj_mask)
        contain_subj_in_obj = _mask_containment_ratio(subj_mask, obj_mask)
        centroid_inside = _centroid_inside_mask_bounds(subj_mask, obj_mask)

        if inter_ratio is None:
            inter_ratio = 0.0
        if contain_subj_in_obj is None:
            contain_subj_in_obj = 0.0
        if centroid_inside is None:
            centroid_inside = 0.0

        contact_relaxed = 0.0 if gap is None else _clamp01(1.0 - float(gap) / (0.12 * img_diag))
        obj_bigger = _clamp01(area_ratio_obj_to_subj / 2.5)

        subj_name = _normalize_vocab_text(subj_name or "")
        obj_name = _normalize_vocab_text(obj_name or "")

        # clothing case: "boy in yellow shirt"
        if _contains_vocab_term(obj_name, IN_CLOTHING_TRIGGER_WORDS):
            contain_obj_in_subj = _mask_containment_ratio(obj_mask, subj_mask)
            if contain_obj_in_subj is None:
                contain_obj_in_subj = 0.0

            obj_not_too_big = _clamp01((1.35 - area_ratio_obj_to_subj) / 1.35)

            return _clamp01(
                0.30 * contain_obj_in_subj +
                0.25 * inter_ratio +
                0.25 * contact_relaxed +
                0.20 * obj_not_too_big
            )

        # container case: "child in float"
        if _contains_vocab_term(obj_name, IN_CONTAINER_WORDS):
            return _clamp01(
                0.35 * contain_subj_in_obj +
                0.30 * centroid_inside +
                0.20 * contact_relaxed +
                0.15 * close
            )

        # medium/background case: "dog in grass", "person in snow"
        return _clamp01(
            0.30 * contact_relaxed +
            0.25 * obj_bigger +
            0.25 * centroid_inside +
            0.20 * max(inter_ratio, h_ov if h_ov is not None else 0.0)
        )

    if rel_type == 'riding':
        if h_ov is None or gap is None:
            return None
        contact_relaxed = _clamp01(1.0 - float(gap) / (0.12 * img_diag))
        obj_bigger = _clamp01(area_ratio_obj_to_subj / 1.5)
        return _clamp01(
            0.30 * _smooth_score(dy, 0.00, 0.15) +
            0.25 * h_ov +
            0.30 * contact_relaxed +
            0.15 * obj_bigger
        )

    if rel_type in {'sitting_on', 'standing_on', 'lying_on', 'jumping_on', 'on_top_of'}:
        if h_ov is None or gap is None:
            return None
        contact_support = _clamp01(1.0 - float(gap) / (0.12 * img_diag))
        obj_bigger = _clamp01(area_ratio_obj_to_subj / 1.2)

        if rel_type == 'lying_on':
            return _clamp01(
                0.20 * _smooth_score(dy, 0.00, 0.12) +
                0.30 * h_ov +
                0.30 * contact_support +
                0.20 * obj_bigger
            )

        return _clamp01(
            0.25 * _smooth_score(dy, 0.00, 0.12) +
            0.25 * h_ov +
            0.30 * contact_support +
            0.20 * obj_bigger
        )
    
    if rel_type == 'on':
        if h_ov is None or gap is None:
            return None

        contact_support = _clamp01(1.0 - float(gap) / (0.12 * img_diag))
        obj_bigger = _clamp01(area_ratio_obj_to_subj / 1.4)
        vertical_ok = _smooth_score(dy, -0.02, 0.12)

        return _clamp01(
            0.25 * vertical_ok +
            0.25 * h_ov +
            0.30 * contact_support +
            0.20 * obj_bigger
        )

    if rel_type == 'through':
        if h_ov is None or gap is None:
            return None

        inter_ratio = _mask_intersection_ratio(subj_mask, obj_mask)
        if inter_ratio is None:
            inter_ratio = 0.0

        contact_relaxed = _clamp01(1.0 - float(gap) / (0.10 * img_diag))
        obj_bigger = _clamp01(area_ratio_obj_to_subj / 4.0)

        return _clamp01(
            0.35 * contact_relaxed +
            0.25 * h_ov +
            0.20 * obj_bigger +
            0.20 * inter_ratio
        )

    if rel_type == 'jumping_over':
        if h_ov is None:
            return None

        # object should be below subject and roughly aligned horizontally
        vertical_clearance = _smooth_score(dy, 0.02, 0.18)
        gap_ok = 0.0 if gap is None else _clamp01(1.0 - float(gap) / (0.20 * img_diag))

        return _clamp01(
            0.50 * vertical_clearance +
            0.30 * x_align +
            0.20 * gap_ok
        )
    
    if rel_type == 'along':
        if h_ov is None:
            return None

        # subject should stay close to and aligned with the object/path
        gap_ok = 0.0 if gap is None else _clamp01(1.0 - float(gap) / (0.14 * img_diag))
        obj_bigger = _clamp01(area_ratio_obj_to_subj / 3.0)

        return _clamp01(
            0.40 * gap_ok +
            0.30 * h_ov +
            0.20 * y_align +
            0.10 * obj_bigger
        )
    

    return None

def _safe_sigmoid(x):
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)

def _safe_logit(p, eps=1e-6):
    p = min(max(float(p), eps), 1.0 - eps)
    return math.log(p / (1.0 - p))


def get_relation_fusion_params(
    kind,
    rel_type,
    low_thr,
    high_thr,
    penalty_lambda,
    reward_lambda,
):
    out = {
        "enabled": True,
        "low_thr": float(low_thr),
        "high_thr": float(high_thr),
        "penalty_lambda": float(penalty_lambda),
        "reward_lambda": float(reward_lambda),
    }

    if rel_type is None:
        return out

    if kind == "geom":
        spec = GEOM_REL_POLICIES.get(rel_type, {})
    elif kind == "depth":
        spec = DEPTH_REL_POLICIES.get(rel_type, {})
    else:
        spec = {}

    out.update(spec)
    return out

# -----------------------------
# JIGSAW depth relation helpers
# reward/penalty fusion, fidelity-only
# -----------------------------
DEPTH_MAP_DIR = os.environ.get(
    "DEPTH_MAP_DIR",
    os.path.join(os.environ.get("HIFI_OUTPUT_ROOT", "outputs"), "flickr8k_exp", "depth_maps"),
)
os.makedirs(DEPTH_MAP_DIR, exist_ok=True)

# If your depth maps use the opposite convention, set:
# export DEPTH_NEARER_HAS_LARGER_VALUE=0
DEPTH_NEARER_HAS_LARGER_VALUE = os.environ.get("DEPTH_NEARER_HAS_LARGER_VALUE", "1") == "1"
depth_map_cache = {}

def load_depth_map_for_image(image_prefix, width, height):
    if image_prefix in depth_map_cache:
        return depth_map_cache[image_prefix]

    path_npy = os.path.join(DEPTH_MAP_DIR, f"{image_prefix}.npy")
    if not os.path.exists(path_npy):
        depth_map_cache[image_prefix] = None
        return None

    depth = np.load(path_npy, allow_pickle=True)

    if isinstance(depth, np.ndarray) and depth.dtype == object and depth.shape == ():
        depth = depth.item()

    if isinstance(depth, dict):
        candidates = [image_prefix, f"{image_prefix}.jpg", f"{image_prefix}.png"]
        found = None
        for k in candidates:
            if k in depth:
                found = depth[k]
                break
        if found is None:
            try:
                found = next(iter(depth.values()))
            except Exception:
                found = None
        depth = found

    if depth is None:
        depth_map_cache[image_prefix] = None
        return None

    depth = np.array(depth).astype(np.float32)

    if depth.ndim == 3:
        if depth.shape[0] == 1:
            depth = depth[0]
        elif depth.shape[-1] == 1:
            depth = depth[..., 0]
        else:
            depth = depth.mean(axis=-1)

    if depth.shape[0] != height or depth.shape[1] != width:
        depth = cv2.resize(depth, (width, height), interpolation=cv2.INTER_LINEAR)

    depth_map_cache[image_prefix] = depth
    return depth

def detect_depth_relation(phrase):
    return match_relation_family(phrase, kind="depth")

def compute_depth_relation_score(rel_type, subj_mask, obj_mask, depth_map):
    subj_near, subj_far = _depth_near_far_percentiles(depth_map, subj_mask)
    obj_near, obj_far = _depth_near_far_percentiles(depth_map, obj_mask)

    if any(v is None for v in (subj_near, subj_far, obj_near, obj_far)):
        return None, subj_near, subj_far, obj_near, obj_far

    if rel_type == 'front_of':
        margin = _depth_order_margin(subj_near, obj_far)
    elif rel_type == 'behind':
        margin = _depth_order_margin(obj_near, subj_far)
    else:
        margin = None

    if margin is None:
        return None, subj_near, subj_far, obj_near, obj_far

    score = _clamp01(_smooth_score(margin, 0.02, 0.12))
    return score, subj_near, subj_far, obj_near, obj_far

# -----------------------------
# mask-based JIGSAW primitives
# -----------------------------
def _ensure_bool_mask(mask, img_h=None, img_w=None):
    if mask is None:
        return None

    mask = np.asarray(mask)
    if mask.ndim == 3:
        if mask.shape[0] == 1:
            mask = mask[0]
        elif mask.shape[-1] == 1:
            mask = mask[..., 0]
        else:
            mask = np.squeeze(mask)

    mask = mask.astype(bool)

    if img_h is not None and img_w is not None and mask.shape != (img_h, img_w):
        mask = cv2.resize(mask.astype(np.uint8), (img_w, img_h), interpolation=cv2.INTER_NEAREST).astype(bool)

    if not np.any(mask):
        return None
    return mask


def _union_masks(masks, img_h=None, img_w=None):
    valid_masks = []
    for mask in masks:
        one = _ensure_bool_mask(mask, img_h=img_h, img_w=img_w)
        if one is not None:
            valid_masks.append(one)

    if len(valid_masks) == 0:
        return None

    out = np.zeros_like(valid_masks[0], dtype=bool)
    for mask in valid_masks:
        out |= mask
    return out


def _boxes_close(box_a, box_b, tol=1.0):
    if box_a is None or box_b is None or len(box_a) != 4 or len(box_b) != 4:
        return False
    return all(abs(float(a) - float(b)) <= tol for a, b in zip(box_a, box_b))


def _find_filtered_mask_for_bbox(filtered_masks_with_glip, target_bbox, img_h=None, img_w=None, tol=1.0):
    if filtered_masks_with_glip is None:
        return None

    matched_masks = []
    for seg in filtered_masks_with_glip:
        for one_bbox in seg.get('glip_grounded_bboxes', []):
            if _boxes_close(one_bbox, target_bbox, tol=tol):
                one_mask = _ensure_bool_mask(seg.get('segmentation'), img_h=img_h, img_w=img_w)
                if one_mask is not None:
                    matched_masks.append(one_mask)
                break

    if len(matched_masks) == 0:
        return None
    return _union_masks(matched_masks, img_h=img_h, img_w=img_w)


def mask_centroid(mask):
    mask = _ensure_bool_mask(mask)
    if mask is None:
        return None, None

    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None, None
    return float(xs.mean()), float(ys.mean())


def mask_area(mask):
    mask = _ensure_bool_mask(mask)
    if mask is None:
        return 0.0
    return float(mask.sum())


def _mask_bounds(mask):
    mask = _ensure_bool_mask(mask)
    if mask is None:
        return None

    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None

    return [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]


def _centroid_inside_mask_bounds(inner_mask, outer_mask):
    bounds = _mask_bounds(outer_mask)
    cx, cy = mask_centroid(inner_mask)

    if bounds is None or cx is None or cy is None:
        return None

    return 1.0 if (bounds[0] <= cx <= bounds[2] and bounds[1] <= cy <= bounds[3]) else 0.0


def _mask_h_overlap_ratio(mask_a, mask_b):
    bounds_a = _mask_bounds(mask_a)
    bounds_b = _mask_bounds(mask_b)
    if bounds_a is None or bounds_b is None:
        return None

    inter = max(0.0, min(bounds_a[2], bounds_b[2]) - max(bounds_a[0], bounds_b[0]))
    denom = max(1.0, min(bounds_a[2] - bounds_a[0], bounds_b[2] - bounds_b[0]))
    return _clamp01(inter / denom)


def _mask_edge_gap(mask_a, mask_b):
    mask_a = _ensure_bool_mask(mask_a)
    mask_b = _ensure_bool_mask(mask_b)

    if mask_a is None or mask_b is None:
        return None
    if mask_a.shape != mask_b.shape:
        return None

    if np.any(mask_a & mask_b):
        return 0.0

    inv_a = (~mask_a).astype(np.uint8)
    dist_to_a = cv2.distanceTransform(inv_a, cv2.DIST_L2, 5)
    vals = dist_to_a[mask_b]

    if vals.size == 0:
        return None
    return float(vals.min())

def compute_mask_depth_values(depth_map, mask):
    if depth_map is None:
        return None

    mask = _ensure_bool_mask(mask, img_h=depth_map.shape[0], img_w=depth_map.shape[1])
    if mask is None:
        return None

    vals = depth_map[mask]
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return None
    return vals.astype(np.float32)


def compute_mask_depth_percentile(depth_map, mask, q):
    vals = compute_mask_depth_values(depth_map, mask)
    if vals is None or vals.size == 0:
        return None
    return float(np.percentile(vals, q))


def _depth_near_far_percentiles(depth_map, mask):
    if DEPTH_NEARER_HAS_LARGER_VALUE:
        near_q, far_q = 90, 10
    else:
        near_q, far_q = 10, 90

    near_val = compute_mask_depth_percentile(depth_map, mask, near_q)
    far_val = compute_mask_depth_percentile(depth_map, mask, far_q)
    return near_val, far_val


def _depth_order_margin(near_val, far_val):
    if near_val is None or far_val is None:
        return None
    if DEPTH_NEARER_HAS_LARGER_VALUE:
        return float(near_val - far_val)
    return float(far_val - near_val)



def _mask_intersection_ratio(mask_a, mask_b):
    mask_a = _ensure_bool_mask(mask_a)
    mask_b = _ensure_bool_mask(mask_b)

    if mask_a is None or mask_b is None:
        return None
    if mask_a.shape != mask_b.shape:
        return None

    inter = float((mask_a & mask_b).sum())
    denom = max(1.0, min(mask_a.sum(), mask_b.sum()))
    return _clamp01(inter / denom)

def _mask_containment_ratio(inner_mask, outer_mask):
    inner_mask = _ensure_bool_mask(inner_mask)
    outer_mask = _ensure_bool_mask(outer_mask)

    if inner_mask is None or outer_mask is None:
        return None
    if inner_mask.shape != outer_mask.shape:
        return None

    inner_area = float(inner_mask.sum())
    if inner_area <= 0.0:
        return None

    inter = float((inner_mask & outer_mask).sum())
    return _clamp01(inter / inner_area)

def get_selected_entity_masks(glip_masks, phrase_i, filtered_masks_with_glip=None, img_h=None, img_w=None):
    """
    Reconstruct one selected mask per grounded entity, using the same singular/plural rule
    as load_glip_with_sam():
      - plural entity -> union of masks
      - singular entity -> highest-score mask

    Priority:
      1) mask from filtered_masks_with_glip matched via grounded bbox
      2) original GLIP->SAM mask fallback
    """
    entity_names = glip_masks['grounded_phrase_entities'][phrase_i]
    entity_bboxes = glip_masks['grounded_bboxes'][phrase_i]
    entity_scores = glip_masks['grounded_scores'][phrase_i]
    entity_masks = glip_masks['grounded_phrase_masks'][phrase_i]

    picked_names = []
    picked_boxes = []
    picked_masks = []

    for name, boxes, scores, masks in zip(entity_names, entity_bboxes, entity_scores, entity_masks):
        if len(boxes) == 0:
            continue

        if p.singular_noun(name):   # plural -> union
            picked_box = get_union_bbox(boxes)

            selected_masks = []
            if filtered_masks_with_glip is not None:
                for one_bbox in boxes:
                    one_mask = _find_filtered_mask_for_bbox(
                        filtered_masks_with_glip,
                        one_bbox,
                        img_h=img_h,
                        img_w=img_w,
                    )
                    if one_mask is not None:
                        selected_masks.append(one_mask)

            if len(selected_masks) == 0:
                selected_masks = list(masks)

            picked_mask = _union_masks(selected_masks, img_h=img_h, img_w=img_w)
        else:
            best_idx = int(np.argmax(scores))
            picked_box = [float(x) for x in boxes[best_idx]]

            picked_mask = None
            if filtered_masks_with_glip is not None:
                picked_mask = _find_filtered_mask_for_bbox(
                    filtered_masks_with_glip,
                    picked_box,
                    img_h=img_h,
                    img_w=img_w,
                )

            if picked_mask is None and best_idx < len(masks):
                picked_mask = _ensure_bool_mask(masks[best_idx], img_h=img_h, img_w=img_w)

        picked_names.append(name)
        picked_boxes.append([float(x) for x in picked_box])
        picked_masks.append(picked_mask)

    return picked_names, picked_boxes, picked_masks

def compute_jigsaw_geom_for_phrase(
    glip_masks,
    phrase_i,
    phrase_text,
    img_w,
    img_h,
    filtered_masks_with_glip=None,
    gpt_result=None,
):
    entity_names, entity_boxes, entity_masks = get_selected_entity_masks(
        glip_masks,
        phrase_i,
        filtered_masks_with_glip=filtered_masks_with_glip,
        img_h=img_h,
        img_w=img_w,
    )

    if len(entity_masks) < 2:
        return None, None, entity_names, None

    rel_type = detect_geom_relation(phrase_text)
    if rel_type is None:
        return None, None, entity_names, None

    if rel_type == 'in_mouth':
        pair = _select_in_mouth_pair(entity_names, entity_boxes, entity_masks)
        if pair is None:
            return None, None, entity_names, None

        subj_idx, obj_idx = pair
        entity_names = [entity_names[subj_idx], entity_names[obj_idx]]
        entity_boxes = [entity_boxes[subj_idx], entity_boxes[obj_idx]]
        entity_masks = [entity_masks[subj_idx], entity_masks[obj_idx]]
        role_info = {
            "subj_idx": int(subj_idx),
            "obj_idx": int(obj_idx),
            "swapped": False,
            "role_source": "in_mouth_selector",
        }
    else:
        if len(entity_masks) != 2:
            return None, None, entity_names, None

        role_info = resolve_relation_roles(
            phrase_text=phrase_text,
            entity_names=entity_names,
            rel_type=rel_type,
            gpt_result=gpt_result,
            phrase_i=phrase_i,
        )

        entity_names, entity_boxes, entity_masks = reorder_by_roles(
            entity_names, entity_boxes, entity_masks, role_info
        )

    subj_mask = _ensure_bool_mask(entity_masks[0], img_h=img_h, img_w=img_w)
    obj_mask = _ensure_bool_mask(entity_masks[1], img_h=img_h, img_w=img_w)

    if subj_mask is None or obj_mask is None:
        return None, None, entity_names, role_info

    phrase_text_l = phrase_text.lower()
    subj_name = entity_names[0].lower() if len(entity_names) > 0 and entity_names[0] else ""
    obj_name = entity_names[1].lower() if len(entity_names) > 1 and entity_names[1] else ""

    if rel_type == 'in_mouth':
        if not _contains_vocab_term(subj_name, IN_MOUTH_SUBJECT_WORDS):
            return None, None, entity_names, role_info
        if _is_in_mouth_skip_entity(obj_name):
            return None, None, entity_names, role_info
        if _contains_vocab_term(obj_name, IN_MOUTH_SUBJECT_WORDS):
            return None, None, entity_names, role_info

    if rel_type == 'in':
        in_skip_phrases = [
            # view / scene-level phrases, not real object-in-container relations
            " in profile",
            " in the picture",
            " in picture",
            " in frame",
            " in the image",
            " in image",
            " in the scene",
            " in scene",

            # should not be handled by generic geom:in
            # front_of is handled separately by the depth relation scorer
            " in front of",
            " in the front of",

            # background / foreground scene descriptions
            " in the background",
            " in background",
            " visible in background",
            " visible in the background",
            " in the far background",
            " in far background",
            " in the foreground",
            " in foreground",
        ]
        if any(x in phrase_text_l for x in in_skip_phrases):
            return None, None, entity_names, role_info

        if _contains_vocab_term(obj_name, IN_CLOTHING_TRIGGER_WORDS):
            if not _contains_vocab_term(subj_name, WEARER_WORDS):
                return None, None, entity_names, role_info

        elif _contains_vocab_term(obj_name, IN_MEDIUM_WORDS):
            pass
        elif _contains_vocab_term(obj_name, IN_CONTAINER_WORDS):
            pass
        else:
            return None, None, entity_names, role_info

    if rel_type == 'riding':
        ride_keywords = [
            "bike", "bicycle", "motorcycle", "motorbike", "dirt bike",
            "horse", "snowboard", "board", "wave", "canoe", "scooter"
        ]
        ride_text = f"{phrase_text} {obj_name}".lower()
        if not any(k in ride_text for k in ride_keywords):
            return None, None, entity_names, role_info

    if rel_type == 'holding':
        if any(x in phrase_text_l for x in ["holding onto", "holding up"]):
            return None, None, entity_names, role_info

        person_words = ["child", "boy", "girl", "baby", "person", "man", "woman", "people", "kid"]
        if any(w in obj_name for w in person_words):
            return None, None, entity_names, role_info
    
    if rel_type in {'wearing', 'with_wearing'}:
        if not _contains_vocab_term(subj_name, WEARER_WORDS):
            return None, None, entity_names, role_info

        if not _contains_vocab_term(obj_name, WEARABLE_WORDS):
            return None, None, entity_names, role_info

        # normalize alias so counts stay under the same family name
        rel_type = 'wearing'

    if rel_type == 'next_to':
        background_words = [
            "wall", "ocean", "water", "street", "city", "crowd",
            "hill", "rocks", "rock", "wave", "beach", "sky"
        ]
        if any(w in obj_name for w in background_words):
            return None, None, entity_names, role_info

    if rel_type == 'on':
        on_skip_phrases = [
            "put on", "puts on", "putting on",
            "head on", "hand on", "hands on", "mouth on", "face on",
            "on the front of", "on front of",
        ]
        if any(x in phrase_text_l for x in on_skip_phrases):
            return None, None, entity_names, role_info

        body_contact_words = [
            "head", "hand", "hands", "waist", "face", "mouth", "lipstick", "front"
        ]
        if any(w in obj_name for w in body_contact_words):
            return None, None, entity_names, role_info

        on_support_words = [
            "beach", "grass", "field", "sand", "snow", "road", "path", "trail",
            "street", "shore", "ground", "floor", "log", "tree", "rock", "rocks",
            "bay", "mountaintop", "hill", "hillside", "stone", "stones",
            "stump", "sidewalk", "pavement", "chair", "table", "desk", "cutting board", "board", "plate", "motorcycle", "bicycle", "bike"
        ]
        if not any(w in obj_name for w in on_support_words):
            return None, None, entity_names, role_info

    if rel_type == 'through':
        medium_words = [
            "water", "river", "grass", "field", "snow", "sand", "surf", "mud"
        ]
        if not any(w in obj_name for w in medium_words):
            return None, None, entity_names, role_info

    if rel_type == 'jumping_over':
        obstacle_words = [
            "obstacle", "hurdle", "bar", "log", "rock", "bench", "fence"
        ]
        if not any(w in obj_name for w in obstacle_words):
            return None, None, entity_names, role_info
    if rel_type == 'along':
        path_words = [
            "beach", "shore", "road", "path", "trail", "river", "wall", "fence"
        ]
        if not any(w in obj_name for w in path_words):
            return None, None, entity_names, role_info
    if rel_type == 'across':
        path_words = [
            "field", "road", "street", "court", "track", "trail", "path",
            "bridge", "river", "stream", "water", "beach", "shore", "sand",
            "grass", "snow", "floor"
        ]
        if not any(w in obj_name for w in path_words):
            return None, None, entity_names, role_info
    
    geom_score = compute_geom_relation_score(
        rel_type=rel_type,
        subj_box=entity_boxes[0] if len(entity_boxes) > 0 else None,
        obj_box=entity_boxes[1] if len(entity_boxes) > 1 else None,
        img_w=img_w,
        img_h=img_h,
        subj_mask=subj_mask,
        obj_mask=obj_mask,
        subj_name=entity_names[0] if len(entity_names) > 0 else "",
        obj_name=entity_names[1] if len(entity_names) > 1 else "",
    )
    return geom_score, rel_type, entity_names, role_info

def compute_jigsaw_depth_for_phrase(
    glip_masks,
    phrase_i,
    phrase_text,
    depth_map,
    img_w,
    img_h,
    filtered_masks_with_glip=None,
    gpt_result=None,
):
    entity_names, entity_boxes, entity_masks = get_selected_entity_masks(
        glip_masks,
        phrase_i,
        filtered_masks_with_glip=filtered_masks_with_glip,
        img_h=img_h,
        img_w=img_w,
    )

    if len(entity_masks) != 2:
        return None, None, entity_names, None, None, None, None, None

    rel_type = detect_depth_relation(phrase_text)
    if rel_type is None:
        return None, None, entity_names, None, None, None, None, None

    role_info = resolve_relation_roles(
        phrase_text=phrase_text,
        entity_names=entity_names,
        rel_type=rel_type,
        gpt_result=gpt_result,
        phrase_i=phrase_i,
    )

    entity_names, entity_boxes, entity_masks = reorder_by_roles(
        entity_names, entity_boxes, entity_masks, role_info
    )

    subj_mask = _ensure_bool_mask(entity_masks[0], img_h=img_h, img_w=img_w)
    obj_mask  = _ensure_bool_mask(entity_masks[1], img_h=img_h, img_w=img_w)

    if subj_mask is None or obj_mask is None:
        return None, None, entity_names, None, None, None, None, role_info

    subj_area = mask_area(subj_mask)
    obj_area = mask_area(obj_mask)
    if subj_area <= 0.0 or obj_area <= 0.0:
        return None, None, entity_names, None, None, None, None, role_info

    img_area = max(float(img_w * img_h), 1.0)
    area_ratio = max(subj_area, obj_area) / max(1.0, min(subj_area, obj_area))
    subj_img_ratio = subj_area / img_area
    obj_img_ratio = obj_area / img_area

    cx_s, cy_s = mask_centroid(subj_mask)
    cx_o, cy_o = mask_centroid(obj_mask)
    if cx_s is None or cx_o is None:
        return None, None, entity_names, None, None, None, None, role_info

    mask_h_ov = _mask_h_overlap_ratio(subj_mask, obj_mask)
    x_align = _clamp01(1.0 - abs(cx_s - cx_o) / (0.45 * max(float(img_w), 1.0)))

    if area_ratio > 8.0:
        return None, None, entity_names, None, None, None, None, role_info

    if subj_img_ratio > 0.60 or obj_img_ratio > 0.75:
        return None, None, entity_names, None, None, None, None, role_info

    if rel_type in {'front_of', 'behind'}:
        if mask_h_ov is None:
            return None, None, entity_names, None, None, None, None, role_info
        if mask_h_ov < 0.08 and x_align < 0.35:
            return None, None, entity_names, None, None, None, None, role_info

    depth_score, subj_near, subj_far, obj_near, obj_far = compute_depth_relation_score(
        rel_type=rel_type,
        subj_mask=subj_mask,
        obj_mask=obj_mask,
        depth_map=depth_map,
    )

    return depth_score, rel_type, entity_names, subj_near, subj_far, obj_near, obj_far, role_info

def fuse_blip_with_relation(
    blip_score,
    rel_score,
    low_thr=0.20,
    high_thr=0.70,
    penalty_lambda=0.35,
    reward_lambda=0.10,
    score_kind="itc",
):
    """
    Three-zone fusion:
    - rel_score < low_thr            -> apply penalty
    - low_thr <= rel_score < high_thr -> keep unchanged
    - rel_score >= high_thr          -> apply reward

    ITC:
        multiplicative scaling (kept as before)

    ITM:
        probability-safe fusion in logit space, so output always stays in (0, 1)

    Returns:
        new_score, fusion_factor, fusion_mode, changed
    """
    blip_score = float(blip_score)

    if rel_score is None:
        return blip_score, 1.0, "missing", False

    rel_score = float(rel_score)
    score_kind = str(score_kind).lower().strip()

    # penalty zone
    if rel_score < low_thr:
        severity = (low_thr - rel_score) / max(low_thr, 1e-8)   # in [0,1]

        if penalty_lambda <= 0.0:
            return blip_score, 1.0, "neutral_no_penalty", False

        if score_kind == "itm":
            delta = penalty_lambda * severity
            logit = _safe_logit(blip_score)
            new_score = _safe_sigmoid(logit - delta)
            fusion_factor = new_score / max(blip_score, 1e-8)
            return float(new_score), float(fusion_factor), "penalty", True

        fusion_factor = 1.0 - penalty_lambda * severity
        new_score = blip_score * fusion_factor
        return float(new_score), float(fusion_factor), "penalty", True

    # reward zone
    if rel_score >= high_thr:
        strength = (rel_score - high_thr) / max(1.0 - high_thr, 1e-8)   # in [0,1]

        if reward_lambda <= 0.0:
            return blip_score, 1.0, "neutral_no_reward", False

        if score_kind == "itm":
            delta = reward_lambda * strength
            logit = _safe_logit(blip_score)
            new_score = _safe_sigmoid(logit + delta)
            fusion_factor = new_score / max(blip_score, 1e-8)
            return float(new_score), float(fusion_factor), "reward", True

        fusion_factor = 1.0 + reward_lambda * strength
        new_score = blip_score * fusion_factor
        return float(new_score), float(fusion_factor), "reward", True

    # neutral zone
    return blip_score, 1.0, "neutral", False


def _normalize_vocab_text(x):
    return " ".join(str(x).lower().replace("-", " ").replace("_", " ").split())


# Reuse the author-defined clothing vocabulary from text_hsg.py
PROJECT_CLOTHING_WORDS = {_normalize_vocab_text(x) for x in clothing}

# Small supplement for wearable items that are useful in Flickr8k
# but are not fully covered by the author clothing list.
SUPPLEMENTAL_WEARABLE_WORDS = {
    "goggles",
    "gown",
    "gowns",
    "muzzle",
    "pants",
    "trunks",
    "vest",
    "vests",
}

WEARABLE_WORDS = PROJECT_CLOTHING_WORDS | SUPPLEMENTAL_WEARABLE_WORDS

WEARER_WORDS = {
    "adult", "adults",
    "baby", "babies",
    "boy", "boys",
    "child", "children",
    "cyclist", "cyclists",
    "dog", "dogs",
    "girl", "girls",
    "greyhound", "greyhounds",
    "horse", "horses",
    "kid", "kids",
    "man", "men",
    "person", "people",
    "player", "players",
    "puppy", "puppies",
    "retriever", "retrievers",
    "rider", "riders",
    "skateboarder", "skateboarders",
    "skater", "skaters",
    "skier", "skiers",
    "snowboarder", "snowboarders",
    "surfer", "surfers",
    "toddler", "toddlers",
    "woman", "women",
}


def _contains_vocab_term(text, vocab):
    text = _normalize_vocab_text(text)
    return any(term in text for term in vocab)


IN_MOUTH_SUBJECT_WORDS = WEARER_WORDS | {
    "animal", "animals",
    "cat", "cats",
}

IN_MOUTH_SKIP_WORDS = {
    "mouth",
    "his mouth",
    "her mouth",
    "its mouth",
    "their mouth",
    "the mouth",
}

IN_MOUTH_OBJECT_HINTS = {
    "ball", "stick", "toy", "frisbee", "disc", "branch",
    "rope", "bottle", "glove", "dummy",
}

def _is_in_mouth_skip_entity(name):
    return _contains_vocab_term(name, IN_MOUTH_SKIP_WORDS)

def _select_in_mouth_pair(entity_names, entity_boxes, entity_masks):
    norm_names = [_normalize_vocab_text(x) for x in entity_names]

    subj_idx = None
    for i, name in enumerate(norm_names):
        if _is_in_mouth_skip_entity(name):
            continue
        if _contains_vocab_term(name, IN_MOUTH_SUBJECT_WORDS):
            subj_idx = i
            break

    if subj_idx is None:
        return None

    obj_candidates = []
    for i, name in enumerate(norm_names):
        if i == subj_idx:
            continue
        if _is_in_mouth_skip_entity(name):
            continue
        if _contains_vocab_term(name, IN_MOUTH_SUBJECT_WORDS):
            continue
        obj_candidates.append(i)

    if not obj_candidates:
        return None

    hinted = [i for i in obj_candidates if _contains_vocab_term(norm_names[i], IN_MOUTH_OBJECT_HINTS)]
    obj_idx = hinted[0] if hinted else obj_candidates[0]

    return subj_idx, obj_idx


def _normalize_background_label(label):
    label = _normalize_vocab_text(label)
    label = label.replace("-merged", "")
    label = label.replace("-other", "")
    label = label.replace("-stuff", "")
    label = label.replace("-", " ")
    label = " ".join(label.split())
    return label


PROJECT_BACKGROUND_WORDS = {
    _normalize_background_label(x)
    for x in background_classes
    if _normalize_background_label(x)
}

SUPPLEMENTAL_IN_MEDIUM_WORDS = {
    "water", "river", "stream", "lake", "ocean", "sea",
    "pool", "grass", "field", "snow", "sand", "mud",
    "road", "street", "trail", "path", "track", "court",
    "beach", "shore", "forest", "woods", "crowd", "audience",
    "city street", "ground", "floor", "pavement", "dirt",
    "hill", "mountain", "rocks", "rock", "landscape"
}

IN_MEDIUM_WORDS = PROJECT_BACKGROUND_WORDS | SUPPLEMENTAL_IN_MEDIUM_WORDS

IN_CONTAINER_WORDS = {
    "float", "tube", "tub", "pool", "boat", "canoe", "cart",
    "wagon", "wheel", "exercise wheel", "house", "building",
    "room", "doorway", "window", "frame",
    "car", "van", "truck", "vehicle"
}

IN_CLOTHING_TRIGGER_WORDS = WEARABLE_WORDS | {
    "clothing", "clothes", "gear", "garb", "attire"
}