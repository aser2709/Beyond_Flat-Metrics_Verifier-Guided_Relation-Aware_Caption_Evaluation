import os as _r12_os
import sys as _r12_sys
from pathlib import Path as _R12Path

# Preserve the frozen import order while resolving dependencies from this repository.
_R12_REPO_ROOT = _R12Path(__file__).resolve().parents[2]
_R12_RUNTIME_ROOT = _R12Path(
    _r12_os.environ.get("HIFI_RUNTIME_ROOT", str(_R12_REPO_ROOT / "src" / "hifi_runtime"))
).expanduser()
_R12_LAVIS_ROOT = _R12Path(
    _r12_os.environ.get("MODIFIED_LAVIS_ROOT", str(_R12_REPO_ROOT / "third_party" / "lavis_patch"))
).expanduser()
for _r12_p in reversed([str(_R12_RUNTIME_ROOT), str(_R12_LAVIS_ROOT)]):
    if _r12_p not in _r12_sys.path:
        _r12_sys.path.insert(0, _r12_p)
import time
#%%
import numpy as np
from PIL import Image
import os
import json
import pandas as pd
from bbox import get_union_bbox
from text_hsg import Textual_HSG_new, clothing
from tqdm import tqdm
import inflect
p = inflect.engine()

import scipy.stats
import copy
import math
from dataset import dataset_config, annot_loader, gpt_loader
from score import print_score

import torch
from torch.nn import functional as F
from glip_util_for_one_img import load_glip_with_sam
from mask_utils import get_image_parsing_graph, bboxes2masks, convert_oneformer_format_to_sam, merge_sam_and_oneformer, merge_glip_mask_to_img_all_masks, mask_nms, build_tree_with_root_glip,  get_segidx2bbox_from_masks, background_classes
import cv2

from jigsaw_relation_scorers import (compute_jigsaw_geom_for_phrase,
 compute_jigsaw_depth_for_phrase, 
 fuse_blip_with_relation,
 get_relation_fusion_params,
 load_depth_map_for_image,
)


#%%
import argparse
parser = argparse.ArgumentParser(description='parse arguments')

parser.add_argument('--dataset', type=str, default='pascal50s', required=True, 
                    choices=['flickr8k_exp', 'composite', 'pascal50s', 'img_par_neg_obj', 'img_par_neg_rel', 'img_par_neg_attr', 'thumb', 'locnar1025', 'locnar_plausible', 'openimages_relations_450','openimages_relations_399','openimages_vlm_cf_v2_pos216','openimages_vlm_cf_v2_neg216', 'aro_vg_relation_smoke','aro_vg_relation_full'])
parser.add_argument('--glip_thr', type=int, default=0)
parser.add_argument('--embed_size', type=int, default=256, 
                    choices=[256, 768])
parser.add_argument('--model_type', type=str, default='pretrain', 
                    choices=['coco', 'pretrain', 'vg_dense'])
parser.add_argument('--total_parts', type=int, default=1)
parser.add_argument('--cur_part', type=int, default=0,)
parser.add_argument('--glob_img_feat', action='store_true', default=False)
parser.add_argument('--split_cand_par', action='store_true', default=False)
parser.add_argument('--debug_idxs', type=str, default='',
                    help='comma-separated dataset indices to run only for debugging')
parser.add_argument('--geom_low_thr', type=float, default=0.20)
parser.add_argument('--geom_high_thr', type=float, default=0.70)
parser.add_argument('--geom_penalty_lambda', type=float, default=0.35)
parser.add_argument('--geom_reward_lambda', type=float, default=0.10)


parser.add_argument('--depth_low_thr', type=float, default=0.20)
parser.add_argument('--depth_high_thr', type=float, default=0.70)
parser.add_argument('--depth_penalty_lambda', type=float, default=0.35)
parser.add_argument('--depth_reward_lambda', type=float, default=0.10)

parser.add_argument('--output_tag', type=str, default='default')

# Optional sample-level filter:
# keep only the top-k rewarded generic geom:in phrases per sample.
# 0 means disabled.
parser.add_argument('--geom_in_topk_per_sample', type=int, default=0)

# Optional LLM-gated reward suppression.
# Used for A4_llm_safe_conf08_info_low.
parser.add_argument('--llm_suppression_csv', type=str, default='',
                    help='CSV file containing relation instances whose reward should be suppressed')
parser.add_argument('--llm_suppression_policy', type=str, default='',
                    help='Name of the LLM suppression policy used for logging')

args = parser.parse_args()


dataset = args.dataset
glip_thr = args.glip_thr
embed_size = args.embed_size
model_type = args.model_type
total_parts = args.total_parts
cur_part = args.cur_part
glob_img_feat = args.glob_img_feat
split_cand_par = args.split_cand_par
debug_idxs = sorted({int(x.strip()) for x in args.debug_idxs.split(',') if x.strip()}) if args.debug_idxs else []
print(f'Done. dataset={dataset}, glip_thr={glip_thr}, embed_size={embed_size}, model_type={model_type}')
if debug_idxs:
    print(f'Debug idxs: {debug_idxs}')

OUTPUT_BASE_DIR = os.environ.get(
    "HIFI_MATCHING_OUTPUT_BASE",
    os.path.join(os.environ.get("HIFI_OUTPUT_ROOT", "outputs"), "matching_results"),
)

OUTPUT_DIR = os.path.join(
    OUTPUT_BASE_DIR,
    f"jigsaw_ablation_{args.output_tag}"
)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# -------------------------------------------------
# Optional LLM-gated suppression loader
# -------------------------------------------------
def _norm_text(x):
    return " ".join(str(x).strip().split())

def _norm_entities(x):
    return _norm_text(str(x).replace(" | ", "|").replace(" |", "|").replace("| ", "|"))

def make_llm_suppression_key(sample_id, mode, relation_index, phrase, current_relation, entities):
    return (
        str(int(sample_id)),
        _norm_text(mode),
        str(int(relation_index)),
        _norm_text(phrase),
        _norm_text(current_relation),
        _norm_entities(entities),
    )

def load_llm_suppression_table(csv_path):
    if not csv_path:
        return {}, set()

    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"LLM suppression CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)
    required = ["sample_id", "mode", "relation_index", "phrase", "current_relation", "entities"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"LLM suppression CSV missing columns: {missing}")

    table = {}
    keys = set()

    for _, row in df.iterrows():
        key = make_llm_suppression_key(
            row["sample_id"],
            row["mode"],
            row["relation_index"],
            row["phrase"],
            row["current_relation"],
            row["entities"],
        )
        row_d = row.to_dict()
        table[key] = row_d
        keys.add(key)

    return table, keys

LLM_SUPPRESSION_TABLE, LLM_SUPPRESSION_KEYS = load_llm_suppression_table(args.llm_suppression_csv)
SUPPRESSED_RELATION_REWARD_LOG = []

if args.llm_suppression_csv:
    print(f"Loaded LLM suppression rows: {len(LLM_SUPPRESSION_KEYS)}")
    print(f"LLM suppression policy: {args.llm_suppression_policy}")



glip_res_path = os.path.join(
    OUTPUT_DIR,
    f"{dataset}_modeltype-{model_type}_embsize-{embed_size}_globimgfeat-{glob_img_feat}_splitcand-{split_cand_par}_part{cur_part}"
    + (f"_debug-{'-'.join(map(str, debug_idxs))}" if debug_idxs else "")
    + ".json"
)

from lavis.models import load_model_and_preprocess
device = "cuda" if torch.cuda.is_available() else "cpu"
model, vis_processors, txt_processors = load_model_and_preprocess(name="blip2", model_type=model_type, is_eval=True, device=device)
model_global, _, _ = load_model_and_preprocess(name="blip2", model_type='pretrain', is_eval=True, device=device)


def extract_bbox_feats(raw_image, bboxes):
    if len(bboxes) == 0:
        return None
    sample = {"image": [], "text_input": []}
    for bbox in bboxes:
        bbox_image = raw_image.crop((bbox[0], bbox[1], bbox[2], bbox[3]))
        image = vis_processors["eval"](bbox_image).unsqueeze(0)
        sample['image'].append(image)

    sample['image'] = torch.vstack(sample['image']).to(device)
    features_image = model.extract_image_features_yzw(sample)
    return features_image

def extract_bbox_feats_mixed(raw_image, bboxes, relation_crop_by_local_grounded_pos=None, global_offset=0):
    if len(bboxes) == 0:
        return None
    relation_crop_by_local_grounded_pos = relation_crop_by_local_grounded_pos or {}
    sample = {'image': [], 'text_input': []}
    for j, bbox in enumerate(bboxes):
        local_grounded_pos = j - int(global_offset)
        crop_path = relation_crop_by_local_grounded_pos.get(local_grounded_pos)
        if crop_path and os.path.exists(crop_path):
            bbox_image = Image.open(crop_path).convert('RGB')
        else:
            bbox_image = raw_image.crop((bbox[0], bbox[1], bbox[2], bbox[3]))
        image = vis_processors['eval'](bbox_image).unsqueeze(0)
        sample['image'].append(image)
    sample['image'] = torch.vstack(sample['image']).to(device)
    features_image = model.extract_image_features_yzw(sample)
    return features_image


def extract_phrase_feats(phrases):
    if len(phrases) == 0:
        return None
    sample = {"image": [], "text_input": []}
    for i in range(len(phrases)):
        caption = phrases[i]
        text_input = txt_processors["eval"](caption)
        sample['text_input'].append(text_input)

    features_text = model.extract_text_features_yzw(sample)
    return features_text


def extract_phrase_feats_global(phrases):
    sample = {"image": [], "text_input": []}
    for i in range(len(phrases)):
        caption = phrases[i]
        text_input = txt_processors["eval"](caption)
        sample['text_input'].append(text_input)

    features_text = model_global.extract_text_features_yzw(sample)
    return features_text


def apply_geom_in_topk_per_sample(
    k_keep,
    itc_fid_geom_similarities,
    itm_fid_geom_similarities,
    itc_blip_similarities,
    itm_blip_similarities,
    jigsaw_geom_rel_types,
    jigsaw_geom_score_changed,
    jigsaw_geom_fusion_factors_itc,
    jigsaw_geom_fusion_modes_itc,
    jigsaw_geom_fusion_factors_itm,
    jigsaw_geom_fusion_modes_itm,
):
    """
    Keep only the top-k rewarded generic geom:in phrases per sample.

    This is a sample-level anti-overboost filter:
    - it does not disable geom:in globally
    - it keeps the strongest k geom:in local rewards
    - it resets weaker extra geom:in rewards back to raw BLIP
    """
    suppressed = [False] * len(jigsaw_geom_rel_types)

    if k_keep is None or int(k_keep) <= 0:
        return suppressed

    k_keep = int(k_keep)

    candidates = []
    for local_i, rel_type in enumerate(jigsaw_geom_rel_types):
        if rel_type != "in":
            continue

        score_pos = local_i + 1

        if score_pos >= len(itc_fid_geom_similarities):
            continue
        if score_pos >= len(itm_fid_geom_similarities):
            continue
        if score_pos >= len(itc_blip_similarities):
            continue
        if score_pos >= len(itm_blip_similarities):
            continue

        d_itc = max(
            0.0,
            float(itc_fid_geom_similarities[score_pos]) - float(itc_blip_similarities[score_pos])
        )
        d_itm = max(
            0.0,
            float(itm_fid_geom_similarities[score_pos]) - float(itm_blip_similarities[score_pos])
        )
        d_combined = d_itc + d_itm

        if d_combined > 0.0:
            candidates.append((d_combined, local_i, score_pos))

    if len(candidates) <= k_keep:
        return suppressed

    candidates.sort(key=lambda x: x[0], reverse=True)
    keep_local_ids = {local_i for _, local_i, _ in candidates[:k_keep]}

    for _, local_i, score_pos in candidates[k_keep:]:
        if local_i in keep_local_ids:
            continue

        # Reset weaker extra geom:in rewards back to raw BLIP.
        itc_fid_geom_similarities[score_pos] = itc_blip_similarities[score_pos]
        itm_fid_geom_similarities[score_pos] = itm_blip_similarities[score_pos]

        suppressed[local_i] = True
        jigsaw_geom_score_changed[local_i] = False

        jigsaw_geom_fusion_factors_itc[local_i] = 1.0
        jigsaw_geom_fusion_factors_itm[local_i] = 1.0
        jigsaw_geom_fusion_modes_itc[local_i] = f"suppressed_geom_in_top{k_keep}"
        jigsaw_geom_fusion_modes_itm[local_i] = f"suppressed_geom_in_top{k_keep}"

    return suppressed

#%%
images, candidates, refs, human_scores, human_scores_list, categories = annot_loader(dataset)
gpt_res = gpt_loader(dataset)
gpt_res_new = {}
for k, v in gpt_res.items():
    gpt_res_new[' '.join(k.split())] = v 
gpt_res = gpt_res_new

def _r12_norm_text(text):
    return ' '.join(str(text or '').strip().lower().replace('-', ' ').split())

def _r12_load_relation_aug_map():
    path = os.environ.get('RELATION_AUG_MAP_JSONL', '')
    by_idx = {}
    if path and os.path.exists(path):
        with open(path, 'r', encoding='utf-8', errors='replace') as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                idx0 = int(row['idx'])
                by_idx.setdefault(idx0, []).append(row)
    return by_idx

RELATION_AUG_BY_IDX = _r12_load_relation_aug_map()
print(f'[R12A-V5] relation augmentation rows={sum(len(v) for v in RELATION_AUG_BY_IDX.values())}, idxs={len(RELATION_AUG_BY_IDX)}')

glip_mask_dir = dataset_config[dataset]['glip_mask_dir']
sam_mask_dir = dataset_config[dataset]['sam_mask_dir']
oneformer_mask_dir = dataset_config[dataset]['oneformer_mask_dir']
saliency_map_dir = dataset_config[dataset]['saliency_map_dir']
glob_img_feat_dir = dataset_config[dataset]['glob_img_feat_dir']


#%%
part_images_num = int(len(images) / total_parts)
bgn_idx = part_images_num * cur_part
end_idx = len(images) if cur_part==total_parts-1 else part_images_num * (cur_part+1)
print(f"part {cur_part/total_parts}: bgn-{bgn_idx}, end-{end_idx}")

selected_indices = list(range(bgn_idx, end_idx))
if debug_idxs:
    selected_indices = [i for i in debug_idxs if bgn_idx <= i < end_idx]
    print(f"Running debug subset with {len(selected_indices)} item(s): {selected_indices}")

#%%

def _rtpt_format_seconds(seconds):
    seconds = max(0, int(seconds))
    return "{:02d}:{:02d}:{:02d}".format(
        seconds // 3600,
        (seconds % 3600) // 60,
        seconds % 60,
    )


def _rtpt_scoring_iter(iterable, total, model_type, cur_part):
    started_at = time.time()

    for completed, item in enumerate(iterable, start=1):
        yield item

        elapsed = time.time() - started_at
        rate = completed / elapsed if elapsed > 0 else 0.0

        if rate > 0:
            remaining = (total - completed) / rate
            remaining_text = _rtpt_format_seconds(remaining)
        else:
            remaining_text = "unknown"

        print(
            "[RTPT] BLIP2 scoring"
            f" | model_type={model_type}"
            f" | part={cur_part}"
            f" | item={completed}/{total}"
            f" | elapsed={_rtpt_format_seconds(elapsed)}"
            f" | remaining={remaining_text}",
            flush=True,
        )


res_json = {}
for idx in _rtpt_scoring_iter(
    tqdm(selected_indices),
    total=len(selected_indices),
    model_type=model_type,
    cur_part=cur_part,
):
    ################################################################################################
    # input
    image_path = images[idx]
    image_name = image_path.split('/')[-1]
    image_prefix = image_path.split('/')[-1].split('.')[0]
    one_cand = candidates[idx]
    #one_human_score = human_scores[idx]
    #print('idx', idx, image_path, one_human_score)
    #print(one_cand)
    one_cand = ' '.join(one_cand.split())
    gpt_result = copy.deepcopy(gpt_res[one_cand])
    _, candidate_objs, phrase_ids = Textual_HSG_new(one_cand, gpt_result)
    relation_aug_entries = [dict(x) for x in RELATION_AUG_BY_IDX.get(idx, [])]
    if relation_aug_entries:
        existing_phrase_norm_to_idx = {_r12_norm_text(p): i for i, p in enumerate(candidate_objs)}
        next_phrase_id = (max(phrase_ids) + 1) if phrase_ids else 0
        for aug in relation_aug_entries:
            phrase = ' '.join(str(aug.get('relation_phrase', '')).split())
            if not phrase:
                aug['_candidate_phrase_idx'] = None
                continue
            key = _r12_norm_text(phrase)
            if key in existing_phrase_norm_to_idx:
                aug['_candidate_phrase_idx'] = existing_phrase_norm_to_idx[key]
                aug['_relation_phrase_already_in_candidate_objs'] = True
            else:
                aug['_candidate_phrase_idx'] = len(candidate_objs)
                aug['_relation_phrase_already_in_candidate_objs'] = False
                candidate_objs.append(phrase)
                phrase_ids.append(next_phrase_id)
                next_phrase_id += 1
                existing_phrase_norm_to_idx[key] = aug['_candidate_phrase_idx']
    #print(gpt_result)
    saliency_map = np.load(os.path.join(saliency_map_dir, f'{image_prefix}.npy'), allow_pickle=True)

    glip_masks = np.load(os.path.join(glip_mask_dir, f'{image_prefix}.npy'), allow_pickle=True).item()
    glip_masks_new = {}
    for k, v in glip_masks.items():
        glip_masks_new[' '.join(k.split())] = v 
    glip_masks = glip_masks_new[one_cand]

    FILTERED_MASKS_WITH_GLIP_DIR = os.environ.get(
        "FILTERED_MASKS_WITH_GLIP_DIR",
        os.path.join(os.environ.get("HIFI_OUTPUT_ROOT", "outputs"), "filtered_masks_with_glip"),
    )
    os.makedirs(os.path.join(FILTERED_MASKS_WITH_GLIP_DIR, dataset), exist_ok=True)

    filtered_masks_with_glip_path = os.path.join(
        FILTERED_MASKS_WITH_GLIP_DIR, dataset, f"{idx}.npy"
    )

    if os.path.exists(filtered_masks_with_glip_path):
        filtered_masks_with_glip = np.load(
            filtered_masks_with_glip_path, allow_pickle=True
        )
    else:
        print(f"generate filtered_masks_with_glip to {dataset}/{idx}.npy")
        sam_masks = np.load(
            os.path.join(sam_mask_dir, f"{image_name}_sam_result.npy"),
            allow_pickle=True
        ).item()[image_name]

        oneformer_masks = np.load(
            os.path.join(oneformer_mask_dir, f"{image_prefix}.npy"),
            allow_pickle=True
        ).item()[image_prefix]

        oneformer_masks = convert_oneformer_format_to_sam(oneformer_masks)
        all_masks = merge_sam_and_oneformer(sam_masks, oneformer_masks, same_threshold=0.85)
        filtered_masks, keep_indices = mask_nms(all_masks, threshold=0.9)
        filtered_masks_with_glip = merge_glip_mask_to_img_all_masks(
            glip_masks, filtered_masks, same_threshold=0.85
        )
        np.save(filtered_masks_with_glip_path, filtered_masks_with_glip)

    # print('all masks', len(all_masks))
    # print('filtered_masks', len(filtered_masks))
    # print('all_masks_with_glip', len(filtered_masks_with_glip))
    # print(glip_masks['grounded_phrase_entities'])

    grounded_phrases, grounded_phrase_idxs, grounded_union_bboxes, grounded_all_bboxes = load_glip_with_sam(glip_masks)

    #print("segidx2bbox")
    segidx2bbox = get_segidx2bbox_from_masks(filtered_masks_with_glip)
    grounded_seg_idxs = []
    for grounded_i in range(len(grounded_phrases)):
        one_union_bbox = grounded_union_bboxes[grounded_i]
        one_all_bboxes = grounded_all_bboxes[grounded_i]
        one_grounded_seg_idxs = []
        for one in one_all_bboxes:
            for x in segidx2bbox:
                if one in segidx2bbox[x]:
                    one_grounded_seg_idxs.append(x)
        #print(grounded_phrases[grounded_i], one_grounded_seg_idxs)
        grounded_seg_idxs.append(one_grounded_seg_idxs)

    root_node = build_tree_with_root_glip(filtered_masks_with_glip, image_path, global_discard_threshold=0.03, discard_threshold=0.05, contain_threshold=0.75)
    #vis(root_node, filtered_masks_with_glip, image_path)

    id2info = {}
    root_node.walking_through_tree(None, id2info)
    raw_image = Image.open(image_path).convert("RGB")
    width = raw_image.size[0]
    height = raw_image.size[1]
    id2info[-1]['area'] = width * height
    # R12A-V5: add relation phrases as real grounded scoring units before BLIP feature extraction.
    REL_AUG_LOCAL_POSITIONS = []
    if relation_aug_entries:
        for aug in relation_aug_entries:
            phrase_idx_aug = aug.get('_candidate_phrase_idx')
            crop_path_aug = aug.get('crop_path', '')
            phrase_aug = ' '.join(str(aug.get('relation_phrase', '')).split())
            if phrase_idx_aug is None or not crop_path_aug or not os.path.exists(crop_path_aug):
                aug['_r12_add_status'] = 'skip_missing_phrase_idx_or_crop'
                continue
            if phrase_idx_aug in grounded_phrase_idxs:
                aug['_r12_add_status'] = 'already_grounded_by_existing_glip'
                continue
            grounded_pos_aug = len(grounded_phrases)
            grounded_phrases.append(phrase_aug)
            grounded_phrase_idxs.append(int(phrase_idx_aug))
            grounded_union_bboxes.append([0, 0, width, height])
            grounded_all_bboxes.append([])
            grounded_seg_idxs.append([])
            REL_AUG_LOCAL_POSITIONS.append((grounded_pos_aug, crop_path_aug, aug))
            aug['_r12_add_status'] = 'added_relation_grounded_phrase'

    # empty_pos = [i for i in range(len(grounded_bboxes)) if grounded_bboxes[i]==[]]
    # new_grounded_phrases = [one_cand] + [grounded_phrases[x] for x in range(len(grounded_phrases)) if x not in empty_pos]
    # new_grounded_bboxes = [[0, 0, raw_image.size[0], raw_image.size[1]]] + [grounded_bboxes[x][0] for x in range(len(grounded_phrases)) if x not in empty_pos]

    empty_pos = [x for x in range(len(candidate_objs)) if  x not in grounded_phrase_idxs]

    glob_cands = [x.strip() for x in one_cand.split('.') if x.strip()!=''] if split_cand_par else [one_cand] 

    if glob_img_feat:   # still need to extract global text feats 
        global_image_feature = np.load(os.path.join(glob_img_feat_dir, f'{image_name}.npy'), allow_pickle=True).item()
        new_grounded_phrases = grounded_phrases
        new_grounded_bboxes = grounded_union_bboxes
    else:
        new_grounded_phrases = [one_cand] + grounded_phrases
        new_grounded_bboxes = [[0, 0, raw_image.size[0], raw_image.size[1]]] + grounded_union_bboxes


    saliency_map_resized = cv2.resize(saliency_map,(width,height))
    saliency_weights = []
    for one_mask in filtered_masks_with_glip:
        # 使用mask来选择saliency map中相应的区域
        mask = one_mask['segmentation']
        if np.all(mask == False):
            saliency_weights.append(0.0)
            continue

        masked_saliency = saliency_map_resized * mask

        # 计算该区域的平均saliency值
        average_saliency = np.mean(masked_saliency[mask > 0])
        saliency_weights.append(average_saliency.item())
    #saliency_weights = torch.tensor(saliency_weights).to(device)

    # R12A-V5: add synthetic tree nodes for relation crops so score.py has valid i2t structure.
    REL_AUG_CROP_BY_GROUNDED_POS = {}
    if REL_AUG_LOCAL_POSITIONS:
        existing_ids = [int(x) for x in id2info.keys() if isinstance(x, int) and x >= 0]
        next_seg_id = (max(existing_ids) + 1) if existing_ids else 0
        root_depth = id2info.get(-1, {}).get('depth', 0)
        id2info.setdefault(-1, {'children': [], 'depth': 0})
        id2info[-1].setdefault('children', [])
        id2info[-1].setdefault('depth', 0)
        default_sal = float(np.mean(saliency_weights)) if len(saliency_weights) else 1.0
        for grounded_pos_aug, crop_path_aug, aug in REL_AUG_LOCAL_POSITIONS:
            seg_id_aug = next_seg_id
            next_seg_id += 1
            grounded_seg_idxs[grounded_pos_aug] = [seg_id_aug]
            id2info[seg_id_aug] = {
                'children': [],
                'depth': root_depth + 1,
                'area': width * height,
                'source': 'stage08r12a_v5_relation_augmented_generator',
                'phrase': aug.get('relation_phrase', ''),
                'relation_id': aug.get('relation_id', ''),
                'candidate_uid': aug.get('candidate_uid', ''),
                'crop_path': crop_path_aug,
            }
            if seg_id_aug not in id2info[-1]['children']:
                id2info[-1]['children'].append(seg_id_aug)
            while len(saliency_weights) <= seg_id_aug:
                saliency_weights.append(default_sal)
            saliency_weights[seg_id_aug] = default_sal
            REL_AUG_CROP_BY_GROUNDED_POS[grounded_pos_aug] = crop_path_aug

    #ipdb.set_trace()
    R12A_SKIP_JIGSAW_FOR_SYNTHETIC_RELATIONS = True
    REL_AUG_LOCAL_POSITION_SET = set([int(x[0]) for x in REL_AUG_LOCAL_POSITIONS]) if 'REL_AUG_LOCAL_POSITIONS' in locals() else set()

    features_image = extract_bbox_feats_mixed(
        raw_image,
        new_grounded_bboxes,
        relation_crop_by_local_grounded_pos=REL_AUG_CROP_BY_GROUNDED_POS,
        global_offset=(0 if glob_img_feat else 1),
    )
    features_text = extract_phrase_feats(new_grounded_phrases)

    if features_image==None:
        itm_similarities = []
        itc_similarities = []
    else:
        if embed_size == 256:
            candidate_obj_feats_normed = features_text['text_embeds_proj']
            image_feats_normed = features_image['image_embeds_proj']

        elif embed_size == 768:
            candidate_obj_feats_normed = features_text['text_embeds']
            image_feats_normed = features_image['image_embeds']
            candidate_obj_feats_normed = F.normalize(candidate_obj_feats_normed, dim=-1)
            image_feats_normed = F.normalize(image_feats_normed, dim=-1)
        else:
            raise Exception(f"Unexpected embed_size={embed_size}")

        candidate_obj_feats_normed = candidate_obj_feats_normed[:,0,:].unsqueeze(2)

        itc_similarities = torch.bmm(image_feats_normed, candidate_obj_feats_normed).squeeze(2).max(dim=1)[0]

        image_inputs = features_image['vit_feat'].to(model.device)
        text_ids = features_text['text_ids']
        text_atts = features_text['text_atts']
        with torch.no_grad():
            itm_output = model.compute_itm_yzw(
                image_inputs=image_inputs,
                text_ids=text_ids,
                text_atts=text_atts
            ).float()
        itm_similarities = torch.nn.functional.softmax(itm_output, dim=1)[:, 1]

        itm_similarities = itm_similarities.tolist()
        itc_similarities = itc_similarities.tolist()

    if glob_img_feat:
        global_features_text = extract_phrase_feats_global(glob_cands)
        if embed_size == 256:
            global_candidate_obj_feats_normed = global_features_text['text_embeds_proj']
            global_image_feats_normed = global_image_feature['image_embeds_proj'].repeat(len(glob_cands), 1, 1).to(model.device)

        elif embed_size == 768:
            global_candidate_obj_feats_normed = global_features_text['text_embeds']
            global_image_feats_normed = global_image_feature['image_embeds'].repeat(len(glob_cands), 1, 1).to(model.device)

            global_candidate_obj_feats_normed = F.normalize(global_candidate_obj_feats_normed, dim=-1)
            global_image_feats_normed = F.normalize(global_image_feats_normed, dim=-1)
        else:
            raise Exception(f"Unexpected embed_size={embed_size}")

        global_candidate_obj_feats_normed = global_candidate_obj_feats_normed[:,0,:].unsqueeze(2)
        global_itc_similarities = torch.bmm(global_image_feats_normed, global_candidate_obj_feats_normed).squeeze(2).max(dim=1)[0]

        global_image_inputs = global_image_feature['vit_feat'].repeat(len(glob_cands), 1, 1).to(model.device)
        global_text_ids = global_features_text['text_ids']
        global_text_atts = global_features_text['text_atts']
        with torch.no_grad():
            itm_output = model_global.compute_itm_yzw(
                image_inputs=global_image_inputs,
                text_ids=global_text_ids,
                text_atts=global_text_atts
            ).float()
        global_itm_similarities = torch.nn.functional.softmax(itm_output, dim=1)[:, 1]

        global_itc_similarity = global_itc_similarities.mean().tolist()
        global_itm_similarity = global_itm_similarities.mean().tolist()

        itm_similarities = [global_itm_similarity] + itm_similarities
        itc_similarities = [global_itc_similarity] + itc_similarities

    #print("human score", human_scores[idx],  grounded_seg_idxs)
    #ipdb.set_trace()
    # -------------------------------------------------
    # JIGSAW geometry: strict + reward/penalty fusion + fidelity-only
    # -------------------------------------------------
    itc_blip_similarities = itc_similarities.copy()
    itm_blip_similarities = itm_similarities.copy()

    # fidelity-only versions: start from raw BLIP
    itc_fid_geom_similarities = itc_similarities.copy()
    itm_fid_geom_similarities = itm_similarities.copy()

    geom_low_threshold = args.geom_low_thr
    geom_high_threshold = args.geom_high_thr
    geom_penalty_lambda = args.geom_penalty_lambda
    geom_reward_lambda = args.geom_reward_lambda

    jigsaw_geom_scores = [None] * len(grounded_phrases)
    jigsaw_geom_rel_types = [None] * len(grounded_phrases)
    jigsaw_geom_entities = [None] * len(grounded_phrases)
    jigsaw_geom_score_changed = [False] * len(grounded_phrases)

    # sample-level top-k suppression debug
    jigsaw_geom_suppressed_by_topk = [False] * len(grounded_phrases)
    jigsaw_geom_suppressed_by_llm = [False] * len(grounded_phrases)
    jigsaw_geom_llm_suppression_reason = [None] * len(grounded_phrases)

    # explicit fusion debug
    jigsaw_geom_fusion_factors_itc = [1.0] * len(grounded_phrases)
    jigsaw_geom_fusion_modes_itc = [None] * len(grounded_phrases)
    jigsaw_geom_fusion_factors_itm = [1.0] * len(grounded_phrases)
    jigsaw_geom_fusion_modes_itm = [None] * len(grounded_phrases)

    jigsaw_geom_role_subj_idx = [None] * len(grounded_phrases)
    jigsaw_geom_role_obj_idx = [None] * len(grounded_phrases)
    jigsaw_geom_role_swapped = [None] * len(grounded_phrases)
    jigsaw_geom_role_source = [None] * len(grounded_phrases)

    # effective per-phrase policy after family override
    jigsaw_geom_effective_enabled = [None] * len(grounded_phrases)
    jigsaw_geom_effective_low_thr = [None] * len(grounded_phrases)
    jigsaw_geom_effective_high_thr = [None] * len(grounded_phrases)
    jigsaw_geom_effective_penalty_lambda = [None] * len(grounded_phrases)
    jigsaw_geom_effective_reward_lambda = [None] * len(grounded_phrases)

    if len(itc_similarities) > 0 and len(itm_similarities) > 0:
        for local_i, phrase_i in enumerate(grounded_phrase_idxs):
            if R12A_SKIP_JIGSAW_FOR_SYNTHETIC_RELATIONS and local_i in REL_AUG_LOCAL_POSITION_SET:
                # Synthetic R12 relation phrases use exact verifier crops, not GLIP phrase-entity slots.
                # jigsaw_relation_scorers indexes glip_masks['grounded_phrase_entities'][phrase_i],
                # which does not exist for appended synthetic phrase ids.
                jigsaw_geom_rel_types[local_i] = 'r12_augmented_relation_crop'
                jigsaw_geom_entities[local_i] = [grounded_phrases[local_i]]
                jigsaw_geom_role_source[local_i] = 'r12_skip_jigsaw_synthetic_relation_slot'
                jigsaw_geom_effective_enabled[local_i] = False
                jigsaw_geom_fusion_modes_itc[local_i] = 'r12_skip_jigsaw_synthetic_relation_slot'
                jigsaw_geom_fusion_modes_itm[local_i] = 'r12_skip_jigsaw_synthetic_relation_slot'
                continue
            geom_score, rel_type, entity_names, role_info = compute_jigsaw_geom_for_phrase(
            glip_masks=glip_masks,
            phrase_i=phrase_i,
            phrase_text=grounded_phrases[local_i],
            img_w=width,
            img_h=height,
            filtered_masks_with_glip=filtered_masks_with_glip,
            gpt_result=gpt_result,
        )

            jigsaw_geom_entities[local_i] = entity_names

            if role_info is not None:
                jigsaw_geom_role_subj_idx[local_i] = role_info.get("subj_idx")
                jigsaw_geom_role_obj_idx[local_i] = role_info.get("obj_idx")
                jigsaw_geom_role_swapped[local_i] = role_info.get("swapped")
                jigsaw_geom_role_source[local_i] = role_info.get("role_source")

            if geom_score is None:
                continue

            jigsaw_geom_scores[local_i] = float(geom_score)
            jigsaw_geom_rel_types[local_i] = rel_type

            # index 0 is the global score; local phrases start from +1
            score_pos = local_i + 1

            geom_fusion = get_relation_fusion_params(
                kind="geom",
                rel_type=rel_type,
                low_thr=geom_low_threshold,
                high_thr=geom_high_threshold,
                penalty_lambda=geom_penalty_lambda,
                reward_lambda=geom_reward_lambda,
            )

            jigsaw_geom_effective_enabled[local_i] = bool(geom_fusion["enabled"])
            jigsaw_geom_effective_low_thr[local_i] = float(geom_fusion["low_thr"])
            jigsaw_geom_effective_high_thr[local_i] = float(geom_fusion["high_thr"])
            jigsaw_geom_effective_penalty_lambda[local_i] = float(geom_fusion["penalty_lambda"])
            jigsaw_geom_effective_reward_lambda[local_i] = float(geom_fusion["reward_lambda"])

            if not geom_fusion["enabled"]:
                jigsaw_geom_fusion_factors_itc[local_i] = 1.0
                jigsaw_geom_fusion_modes_itc[local_i] = "disabled_policy"
                jigsaw_geom_fusion_factors_itm[local_i] = 1.0
                jigsaw_geom_fusion_modes_itm[local_i] = "disabled_policy"
                jigsaw_geom_score_changed[local_i] = False
                continue

            new_itc, fusion_factor_itc, fusion_mode_itc, changed_itc = fuse_blip_with_relation(
                blip_score=itc_blip_similarities[score_pos],
                rel_score=geom_score,
                low_thr=geom_fusion["low_thr"],
                high_thr=geom_fusion["high_thr"],
                penalty_lambda=geom_fusion["penalty_lambda"],
                reward_lambda=geom_fusion["reward_lambda"],
                score_kind="itc",
            )

            new_itm, fusion_factor_itm, fusion_mode_itm, changed_itm = fuse_blip_with_relation(
                blip_score=itm_blip_similarities[score_pos],
                rel_score=geom_score,
                low_thr=geom_fusion["low_thr"],
                high_thr=geom_fusion["high_thr"],
                penalty_lambda=geom_fusion["penalty_lambda"],
                reward_lambda=geom_fusion["reward_lambda"],
                score_kind="itm",
            )

            # -------------------------------------------------
            # Optional A4 LLM-gated reward suppression
            # -------------------------------------------------
            llm_supp_key = make_llm_suppression_key(
                sample_id=idx,
                mode="geom",
                relation_index=phrase_i,
                phrase=grounded_phrases[local_i],
                current_relation=rel_type,
                entities=" | ".join(entity_names) if isinstance(entity_names, (list, tuple)) else entity_names,
            )

            if args.llm_suppression_csv and llm_supp_key in LLM_SUPPRESSION_KEYS:
                supp_meta = LLM_SUPPRESSION_TABLE.get(llm_supp_key, {})

                original_delta_itc = float(new_itc - itc_blip_similarities[score_pos])
                original_delta_itm = float(new_itm - itm_blip_similarities[score_pos])
                original_delta_combined = float(0.5 * (original_delta_itc + original_delta_itm))

                jigsaw_geom_suppressed_by_llm[local_i] = True
                jigsaw_geom_llm_suppression_reason[local_i] = args.llm_suppression_policy or "llm_suppression"

                jigsaw_geom_fusion_factors_itc[local_i] = 1.0
                jigsaw_geom_fusion_modes_itc[local_i] = "suppressed_by_llm_gate"
                jigsaw_geom_fusion_factors_itm[local_i] = 1.0
                jigsaw_geom_fusion_modes_itm[local_i] = "suppressed_by_llm_gate"
                jigsaw_geom_score_changed[local_i] = False

                SUPPRESSED_RELATION_REWARD_LOG.append({
                    "sample_id": idx,
                    "mode": "geom",
                    "relation_index": phrase_i,
                    "local_i": local_i,
                    "phrase": grounded_phrases[local_i],
                    "current_relation": rel_type,
                    "entities": " | ".join(entity_names) if isinstance(entity_names, (list, tuple)) else entity_names,
                    "jigsaw_score": float(geom_score),
                    "blip_itc_before": float(itc_blip_similarities[score_pos]),
                    "blip_itm_before": float(itm_blip_similarities[score_pos]),
                    "would_be_itc_after": float(new_itc),
                    "would_be_itm_after": float(new_itm),
                    "original_delta_itc": original_delta_itc,
                    "original_delta_itm": original_delta_itm,
                    "original_delta_combined": original_delta_combined,
                    "suppression_policy": args.llm_suppression_policy or "llm_suppression",
                    "rule_relation_type": supp_meta.get("rule_relation_type", ""),
                    "llm_relation_type": supp_meta.get("llm_relation_type", ""),
                    "effective_relation_type_safe": supp_meta.get("effective_relation_type_safe", ""),
                    "llm_confidence": supp_meta.get("llm_confidence", ""),
                    "llm_informativeness": supp_meta.get("llm_informativeness", ""),
                    "llm_reason": supp_meta.get("llm_reason", ""),
                    "candidate": one_cand,
                    "image_path": image_path,
                })

                # Do not apply the relation reward. Keep raw BLIP score for this phrase.
                continue

            itc_fid_geom_similarities[score_pos] = new_itc
            itm_fid_geom_similarities[score_pos] = new_itm

            # ITC debug
            jigsaw_geom_fusion_factors_itc[local_i] = fusion_factor_itc
            jigsaw_geom_fusion_modes_itc[local_i] = fusion_mode_itc

            # ITM debug
            jigsaw_geom_fusion_factors_itm[local_i] = fusion_factor_itm
            jigsaw_geom_fusion_modes_itm[local_i] = fusion_mode_itm

            jigsaw_geom_score_changed[local_i] = changed_itc or changed_itm

    # -------------------------------------------------
    # Optional sample-level top-k filter for generic geom:in rewards
    # -------------------------------------------------
    if len(itc_fid_geom_similarities) > 0 and len(itm_fid_geom_similarities) > 0:
        jigsaw_geom_suppressed_by_topk = apply_geom_in_topk_per_sample(
            k_keep=args.geom_in_topk_per_sample,
            itc_fid_geom_similarities=itc_fid_geom_similarities,
            itm_fid_geom_similarities=itm_fid_geom_similarities,
            itc_blip_similarities=itc_blip_similarities,
            itm_blip_similarities=itm_blip_similarities,
            jigsaw_geom_rel_types=jigsaw_geom_rel_types,
            jigsaw_geom_score_changed=jigsaw_geom_score_changed,
            jigsaw_geom_fusion_factors_itc=jigsaw_geom_fusion_factors_itc,
            jigsaw_geom_fusion_modes_itc=jigsaw_geom_fusion_modes_itc,
            jigsaw_geom_fusion_factors_itm=jigsaw_geom_fusion_factors_itm,
            jigsaw_geom_fusion_modes_itm=jigsaw_geom_fusion_modes_itm,
        )

    # -------------------------------------------------
    # JIGSAW depth: front_of / behind, reward/penalty fusion, fidelity-only
    # -------------------------------------------------
    depth_map = load_depth_map_for_image(image_prefix, width, height)

    # start from geom-adjusted fidelity scores
    itc_fid_depth_similarities = itc_fid_geom_similarities.copy()
    itm_fid_depth_similarities = itm_fid_geom_similarities.copy()

    depth_low_threshold = args.depth_low_thr
    depth_high_threshold = args.depth_high_thr
    depth_penalty_lambda = args.depth_penalty_lambda
    depth_reward_lambda = args.depth_reward_lambda

    jigsaw_depth_scores = [None] * len(grounded_phrases)
    jigsaw_depth_rel_types = [None] * len(grounded_phrases)
    jigsaw_depth_entities = [None] * len(grounded_phrases)
    jigsaw_depth_score_changed = [False] * len(grounded_phrases)

    # explicit fusion debug
    jigsaw_depth_fusion_factors_itc = [1.0] * len(grounded_phrases)
    jigsaw_depth_fusion_modes_itc = [None] * len(grounded_phrases)
    jigsaw_depth_fusion_factors_itm = [1.0] * len(grounded_phrases)
    jigsaw_depth_fusion_modes_itm = [None] * len(grounded_phrases)

    jigsaw_depth_role_subj_idx = [None] * len(grounded_phrases)
    jigsaw_depth_role_obj_idx = [None] * len(grounded_phrases)
    jigsaw_depth_role_swapped = [None] * len(grounded_phrases)
    jigsaw_depth_role_source = [None] * len(grounded_phrases)

    # effective per-phrase policy after family override
    jigsaw_depth_effective_enabled = [None] * len(grounded_phrases)
    jigsaw_depth_effective_low_thr = [None] * len(grounded_phrases)
    jigsaw_depth_effective_high_thr = [None] * len(grounded_phrases)
    jigsaw_depth_effective_penalty_lambda = [None] * len(grounded_phrases)
    jigsaw_depth_effective_reward_lambda = [None] * len(grounded_phrases)

    # full depth debug output
    jigsaw_depth_subj_near = [None] * len(grounded_phrases)
    jigsaw_depth_subj_far  = [None] * len(grounded_phrases)
    jigsaw_depth_obj_near  = [None] * len(grounded_phrases)
    jigsaw_depth_obj_far   = [None] * len(grounded_phrases)

    if depth_map is not None and len(itc_fid_depth_similarities) > 0 and len(itm_fid_depth_similarities) > 0:
        for local_i, phrase_i in enumerate(grounded_phrase_idxs):
            if R12A_SKIP_JIGSAW_FOR_SYNTHETIC_RELATIONS and local_i in REL_AUG_LOCAL_POSITION_SET:
                # Synthetic R12 relation phrases use exact verifier crops, not GLIP phrase-entity slots.
                jigsaw_depth_rel_types[local_i] = 'r12_augmented_relation_crop'
                jigsaw_depth_entities[local_i] = [grounded_phrases[local_i]]
                jigsaw_depth_role_source[local_i] = 'r12_skip_jigsaw_synthetic_relation_slot'
                jigsaw_depth_effective_enabled[local_i] = False
                jigsaw_depth_fusion_modes_itc[local_i] = 'r12_skip_jigsaw_synthetic_relation_slot'
                jigsaw_depth_fusion_modes_itm[local_i] = 'r12_skip_jigsaw_synthetic_relation_slot'
                continue
            depth_score, rel_type, entity_names, subj_near, subj_far, obj_near, obj_far, role_info = compute_jigsaw_depth_for_phrase(
                glip_masks=glip_masks,
                phrase_i=phrase_i,
                phrase_text=grounded_phrases[local_i],
                depth_map=depth_map,
                img_w=width,
                img_h=height,
                filtered_masks_with_glip=filtered_masks_with_glip,
                gpt_result=gpt_result,
            )

            jigsaw_depth_entities[local_i] = entity_names
            if role_info is not None:
                jigsaw_depth_role_subj_idx[local_i] = role_info.get("subj_idx")
                jigsaw_depth_role_obj_idx[local_i] = role_info.get("obj_idx")
                jigsaw_depth_role_swapped[local_i] = role_info.get("swapped")
                jigsaw_depth_role_source[local_i] = role_info.get("role_source")
            jigsaw_depth_subj_near[local_i] = None if subj_near is None else float(subj_near)
            jigsaw_depth_subj_far[local_i]  = None if subj_far  is None else float(subj_far)
            jigsaw_depth_obj_near[local_i]  = None if obj_near  is None else float(obj_near)
            jigsaw_depth_obj_far[local_i]   = None if obj_far   is None else float(obj_far)

            if depth_score is None:
                continue

            jigsaw_depth_scores[local_i] = float(depth_score)
            jigsaw_depth_rel_types[local_i] = rel_type

            score_pos = local_i + 1

            depth_fusion = get_relation_fusion_params(
                kind="depth",
                rel_type=rel_type,
                low_thr=depth_low_threshold,
                high_thr=depth_high_threshold,
                penalty_lambda=depth_penalty_lambda,
                reward_lambda=depth_reward_lambda,
            )

            jigsaw_depth_effective_enabled[local_i] = bool(depth_fusion["enabled"])
            jigsaw_depth_effective_low_thr[local_i] = float(depth_fusion["low_thr"])
            jigsaw_depth_effective_high_thr[local_i] = float(depth_fusion["high_thr"])
            jigsaw_depth_effective_penalty_lambda[local_i] = float(depth_fusion["penalty_lambda"])
            jigsaw_depth_effective_reward_lambda[local_i] = float(depth_fusion["reward_lambda"])

            if not depth_fusion["enabled"]:
                jigsaw_depth_fusion_factors_itc[local_i] = 1.0
                jigsaw_depth_fusion_modes_itc[local_i] = "disabled_policy"
                jigsaw_depth_fusion_factors_itm[local_i] = 1.0
                jigsaw_depth_fusion_modes_itm[local_i] = "disabled_policy"
                jigsaw_depth_score_changed[local_i] = False
                continue

            new_itc, fusion_factor_itc, fusion_mode_itc, changed_itc = fuse_blip_with_relation(
                blip_score=itc_fid_depth_similarities[score_pos],
                rel_score=depth_score,
                low_thr=depth_fusion["low_thr"],
                high_thr=depth_fusion["high_thr"],
                penalty_lambda=depth_fusion["penalty_lambda"],
                reward_lambda=depth_fusion["reward_lambda"],
                score_kind="itc",
            )

            new_itm, fusion_factor_itm, fusion_mode_itm, changed_itm = fuse_blip_with_relation(
                blip_score=itm_fid_depth_similarities[score_pos],
                rel_score=depth_score,
                low_thr=depth_fusion["low_thr"],
                high_thr=depth_fusion["high_thr"],
                penalty_lambda=depth_fusion["penalty_lambda"],
                reward_lambda=depth_fusion["reward_lambda"],
                score_kind="itm",
            )

            itc_fid_depth_similarities[score_pos] = new_itc
            itm_fid_depth_similarities[score_pos] = new_itm

            # ITC debug
            jigsaw_depth_fusion_factors_itc[local_i] = fusion_factor_itc
            jigsaw_depth_fusion_modes_itc[local_i] = fusion_mode_itc

            # ITM debug
            jigsaw_depth_fusion_factors_itm[local_i] = fusion_factor_itm
            jigsaw_depth_fusion_modes_itm[local_i] = fusion_mode_itm

            jigsaw_depth_score_changed[local_i] = changed_itc or changed_itm
    else:
        itc_fid_depth_similarities = itc_fid_geom_similarities.copy()
        itm_fid_depth_similarities = itm_fid_geom_similarities.copy()

    res_json[idx] = {
    # raw BLIP scores (keep baseline behavior available)
    'itc': itc_blip_similarities,
    'itm': itm_blip_similarities,
    'itc_blip': itc_blip_similarities,
    'itm_blip': itm_blip_similarities,

    # fidelity-only geometry-adjusted scores
    'itc_fid_geom': itc_fid_geom_similarities,
    'itm_fid_geom': itm_fid_geom_similarities,

    # fidelity-only depth-adjusted scores (applied on top of geom-adjusted scores)
    'itc_fid_depth': itc_fid_depth_similarities,
    'itm_fid_depth': itm_fid_depth_similarities,

    # geometry debug
    'jigsaw_geom_scores': jigsaw_geom_scores,
    'jigsaw_geom_rel_types': jigsaw_geom_rel_types,
    'jigsaw_geom_entities': jigsaw_geom_entities,
    'jigsaw_geom_score_changed': jigsaw_geom_score_changed,

    # sample-level top-k suppression debug
    'jigsaw_geom_in_topk_per_sample': args.geom_in_topk_per_sample,
    'jigsaw_geom_suppressed_by_topk': jigsaw_geom_suppressed_by_topk,
    'jigsaw_geom_suppressed_by_llm': jigsaw_geom_suppressed_by_llm,
    'jigsaw_geom_llm_suppression_reason': jigsaw_geom_llm_suppression_reason,

    # fusion debug
    'jigsaw_geom_fusion_factors_itc': jigsaw_geom_fusion_factors_itc,
    'jigsaw_geom_fusion_modes_itc': jigsaw_geom_fusion_modes_itc,
    'jigsaw_geom_fusion_factors_itm': jigsaw_geom_fusion_factors_itm,
    'jigsaw_geom_fusion_modes_itm': jigsaw_geom_fusion_modes_itm,
    'jigsaw_geom_default_low_thr': geom_low_threshold,
    'jigsaw_geom_default_high_thr': geom_high_threshold,
    'jigsaw_geom_default_penalty_lambda': geom_penalty_lambda,
    'jigsaw_geom_default_reward_lambda': geom_reward_lambda,
    'jigsaw_geom_effective_enabled': jigsaw_geom_effective_enabled,
    'jigsaw_geom_effective_low_thr': jigsaw_geom_effective_low_thr,
    'jigsaw_geom_effective_high_thr': jigsaw_geom_effective_high_thr,
    'jigsaw_geom_effective_penalty_lambda': jigsaw_geom_effective_penalty_lambda,
    'jigsaw_geom_effective_reward_lambda': jigsaw_geom_effective_reward_lambda,

    'jigsaw_geom_role_subj_idx': jigsaw_geom_role_subj_idx,
    'jigsaw_geom_role_obj_idx': jigsaw_geom_role_obj_idx,
    'jigsaw_geom_role_swapped': jigsaw_geom_role_swapped,
    'jigsaw_geom_role_source': jigsaw_geom_role_source,

    # depth debug
    'jigsaw_depth_scores': jigsaw_depth_scores,
    'jigsaw_depth_rel_types': jigsaw_depth_rel_types,
    'jigsaw_depth_entities': jigsaw_depth_entities,
    'jigsaw_depth_score_changed': jigsaw_depth_score_changed,

    # fusion debug
    'jigsaw_depth_fusion_factors_itc': jigsaw_depth_fusion_factors_itc,
    'jigsaw_depth_fusion_modes_itc': jigsaw_depth_fusion_modes_itc,
    'jigsaw_depth_fusion_factors_itm': jigsaw_depth_fusion_factors_itm,
    'jigsaw_depth_fusion_modes_itm': jigsaw_depth_fusion_modes_itm,
    'jigsaw_depth_default_low_thr': depth_low_threshold,
    'jigsaw_depth_default_high_thr': depth_high_threshold,
    'jigsaw_depth_default_penalty_lambda': depth_penalty_lambda,
    'jigsaw_depth_default_reward_lambda': depth_reward_lambda,
    'jigsaw_depth_effective_enabled': jigsaw_depth_effective_enabled,
    'jigsaw_depth_effective_low_thr': jigsaw_depth_effective_low_thr,
    'jigsaw_depth_effective_high_thr': jigsaw_depth_effective_high_thr,
    'jigsaw_depth_effective_penalty_lambda': jigsaw_depth_effective_penalty_lambda,
    'jigsaw_depth_effective_reward_lambda': jigsaw_depth_effective_reward_lambda,

    'jigsaw_depth_role_subj_idx': jigsaw_depth_role_subj_idx,
    'jigsaw_depth_role_obj_idx': jigsaw_depth_role_obj_idx,
    'jigsaw_depth_role_swapped': jigsaw_depth_role_swapped,
    'jigsaw_depth_role_source': jigsaw_depth_role_source,

    # full depth debug output
    'jigsaw_depth_subj_near': jigsaw_depth_subj_near,
    'jigsaw_depth_subj_far': jigsaw_depth_subj_far,
    'jigsaw_depth_obj_near': jigsaw_depth_obj_near,
    'jigsaw_depth_obj_far': jigsaw_depth_obj_far,

    'depth_map_found': depth_map is not None,

    'id2info': id2info,
    'grounded_seg_idxs': grounded_seg_idxs,
    'saliency_weights': saliency_weights,
    'human_score': human_scores_list[idx] if human_scores_list else human_scores[idx],
    'phrases': candidate_objs,
    'phrase_ids': phrase_ids,
    'grounded_phrases': grounded_phrases,
    'grounded_phrase_idxs': grounded_phrase_idxs,
    'image_path': image_path,
    'candidate': one_cand,
    'category': categories[idx] if categories else ''
    }
    # print(f'itm global: {itm_similarities[0]:.8f}')
    # print(f'itc global: {itc_similarities[0]:.8f}')

#ipdb.set_trace()
#%%
with open(glip_res_path, 'w') as f:
    json.dump(res_json, f, indent=4)

if args.llm_suppression_csv:
    suppressed_csv_path = os.path.join(OUTPUT_DIR, "suppressed_relation_rewards.csv")
    pd.DataFrame(SUPPRESSED_RELATION_REWARD_LOG).to_csv(suppressed_csv_path, index=False)
    print(f"Wrote LLM suppressed relation rewards: {suppressed_csv_path}")
    print(f"Suppressed relation rewards count: {len(SUPPRESSED_RELATION_REWARD_LOG)}")

with open(glip_res_path, 'r') as f:
    res_data = json.load(f)
res_data = {int(k):v for k,v in res_data.items()}
for idx in res_data:
    res_data[idx]['id2info'] = {int(k):v for k,v in res_data[idx]['id2info'].items()}

if not debug_idxs:
    print_score(res_data, dataset)
else:
    print(f"Debug run complete. Saved subset JSON to: {glip_res_path}")
    print(f"Returned idxs: {sorted(res_data.keys())}")

print(f'Done. dataset={dataset}, glip_thr={glip_thr}, embed_size={embed_size}, model_type={model_type}')
