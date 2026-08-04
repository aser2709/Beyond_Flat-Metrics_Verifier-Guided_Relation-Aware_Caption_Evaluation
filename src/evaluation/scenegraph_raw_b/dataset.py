from pascal50s import Pascal50sDataset
from tqdm import tqdm
import json
import numpy as np
import os

dataset_config = {
  "pascal50s": {
    "gpt_txt": "${HIFI_LEGACY_WORK_ROOT}/Pascal50S/GPT_text/pascal50s_hsg_by_gpt_v2.txt",
    "glip_mask_dir": "${HIFI_LEGACY_WORK_ROOT}/Pascal50S/GLIP_with_SAM",
    "sam_mask_dir": "${HIFI_LEGACY_WORK_ROOT}/Pascal50S/SAM",
    "oneformer_mask_dir": "${HIFI_LEGACY_WORK_ROOT}/Pascal50S/OneFormer",
    "saliency_map_dir": "${HIFI_LEGACY_WORK_ROOT}/Pascal50S/Saliency",
    "glob_img_feat_dir": "${HIFI_LEGACY_WORK_ROOT}/Pascal50S/img_feats"
  },
  "flickr8k_exp": {
    "input_json": "${HIFI_DATA_ROOT}/flickr8k_exp/flickr8k.json",
    "image_directory": "${HIFI_DATA_ROOT}/flickr8k_exp/images",
    "gpt_txt": "${HIFI_LEGACY_WORK_ROOT}/Flickr/GPT_text/flickr8k_hsg_by_gpt_v2.txt",
    "glip_mask_dir": "${HIFI_LEGACY_WORK_ROOT}/Flickr/GLIP_with_SAM",
    "sam_mask_dir": "${HIFI_LEGACY_WORK_ROOT}/Flickr/SAM",
    "oneformer_mask_dir": "${HIFI_LEGACY_WORK_ROOT}/Flickr/OneFormer",
    "saliency_map_dir": "${HIFI_LEGACY_WORK_ROOT}/Flickr/Saliency",
    "glob_img_feat_dir":"${HIFI_LEGACY_WORK_ROOT}/Flickr/img_feats"
  },
  "composite": {
    "input_json": "${HIFI_LEGACY_DATA_ROOT}/Composite_Dataset/composite.json",
    "image_directory": "${HIFI_LEGACY_DATA_ROOT}/Composite_Dataset/all_images",
    "gpt_txt": "${HIFI_LEGACY_HSG_ROOT}/hsg/composite_hsg_by_gpt_v2.txt",
    "glip_mask_dir": "${HIFI_LEGACY_HSG_ROOT}/cap_eval_with_grounding/glip_res_with_sam/composite",
    "sam_mask_dir": "${HIFI_LEGACY_HSG_ROOT}/sam_results/masks/Composite",
    "oneformer_mask_dir": "${HIFI_LEGACY_HSG_ROOT}/oneformer_results/composite",
    "saliency_map_dir": "${HIFI_LEGACY_HSG_ROOT}/saliency_results/composite",
    "glob_img_feat_dir":"${HIFI_LEGACY_HSG_ROOT}/cap_eval_with_grounding/img_feats/composite"
  },
  "img_par_neg_obj": {
    "input_json": "${HIFI_LEGACY_HSG_ROOT}/long_context_dataset/img_par_with_neg_obj_2182.json",
    "image_directory": "${HIFI_LEGACY_DATA_ROOT}/vg/images",
    "gpt_txt": "${HIFI_LEGACY_HSG_ROOT}/long_context_dataset/img_par_with_neg_obj_by_gpt.txt",
    "glip_mask_dir": "${HIFI_LEGACY_HSG_ROOT}/cap_eval_with_grounding/glip_res_with_sam/img_par_neg_obj",
    "sam_mask_dir": "${HIFI_LEGACY_HSG_ROOT}/sam_results/masks/ImageParagraphs",
    "oneformer_mask_dir": "${HIFI_LEGACY_HSG_ROOT}/oneformer_results/ImageParagraphs",
    "saliency_map_dir": "${HIFI_LEGACY_HSG_ROOT}/saliency_results/ImageParagraphs",
    "glob_img_feat_dir":"${HIFI_LEGACY_HSG_ROOT}/cap_eval_with_grounding/img_feats/ImageParagraphs"
  },
  "img_par_neg_rel": {
    "input_json": "${HIFI_LEGACY_HSG_ROOT}/long_context_dataset/img_par_with_neg_rel.json",
    "image_directory": "${HIFI_LEGACY_DATA_ROOT}/vg/images",
    "gpt_txt": "${HIFI_LEGACY_HSG_ROOT}/long_context_dataset/img_par_neg_rel_hsg_by_gpt_v3_json.txt",
    "glip_mask_dir": "${HIFI_LEGACY_HSG_ROOT}/cap_eval_with_grounding/glip_res_with_sam/img_par_neg_rel",
    "sam_mask_dir": "${HIFI_LEGACY_HSG_ROOT}/sam_results/masks/ImageParagraphs",
    "oneformer_mask_dir": "${HIFI_LEGACY_HSG_ROOT}/oneformer_results/ImageParagraphs",
    "saliency_map_dir": "${HIFI_LEGACY_HSG_ROOT}/saliency_results/ImageParagraphs",
    "glob_img_feat_dir":"${HIFI_LEGACY_HSG_ROOT}/cap_eval_with_grounding/img_feats/ImageParagraphs"
  },
  "img_par_neg_attr": {
    "input_json": "${HIFI_LEGACY_HSG_ROOT}/long_context_dataset/img_par_with_neg_attr.json",
    "image_directory": "${HIFI_LEGACY_DATA_ROOT}/vg/images",
    "gpt_txt": "${HIFI_LEGACY_HSG_ROOT}/long_context_dataset/img_par_neg_attr_hsg_by_gpt_v3_json.txt",
    "glip_mask_dir": "${HIFI_LEGACY_HSG_ROOT}/cap_eval_with_grounding/glip_res_with_sam/img_par_neg_attr",
    "sam_mask_dir": "${HIFI_LEGACY_HSG_ROOT}/sam_results/masks/ImageParagraphs",
    "oneformer_mask_dir": "${HIFI_LEGACY_HSG_ROOT}/oneformer_results/ImageParagraphs",
    "saliency_map_dir": "${HIFI_LEGACY_HSG_ROOT}/saliency_results/ImageParagraphs",
    "glob_img_feat_dir":"${HIFI_LEGACY_HSG_ROOT}/cap_eval_with_grounding/img_feats/ImageParagraphs"
  },
  "thumb": {
    "input_json": "${HIFI_LEGACY_HSG_ROOT}/long_context_dataset/thumb.json",
    "image_directory": "${HIFI_LEGACY_DATA_ROOT}/THumB/mscoco/THumB_images",
    "gpt_txt": "${HIFI_LEGACY_HSG_ROOT}/long_context_dataset/thumb_hsg_by_gpt_v3_json.txt",
    "glip_mask_dir": "${HIFI_LEGACY_HSG_ROOT}/cap_eval_with_grounding/glip_res_with_sam/thumb",
    "sam_mask_dir": "${HIFI_LEGACY_HSG_ROOT}/sam_results/masks/thumb",
    "oneformer_mask_dir": "${HIFI_LEGACY_HSG_ROOT}/oneformer_results/thumb",
    "saliency_map_dir": "${HIFI_LEGACY_HSG_ROOT}/saliency_results/thumb",
    "glob_img_feat_dir":"${HIFI_LEGACY_HSG_ROOT}/cap_eval_with_grounding/img_feats/thumb"
  },
  "openimages_relations_450": {
    "input_json": "${HIFI_LEGACY_WORK_ROOT}/Open_Image/openimages_relations_450/openimages_relations_450.json",
    "image_directory": "${HIFI_DATA_ROOT}/openimages_v7/images",
    "gpt_txt": "${HIFI_LEGACY_WORK_ROOT}/Open_Image/openimages_relations_450/openimages_relations_450_hsg_by_rule.jsonl",
    "glip_mask_dir": "${HIFI_LEGACY_WORK_ROOT}/Open_Image/openimages_relations_450/GLIP_with_SAM",
    "sam_mask_dir": "${HIFI_LEGACY_WORK_ROOT}/Open_Image/openimages_relations_450/SAM",
    "oneformer_mask_dir": "${HIFI_LEGACY_WORK_ROOT}/Open_Image/openimages_relations_450/OneFormer",
    "saliency_map_dir": "${HIFI_LEGACY_WORK_ROOT}/Open_Image/openimages_relations_450/Saliency",
    "glob_img_feat_dir": "${HIFI_LEGACY_WORK_ROOT}/Open_Image/openimages_relations_450/img_feats"
  },
  "openimages_relations_399": {
    "input_json": "${HIFI_LEGACY_WORK_ROOT}/Open_Image/openimages_relations_450/openimages_relations_399.json",
    "image_directory": "${HIFI_DATA_ROOT}/openimages_v7/images",
    "gpt_txt": "${HIFI_LEGACY_WORK_ROOT}/Open_Image/openimages_relations_450/openimages_relations_450_hsg_by_rule.jsonl",
    "glip_mask_dir": "${HIFI_LEGACY_WORK_ROOT}/Open_Image/openimages_relations_450/GLIP_with_SAM",
    "sam_mask_dir": "${HIFI_LEGACY_WORK_ROOT}/Open_Image/openimages_relations_450/SAM",
    "oneformer_mask_dir": "${HIFI_LEGACY_WORK_ROOT}/Open_Image/openimages_relations_450/OneFormer",
    "saliency_map_dir": "${HIFI_LEGACY_WORK_ROOT}/Open_Image/openimages_relations_450/Saliency",
    "glob_img_feat_dir": "${HIFI_LEGACY_WORK_ROOT}/Open_Image/openimages_relations_450/img_feats"
  }

}





# ============================================================
# Scenegraph raw-B lock datasets
# Added in run-local copy only.
# ============================================================
dataset_config["vrd_scenegraph_rel_n500"] = {
    "input_json": "${HIFI_PIPELINE_WORKSPACE}/scenegraph_relation_minibench_v1/vrd_scenegraph_rel_n500/production_stage00_06/00_benchmark_manifest/hifi_input_raw_B.json",
    "image_directory": "/",
    "gpt_txt": "${HIFI_PIPELINE_WORKSPACE}/scenegraph_relation_minibench_v1/vrd_scenegraph_rel_n500/production_stage00_06/00_text_hsg/final_text_hsg.jsonl",
    "glip_mask_dir": "${HIFI_PIPELINE_WORKSPACE}/scenegraph_relation_minibench_v1/vrd_scenegraph_rel_n500/production_stage00_06/02_preprocessing/GLIP_with_SAM",
    "sam_mask_dir": "${HIFI_PIPELINE_WORKSPACE}/scenegraph_relation_minibench_v1/vrd_scenegraph_rel_n500/production_stage00_06/02_preprocessing/SAM",
    "oneformer_mask_dir": "${HIFI_PIPELINE_WORKSPACE}/scenegraph_relation_minibench_v1/vrd_scenegraph_rel_n500/production_stage00_06/02_preprocessing/OneFormer",
    "saliency_map_dir": "${HIFI_PIPELINE_WORKSPACE}/scenegraph_relation_minibench_v1/vrd_scenegraph_rel_n500/production_stage00_06/02_preprocessing/Saliency",
    "glob_img_feat_dir": "${HIFI_PIPELINE_WORKSPACE}/scenegraph_relation_minibench_v1/vrd_scenegraph_rel_n500/production_stage00_06/02_preprocessing/img_feats",
}

dataset_config["psg_scenegraph_rel_n500"] = {
    "input_json": "${HIFI_PIPELINE_WORKSPACE}/scenegraph_relation_minibench_v1/psg_scenegraph_rel_n500/production_stage00_06/00_benchmark_manifest/hifi_input_raw_B.json",
    "image_directory": "/",
    "gpt_txt": "${HIFI_PIPELINE_WORKSPACE}/scenegraph_relation_minibench_v1/psg_scenegraph_rel_n500/production_stage00_06/00_text_hsg/final_text_hsg.jsonl",
    "glip_mask_dir": "${HIFI_PIPELINE_WORKSPACE}/scenegraph_relation_minibench_v1/psg_scenegraph_rel_n500/production_stage00_06/02_preprocessing/GLIP_with_SAM",
    "sam_mask_dir": "${HIFI_PIPELINE_WORKSPACE}/scenegraph_relation_minibench_v1/psg_scenegraph_rel_n500/production_stage00_06/02_preprocessing/SAM",
    "oneformer_mask_dir": "${HIFI_PIPELINE_WORKSPACE}/scenegraph_relation_minibench_v1/psg_scenegraph_rel_n500/production_stage00_06/02_preprocessing/OneFormer",
    "saliency_map_dir": "${HIFI_PIPELINE_WORKSPACE}/scenegraph_relation_minibench_v1/psg_scenegraph_rel_n500/production_stage00_06/02_preprocessing/Saliency",
    "glob_img_feat_dir": "${HIFI_PIPELINE_WORKSPACE}/scenegraph_relation_minibench_v1/psg_scenegraph_rel_n500/production_stage00_06/02_preprocessing/img_feats",
}



def _expand_dataset_config(value):
    """Expand portable dataset-root variables in the legacy registry."""
    data_root = os.environ.get("HIFI_DATA_ROOT", "datasets")
    external_data_root = os.environ.get("HIFI_EXTERNAL_DATA_ROOT", data_root)
    output_root = os.environ.get("HIFI_OUTPUT_ROOT", "outputs")
    defaults = {
        "HIFI_DATA_ROOT": data_root,
        "HIFI_EXTERNAL_DATA_ROOT": external_data_root,
        "HIFI_LEGACY_WORK_ROOT": os.path.join(output_root, "legacy_workspace"),
        "HIFI_LEGACY_DATA_ROOT": external_data_root,
        "HIFI_LEGACY_HSG_ROOT": os.path.join(output_root, "legacy_hsg"),
        "HIFI_PIPELINE_WORKSPACE": os.path.join(output_root, "pipeline_workspace"),
        "ORIGINAL_HIFI_ROOT": os.environ.get("HIFI_RUNTIME_ROOT", "src/hifi_runtime"),
        "MODIFIED_LAVIS_ROOT": "third_party/lavis_patch",
        "LAVIS_OUTPUT_ROOT": os.path.join(output_root, "lavis_output"),
    }
    for name, default in defaults.items():
        os.environ.setdefault(name, default)

    if isinstance(value, dict):
        return {key: _expand_dataset_config(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_expand_dataset_config(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_expand_dataset_config(item) for item in value)
    if isinstance(value, str):
        return os.path.expandvars(value)
    return value


dataset_config = _expand_dataset_config(dataset_config)

def annot_loader(dataset):
    if dataset == 'pascal50s':
        images, candidates, refs, human_scores, categories= pascal50s_annot_loader()
        return images, candidates, refs, human_scores, None, categories
    elif dataset == 'flickr8k_exp':
        images, candidates, refs, human_scores, human_scores_list = flickr8k_exp_annot_loader(dataset_config['flickr8k_exp']['input_json'], dataset_config['flickr8k_exp']['image_directory'])
        return images, candidates, refs, human_scores, human_scores_list, None
    elif dataset == 'thumb':
        images, candidates, refs, human_scores = thumb_annot_loader(dataset_config[dataset]['input_json'], dataset_config[dataset]['image_directory'])
        return images, candidates, refs, human_scores, None, None
    elif 'locnar' in dataset:
        images, candidates, refs, human_scores = locnar_dataset_annot_loader(dataset_config[dataset]['input_json'], dataset_config[dataset]['image_directory'])
        return images, candidates, refs, human_scores, None, None
    else:
        images, candidates, refs, human_scores = caption_dataset_annot_loader(dataset_config[dataset]['input_json'], dataset_config[dataset]['image_directory'])
        return images, candidates, refs, human_scores, None, None


def pascal50s_annot_loader():
    Pascal50s_Dataset = Pascal50sDataset()
    images = []
    candidates = []
    categories = []
    human_labels = []
    human_scores = [] # double human_label, consistent with other datasets
    refs = []
    for i in tqdm(range(len(Pascal50s_Dataset))):
        img_path, a, b, references, category, label = Pascal50s_Dataset[i]
        images.append(img_path)
        images.append(img_path)
        candidates.append(a)
        candidates.append(b)
        refs.append([' '.join(x.split()) for x in references])
        refs.append([' '.join(x.split()) for x in references])
        categories.append(int(category))
        categories.append(int(category))
        #human_labels.append(label)
        human_scores.append(label)
        human_scores.append(label)
    print("human_labels", len(human_labels))
    print("candidates", len(candidates))
    return images, candidates, refs, human_scores, categories


def flickr8k_exp_annot_loader(input_json, image_directory):
    data = {}
    with open(input_json, 'r') as f:
        data.update(json.load(f))
    print('Loaded {} images'.format(len(data)))

    images = []
    refs = []
    candidates = []
    human_scores = []
    for k, v in list(data.items()):
        if v['image_path'] == 'dfb4dded9ea53d8d.jpg':
            continue
        for human_judgement in v['human_judgement']:
            if np.isnan(human_judgement['rating']):
                print('NaN')
                continue
            images.append(os.path.join(image_directory, v['image_path']))
            refs.append([' '.join(gt.split()) for gt in v['ground_truth']])
            candidates.append(' '.join(human_judgement['caption'].split()))

            human_scores.append(human_judgement['rating'])

    print("human_scores", len(human_scores))
    print("candidates", len(candidates))

    new_images = []
    new_refs = []
    new_candidates = []
    new_human_scores = []
    human_scores_list = []
    for m in range(int(len(human_scores)/3)):
        if candidates[m*3]==candidates[m*3+1]==candidates[m*3+2] and refs[m*3]==refs[m*3+1]==refs[m*3+2]:
            pass
        else:
            print(m, 'Error!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!')
        new_images.append(images[m*3])
        new_refs.append(refs[m*3])
        new_candidates.append(candidates[m*3])
        new_human_scores.append((human_scores[m*3]+human_scores[m*3+1]+human_scores[m*3+2])/3)
        human_scores_list.append([human_scores[m*3], human_scores[m*3+1], human_scores[m*3+2]])

    images = new_images
    refs = new_refs
    candidates = new_candidates
    old_human_scores = human_scores
    human_scores = new_human_scores

    print("After merge:")
    print("human_scores", len(human_scores))
    print("candidates", len(candidates))
    print("refs", len(refs))
    return images, candidates, refs, human_scores, human_scores_list


def thumb_annot_loader(input_json, image_directory):
    data = {}
    with open(input_json, 'r') as f:
        data.update(json.load(f))
    print('Loaded {} images'.format(len(data)))

    images = []
    refs = []
    candidates = []
    human_scores = []
    for k, v in list(data.items()):
        for human_judgement in v['human_judgement']:
            images.append(os.path.join(image_directory, v['image_path']))
            refs.append([' '.join(gt.split()) for gt in v['ground_truth']])
            candidates.append(' '.join(human_judgement['caption'].split()))
            human_scores.append(human_judgement['rating'])

    print("human_scores", len(human_scores))
    print("candidates", len(candidates))
    return images, candidates, refs, human_scores


def caption_dataset_annot_loader(input_json, image_directory):
    with open(input_json, 'r') as f:
        loaded = json.load(f)

    images = []
    refs = []
    candidates = []
    human_scores = []

    # ARO / custom benchmark format:
    # list of rows, each row already represents one image-caption candidate.
    if isinstance(loaded, list):
        print('Loaded {} list-style caption rows'.format(len(loaded)))
        for row in loaded:
            img = row.get('image_path') or row.get('image') or row.get('img_path') or row.get('filename')
            cand = row.get('candidate') or row.get('caption') or row.get('text') or row.get('sentence')
            if img is None or cand is None:
                raise KeyError(f"List-style row must contain image_path/image and candidate/caption keys. Got keys={list(row.keys())}")

            img = str(img)
            if not os.path.isabs(img):
                img = os.path.join(image_directory, img)

            ref = row.get('refs') or row.get('references') or row.get('ground_truth') or []
            if isinstance(ref, str):
                ref = [ref]
            if not ref:
                ref = [cand]

            score = row.get('human_score')
            if score is None:
                score = row.get('label')
            if score is None:
                score = row.get('score')
            if score is None:
                score = 0

            images.append(img)
            refs.append([' '.join(str(gt).split()) for gt in ref])
            candidates.append(' '.join(str(cand).split()))
            human_scores.append(score)

        print("human_scores", len(human_scores))
        print("candidates", len(candidates))
        return images, candidates, refs, human_scores

    # Original HiFi-Score dict format.
    data = {}
    data.update(loaded)
    print('Loaded {} images'.format(len(data)))

    for k, v in list(data.items()):
        if v['image_path'] == 'dfb4dded9ea53d8d.jpg':
            continue
        for human_judgement in v['human_judgement']:
            if np.isnan(human_judgement['rating']):
                print('NaN')
                continue
            images.append(os.path.join(image_directory, v['image_path']))
            refs.append([' '.join(gt.split()) for gt in v['ground_truth']])
            candidates.append(' '.join(human_judgement['caption'].split()))

            human_scores.append(human_judgement['rating'])

    print("human_scores", len(human_scores))
    print("candidates", len(candidates))
    return images, candidates, refs, human_scores


def locnar_dataset_annot_loader(input_json, image_directory):
    data = {}
    with open(input_json, 'r') as f:
        data.update(json.load(f))
    print('Loaded {} images'.format(len(data)))

    images = []
    refs = []
    candidates = []
    human_scores = []
    for k, v in list(data.items()):
        if v['image_path'] in ['dfb4dded9ea53d8d.jpg', 'eb54c9abbe04799e.jpg', 'd7f94c3dbd68a87e.jpg', '1698ab61bc5c955f.jpg', '67103d083d358b64.jpg']:
            continue
        for human_judgement in v['human_judgement']:
            if np.isnan(human_judgement['rating']):
                print('NaN')
                continue
            images.append(os.path.join(image_directory, v['image_path']))
            #refs.append([' '.join(gt.split()) for gt in v['ground_truth']])
            candidates.append(' '.join(human_judgement['caption'].split()))

            human_scores.append(human_judgement['rating'])

    print("human_scores", len(human_scores))
    print("candidates", len(candidates))
    return images, candidates, refs, human_scores


def gpt_loader(dataset):
    gpt_res = {}
    with open(dataset_config[dataset]['gpt_txt'], 'r', encoding='utf-8') as f:
        results = f.readlines()
    for one in results:
        gpt_res.update(json.loads(one))
    print('GPT file {} loaded'.format(dataset_config[dataset]['gpt_txt']))
    return gpt_res

# --- AUTO OPENIMAGES VLM CF V2 POSNEG START ---
dataset_config.update({
  "openimages_vlm_cf_v2_pos216": {
    "input_json": "${HIFI_LEGACY_WORK_ROOT}/Open_Image/openimages_relations_450/final_files/hifi_eval_pos_neg_v2/openimages_vlm_cf_v2_pos216/openimages_vlm_cf_v2_pos216.json",
    "image_directory": "${HIFI_DATA_ROOT}/openimages_v7/images",
    "gpt_txt": "${HIFI_LEGACY_WORK_ROOT}/Open_Image/openimages_relations_450/final_files/hifi_eval_pos_neg_v2/openimages_vlm_cf_v2_pos216/openimages_vlm_cf_v2_pos216_hsg.jsonl",
    "glip_mask_dir": "${HIFI_LEGACY_WORK_ROOT}/Open_Image/openimages_relations_450/final_files/hifi_eval_pos_neg_v2/openimages_vlm_cf_v2_pos216/GLIP_with_SAM",
    "sam_mask_dir": "${HIFI_LEGACY_WORK_ROOT}/Open_Image/openimages_relations_450/final_files/hifi_eval_pos_neg_v2/openimages_vlm_cf_v2_pos216/SAM",
    "oneformer_mask_dir": "${HIFI_LEGACY_WORK_ROOT}/Open_Image/openimages_relations_450/final_files/hifi_eval_pos_neg_v2/openimages_vlm_cf_v2_pos216/OneFormer",
    "saliency_map_dir": "${HIFI_LEGACY_WORK_ROOT}/Open_Image/openimages_relations_450/final_files/hifi_eval_pos_neg_v2/openimages_vlm_cf_v2_pos216/Saliency",
    "glob_img_feat_dir": "${HIFI_LEGACY_WORK_ROOT}/Open_Image/openimages_relations_450/final_files/hifi_eval_pos_neg_v2/openimages_vlm_cf_v2_pos216/img_feats"
  },
  "openimages_vlm_cf_v2_neg216": {
    "input_json": "${HIFI_LEGACY_WORK_ROOT}/Open_Image/openimages_relations_450/final_files/hifi_eval_pos_neg_v2/openimages_vlm_cf_v2_neg216/openimages_vlm_cf_v2_neg216.json",
    "image_directory": "${HIFI_DATA_ROOT}/openimages_v7/images",
    "gpt_txt": "${HIFI_LEGACY_WORK_ROOT}/Open_Image/openimages_relations_450/final_files/hifi_eval_pos_neg_v2/openimages_vlm_cf_v2_neg216/openimages_vlm_cf_v2_neg216_hsg.jsonl",
    "glip_mask_dir": "${HIFI_LEGACY_WORK_ROOT}/Open_Image/openimages_relations_450/final_files/hifi_eval_pos_neg_v2/openimages_vlm_cf_v2_neg216/GLIP_with_SAM",
    "sam_mask_dir": "${HIFI_LEGACY_WORK_ROOT}/Open_Image/openimages_relations_450/final_files/hifi_eval_pos_neg_v2/openimages_vlm_cf_v2_neg216/SAM",
    "oneformer_mask_dir": "${HIFI_LEGACY_WORK_ROOT}/Open_Image/openimages_relations_450/final_files/hifi_eval_pos_neg_v2/openimages_vlm_cf_v2_neg216/OneFormer",
    "saliency_map_dir": "${HIFI_LEGACY_WORK_ROOT}/Open_Image/openimages_relations_450/final_files/hifi_eval_pos_neg_v2/openimages_vlm_cf_v2_neg216/Saliency",
    "glob_img_feat_dir": "${HIFI_LEGACY_WORK_ROOT}/Open_Image/openimages_relations_450/final_files/hifi_eval_pos_neg_v2/openimages_vlm_cf_v2_neg216/img_feats"
  }
})
# --- AUTO OPENIMAGES VLM CF V2 POSNEG END ---


# ---------------------------------------------------------------------
# ARO VG-Relation smoke benchmark
# Added for real relation-aware HiFi evaluation.
# Uses full original images for SAM/OneFormer/GLIP and real ARO captions.
# Pairwise labels are stored in the input JSON, but final relation_family
# should come from relcf_50 LLM extraction, not from this metadata.
# ---------------------------------------------------------------------
if "aro_vg_relation_smoke" not in dataset_config:
    dataset_config.update({
        "aro_vg_relation_smoke": {
            "input_json": "${HIFI_LEGACY_WORK_ROOT}/relation_benchmarks/aro_vg_relation_hifi_v1/source/aro_vg_relation_rows_smoke.json",
            "image_directory": "${HIFI_LEGACY_WORK_ROOT}/relation_benchmarks/aro_data/images",
            "gpt_txt": "${HIFI_LEGACY_WORK_ROOT}/relation_benchmarks/aro_vg_relation_hifi_v1/source/aro_vg_relation_hsg_smoke.jsonl",
            "glip_mask_dir": "${HIFI_LEGACY_WORK_ROOT}/relation_benchmarks/aro_vg_relation_hifi_v1/GLIP_with_SAM",
            "sam_mask_dir": "${HIFI_LEGACY_WORK_ROOT}/relation_benchmarks/aro_vg_relation_hifi_v1/SAM",
            "oneformer_mask_dir": "${HIFI_LEGACY_WORK_ROOT}/relation_benchmarks/aro_vg_relation_hifi_v1/OneFormer",
            "saliency_map_dir": "${HIFI_LEGACY_WORK_ROOT}/relation_benchmarks/aro_vg_relation_hifi_v1/Saliency",
            "glob_img_feat_dir": "${HIFI_LEGACY_WORK_ROOT}/relation_benchmarks/aro_vg_relation_hifi_v1/img_feats"
        }
    })

# --- ARO_VG_RELATION_FULL_AUTOREGISTER_V1 ---
# Auto-added by full ARO overnight launcher.
try:
    import copy as _aro_copy
    if "aro_vg_relation_smoke" in dataset_config:
        dataset_config["aro_vg_relation_full"] = _aro_copy.deepcopy(dataset_config["aro_vg_relation_smoke"])
        dataset_config["aro_vg_relation_full"]["input_json"] = "${HIFI_LEGACY_WORK_ROOT}/relation_benchmarks/aro_vg_relation_hifi_v1/source/aro_vg_relation_rows_full.json"
        dataset_config["aro_vg_relation_full"]["image_directory"] = "${HIFI_LEGACY_WORK_ROOT}/relation_benchmarks/aro_data/images"
        dataset_config["aro_vg_relation_full"]["gpt_txt"] = "${HIFI_LEGACY_WORK_ROOT}/relation_benchmarks/aro_vg_relation_hifi_v1/source/aro_vg_relation_hsg_full.jsonl"
        dataset_config["aro_vg_relation_full"]["glip_mask_dir"] = "${HIFI_LEGACY_WORK_ROOT}/relation_benchmarks/aro_vg_relation_hifi_v1/GLIP_with_SAM"
        dataset_config["aro_vg_relation_full"]["sam_mask_dir"] = "${HIFI_LEGACY_WORK_ROOT}/relation_benchmarks/aro_vg_relation_hifi_v1/SAM"
        dataset_config["aro_vg_relation_full"]["oneformer_dir"] = "${HIFI_LEGACY_WORK_ROOT}/relation_benchmarks/aro_vg_relation_hifi_v1/OneFormer"
        dataset_config["aro_vg_relation_full"]["saliency_dir"] = "${HIFI_LEGACY_WORK_ROOT}/relation_benchmarks/aro_vg_relation_hifi_v1/Saliency"
        dataset_config["aro_vg_relation_full"]["glob_img_feat_dir"] = "${HIFI_LEGACY_WORK_ROOT}/relation_benchmarks/aro_vg_relation_hifi_v1/img_feats"
        dataset_config["aro_vg_relation_full"]["depth_dir"] = "${HIFI_LEGACY_WORK_ROOT}/relation_benchmarks/aro_vg_relation_hifi_v1/depth"
    else:
        print("[ARO full warning] aro_vg_relation_smoke not found in dataset_config; cannot clone config.")
except Exception as _e:
    print("[ARO full warning] failed to register aro_vg_relation_full:", _e)
# --- END ARO_VG_RELATION_FULL_AUTOREGISTER_V1 ---


# ===== BEGIN AUTO SUGARCREPE REPLACE_REL DATASET =====
dataset_config["sugarcrepe_replace_rel"] = {
    "input_json": "${HIFI_DATA_ROOT}/sugarcrepe_replace_rel/n50/annotations/sugarcrepe_replace_rel_hifi_input.json",
    "image_directory": "${HIFI_DATA_ROOT}/sugarcrepe_replace_rel/n50",
    "gpt_txt": "${HIFI_PIPELINE_WORKSPACE}/sugarcrepe_replace_rel/production_stage00_06/00_text_hsg/sugarcrepe_replace_rel_hsg_by_gpt.txt",
    "glip_mask_dir": "${HIFI_PIPELINE_WORKSPACE}/sugarcrepe_replace_rel/production_stage00_06/02_preprocessing/GLIP_with_SAM",
    "sam_mask_dir": "${HIFI_PIPELINE_WORKSPACE}/sugarcrepe_replace_rel/production_stage00_06/02_preprocessing/SAM",
    "oneformer_mask_dir": "${HIFI_PIPELINE_WORKSPACE}/sugarcrepe_replace_rel/production_stage00_06/02_preprocessing/OneFormer",
    "saliency_map_dir": "${HIFI_PIPELINE_WORKSPACE}/sugarcrepe_replace_rel/production_stage00_06/02_preprocessing/saliency",
    "glob_img_feat_dir": "${HIFI_PIPELINE_WORKSPACE}/sugarcrepe_replace_rel/production_stage00_06/02_preprocessing/img_feats"
}

def sugarcrepe_replace_rel_annot_loader(input_json, image_directory):
    data = {}
    with open(input_json, "r", encoding="utf-8") as f:
        data.update(json.load(f))

    print("Loaded {} SugarCrepe replace_rel pairs".format(len(data)))

    images = []
    refs = []
    candidates = []
    human_scores = []
    pair_metadata = []

    def sort_key(x):
        try:
            return int(x)
        except Exception:
            return x

    for k in sorted(data.keys(), key=sort_key):
        v = data[k]
        img_path = v["image_path"]
        if not os.path.isabs(img_path):
            img_path = os.path.join(image_directory, img_path)

        gt = [" ".join(x.split()) for x in v.get("ground_truth", [])]
        if not gt:
            gt = [" ".join(v["human_judgement"][0]["caption"].split())]

        for j, human_judgement in enumerate(v["human_judgement"]):
            images.append(img_path)
            refs.append(gt)
            candidates.append(" ".join(human_judgement["caption"].split()))
            human_scores.append(float(human_judgement["rating"]))
            pair_metadata.append({
                "pair_id": k,
                "pair_position": int(human_judgement.get("pair_position", j)),
                "label": human_judgement.get("label", ""),
                "sugarcrepe": v.get("sugarcrepe", {})
            })

    print("human_scores", len(human_scores))
    print("candidates", len(candidates))
    print("pairs", len(data))
    return images, candidates, refs, human_scores, pair_metadata


_hifi_original_annot_loader_before_sugarcrepe = annot_loader

# ============================================================
# Scenegraph raw-B lock datasets
# Added in run-local copy only.
# ============================================================
dataset_config["vrd_scenegraph_rel_n500"] = {
    "input_json": "${HIFI_PIPELINE_WORKSPACE}/scenegraph_relation_minibench_v1/vrd_scenegraph_rel_n500/production_stage00_06/00_benchmark_manifest/hifi_input_raw_B.json",
    "image_directory": "/",
    "gpt_txt": "${HIFI_PIPELINE_WORKSPACE}/scenegraph_relation_minibench_v1/vrd_scenegraph_rel_n500/production_stage00_06/00_text_hsg/final_text_hsg.jsonl",
    "glip_mask_dir": "${HIFI_PIPELINE_WORKSPACE}/scenegraph_relation_minibench_v1/vrd_scenegraph_rel_n500/production_stage00_06/02_preprocessing/GLIP_with_SAM",
    "sam_mask_dir": "${HIFI_PIPELINE_WORKSPACE}/scenegraph_relation_minibench_v1/vrd_scenegraph_rel_n500/production_stage00_06/02_preprocessing/SAM",
    "oneformer_mask_dir": "${HIFI_PIPELINE_WORKSPACE}/scenegraph_relation_minibench_v1/vrd_scenegraph_rel_n500/production_stage00_06/02_preprocessing/OneFormer",
    "saliency_map_dir": "${HIFI_PIPELINE_WORKSPACE}/scenegraph_relation_minibench_v1/vrd_scenegraph_rel_n500/production_stage00_06/02_preprocessing/Saliency",
    "glob_img_feat_dir": "${HIFI_PIPELINE_WORKSPACE}/scenegraph_relation_minibench_v1/vrd_scenegraph_rel_n500/production_stage00_06/02_preprocessing/img_feats",
}

dataset_config["psg_scenegraph_rel_n500"] = {
    "input_json": "${HIFI_PIPELINE_WORKSPACE}/scenegraph_relation_minibench_v1/psg_scenegraph_rel_n500/production_stage00_06/00_benchmark_manifest/hifi_input_raw_B.json",
    "image_directory": "/",
    "gpt_txt": "${HIFI_PIPELINE_WORKSPACE}/scenegraph_relation_minibench_v1/psg_scenegraph_rel_n500/production_stage00_06/00_text_hsg/final_text_hsg.jsonl",
    "glip_mask_dir": "${HIFI_PIPELINE_WORKSPACE}/scenegraph_relation_minibench_v1/psg_scenegraph_rel_n500/production_stage00_06/02_preprocessing/GLIP_with_SAM",
    "sam_mask_dir": "${HIFI_PIPELINE_WORKSPACE}/scenegraph_relation_minibench_v1/psg_scenegraph_rel_n500/production_stage00_06/02_preprocessing/SAM",
    "oneformer_mask_dir": "${HIFI_PIPELINE_WORKSPACE}/scenegraph_relation_minibench_v1/psg_scenegraph_rel_n500/production_stage00_06/02_preprocessing/OneFormer",
    "saliency_map_dir": "${HIFI_PIPELINE_WORKSPACE}/scenegraph_relation_minibench_v1/psg_scenegraph_rel_n500/production_stage00_06/02_preprocessing/Saliency",
    "glob_img_feat_dir": "${HIFI_PIPELINE_WORKSPACE}/scenegraph_relation_minibench_v1/psg_scenegraph_rel_n500/production_stage00_06/02_preprocessing/img_feats",
}

def annot_loader(dataset):
    if dataset == "sugarcrepe_replace_rel":
        images, candidates, refs, human_scores, pair_metadata = sugarcrepe_replace_rel_annot_loader(
            dataset_config[dataset]["input_json"],
            dataset_config[dataset]["image_directory"]
        )
        return images, candidates, refs, human_scores, pair_metadata, None
    return _hifi_original_annot_loader_before_sugarcrepe(dataset)
# ===== END AUTO SUGARCREPE REPLACE_REL DATASET =====

