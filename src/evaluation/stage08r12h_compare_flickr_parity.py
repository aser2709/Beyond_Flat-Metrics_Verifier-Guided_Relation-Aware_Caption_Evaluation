#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, math
from pathlib import Path

MARKER='stage08r12a_v5_relation_augmented_generator'

def parse():
    p=argparse.ArgumentParser()
    p.add_argument('--candidate-json', type=Path, required=True)
    p.add_argument('--frozen-json', type=Path, required=True)
    p.add_argument('--output-json', type=Path, required=True)
    p.add_argument('--itc-tolerance', type=float, default=1e-4)
    p.add_argument('--itm-tolerance', type=float, default=2e-5)
    p.add_argument('--saliency-tolerance', type=float, default=1e-12)
    return p.parse_args()

def load(p):
    o=json.load(p.open(encoding='utf-8'))
    return {str(k):v for k,v in (enumerate(o) if isinstance(o,list) else o.items())}

def node_map(row):
    out={}
    for k,v in (row.get('id2info') or {}).items():
        if isinstance(v,dict) and v.get('source')==MARKER:
            out[str(v.get('candidate_uid',''))]=(int(k),v)
    return out

def score_for(row, seg_id, kind):
    pos=None
    for i,segs in enumerate(row.get('grounded_seg_idxs',[])):
        if seg_id in [int(x) for x in segs]:
            pos=i
            break
    if pos is None:
        raise RuntimeError(f'segment {seg_id} not found in grounded_seg_idxs')
    arr=row.get(f'{kind}_blip', row.get(kind))
    return float(arr[pos+1]), pos

def main():
    a=parse(); cand=load(a.candidate_json); frozen=load(a.frozen_json)
    diffs=[]; compared=0; failures=[]
    for key,row in cand.items():
        if key not in frozen:
            failures.append({'row':key,'reason':'missing_frozen_row'}); continue
        cm=node_map(row); fm=node_map(frozen[key])
        for uid,(cseg,cnode) in cm.items():
            if uid not in fm:
                failures.append({'row':key,'uid':uid,'reason':'missing_frozen_uid'}); continue
            fseg,fnode=fm[uid]
            citc,cpos=score_for(row,cseg,'itc'); fitc,fpos=score_for(frozen[key],fseg,'itc')
            citm,_=score_for(row,cseg,'itm'); fitm,_=score_for(frozen[key],fseg,'itm')
            csal=float(row.get('saliency_weights',[])[cseg]); fsal=float(frozen[key].get('saliency_weights',[])[fseg])
            rec={'row':key,'uid':uid,'candidate_seg':cseg,'frozen_seg':fseg,'candidate_pos':cpos,'frozen_pos':fpos,
                 'itc_abs_diff':abs(citc-fitc),'itm_abs_diff':abs(citm-fitm),'saliency_abs_diff':abs(csal-fsal)}
            diffs.append(rec); compared+=1
            exceeded=[]
            if rec['itc_abs_diff'] > a.itc_tolerance:
                exceeded.append('itc')
            if rec['itm_abs_diff'] > a.itm_tolerance:
                exceeded.append('itm')
            if rec['saliency_abs_diff'] > a.saliency_tolerance:
                exceeded.append('saliency')
            if exceeded:
                failures.append({**rec,'reason':'tolerance_exceeded','exceeded_components':exceeded})
    report={'compared_nodes':compared,'failures':len(failures),
            'itc_tolerance':a.itc_tolerance,
            'itm_tolerance':a.itm_tolerance,
            'saliency_tolerance':a.saliency_tolerance,
            'max_itc_abs_diff':max([x['itc_abs_diff'] for x in diffs],default=0.0),
            'max_itm_abs_diff':max([x['itm_abs_diff'] for x in diffs],default=0.0),
            'max_saliency_abs_diff':max([x['saliency_abs_diff'] for x in diffs],default=0.0),
            'failure_examples':failures[:50],'comparisons':diffs}
    a.output_json.parent.mkdir(parents=True,exist_ok=True)
    a.output_json.write_text(json.dumps(report,indent=2,sort_keys=True),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='comparisons'},indent=2,sort_keys=True))
    if compared==0 or failures:
        raise SystemExit(3)
    print('FLICKR_PARITY_STATUS=PASS')
if __name__=='__main__': main()
