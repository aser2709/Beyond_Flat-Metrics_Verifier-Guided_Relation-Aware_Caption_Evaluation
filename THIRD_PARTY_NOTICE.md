# Third-party components

This repository contains or depends on third-party software. Each component remains subject to its own upstream license, copyright notices, and any separately granted permissions.

## HiFi-Score

Parts of `src/hifi_runtime/`, `src/relation_scoring/`, and related pipeline stages contain source copied from or modified from HiFi-Score. The thesis author has obtained permission from the relevant HiFi-Score rights holder to include the modified HiFi-Score code in this public thesis repository. That permission applies according to the terms granted by the rights holder and does not automatically create a general open-source sublicense for third parties.

## Salesforce LAVIS / BLIP-2

Files under `third_party/lavis_patch/` are based on Salesforce LAVIS and include modifications for the VG-dense BLIP-2 integration used in the thesis. The upstream LAVIS source is licensed under the BSD 3-Clause License, Copyright (c) 2022 Salesforce, Inc. The upstream copyright notice, license conditions, and disclaimer must be preserved with redistributed source or binary forms.

## Other dependencies

The pipeline also depends on:

- Segment Anything (SAM)
- OneFormer
- GLIP
- Qwen3 / Qwen3-VL
- Detectron2
- PFAN
- DPT

These dependencies are not relicensed by this repository. Users must obtain them from their official sources and comply with their licenses and terms.

Model weights, datasets, generated masks, crops, features, raw model outputs, and result artifacts are not redistributed in this repository.
