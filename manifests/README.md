# Dataset manifests

Datasets and row-level copyrighted/restricted annotations are not redistributed
in this repository. This directory records the manifest contracts needed to
reconstruct the evaluated subsets when the source datasets are available.

## Required provenance fields

Every released or locally generated manifest should include:

- a stable local `pair_id` or `row_id`;
- the official source dataset and source index;
- image identifier or a path relative to a configured dataset root;
- caption text or references to the source annotation;
- split/subset name;
- generation/filtering rule version;
- checksum of the source annotation file when permitted.

For relation-pair benchmarks, include subject, object, correct relation, wrong
relation, correct caption, and wrong caption. SugarCrepe membership must enforce
identical subject and object with only the relation changed.

The JSON Schemas in `manifests/schemas/` validate structure only. They do not
supply or authorize redistribution of dataset content.
