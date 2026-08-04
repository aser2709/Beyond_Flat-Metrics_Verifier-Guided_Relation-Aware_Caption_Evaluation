#!/usr/bin/env python3
import json
import os
from pathlib import Path
from collections import Counter


class Pascal50sDataset:
    """
    Official Pascal-50S pairwise loader for HiFi-Score.

    Loads the official pair file below ``PASCAL50S_ROOT`` or
    ``HIFI_DATA_ROOT/pascal50s``.

    Returns tuples compatible with dataset.py:
      img_path, caption_a, caption_b, references, category, label

    label:
      0 -> caption_a should score higher
      1 -> caption_b should score higher

    category:
      1=HC, 2=HI, 3=HM, 4=MM
    """

    def __init__(
        self,
        root=None,
        images_dir=None,
        official_pairs_file=None,
        mode="official_pairs",
    ):
        if root is None:
            data_root = Path(os.environ.get("HIFI_DATA_ROOT", "datasets")).expanduser()
            root = os.environ.get("PASCAL50S_ROOT", str(data_root / "pascal50s"))
        self.root = Path(root).expanduser()
        self.images_dir = Path(images_dir) if images_dir else self.root / "images"
        self.official_pairs_file = (
            Path(official_pairs_file)
            if official_pairs_file
            else self.root / "annotations" / "pascal50s_official_pairs.json"
        )
        self.mode = mode

        if not self.images_dir.exists():
            raise FileNotFoundError(f"Images directory not found: {self.images_dir}")

        if not self.official_pairs_file.exists():
            raise FileNotFoundError(
                f"Official pairs file not found: {self.official_pairs_file}\n"
                f"Run convert_pascal50s_official_pairs.py first."
            )

        with open(self.official_pairs_file, "r", encoding="utf-8") as f:
            rows = json.load(f)

        self.samples = []
        missing_images = 0
        skipped_no_label = 0
        cat_counts = Counter()
        label_counts = Counter()

        for row in rows:
            image_id = row["image_id"]
            image_path = self.images_dir / image_id

            if not image_path.exists():
                missing_images += 1
                continue

            label = row.get("label")
            if label is None:
                skipped_no_label += 1
                continue

            caption_a = " ".join(str(row["caption_a"]).split())
            caption_b = " ".join(str(row["caption_b"]).split())
            references = [" ".join(str(x).split()) for x in row.get("references", [])]

            category_id = int(row["category_id"])

            self.samples.append((
                str(image_path),
                caption_a,
                caption_b,
                references,
                category_id,
                int(label),
            ))

            cat_counts[category_id] += 1
            label_counts[int(label)] += 1

        print(f"[Pascal50sDataset] official pairs file: {self.official_pairs_file}")
        print(f"[Pascal50sDataset] usable samples: {len(self.samples)}")
        print(f"[Pascal50sDataset] missing image files: {missing_images}")
        print(f"[Pascal50sDataset] skipped_no_label: {skipped_no_label}")
        print(f"[Pascal50sDataset] category counts: {cat_counts}")
        print(f"[Pascal50sDataset] label counts: {label_counts}")

        if not self.samples:
            raise RuntimeError("No usable Pascal50S samples were built.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]
