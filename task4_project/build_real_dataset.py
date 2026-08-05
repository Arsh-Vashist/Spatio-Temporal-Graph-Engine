"""
build_real_dataset.py
------------------------
Day 2 (Part 4): builds the full (image, label) dataset from all 12 real
JSON files + Task 2's images, ready for Day 3's transfer-learning training.

Handles the duplicate frame_id case explicitly (3 frame_ids appear twice in
the JSON with different confidence scores, per your own math check) --
these must NOT become two separate training images, since they're the same
physical frame. This script deduplicates by (video, frame_id), keeping one
entry, and explicitly WARNS if two duplicate records ever disagree on the
label (which would indicate a genuine data problem worth investigating, not
just a re-scored confidence).

Output: a folder structure ready for torchvision's ImageFolder --
  real_dataset/
    M/
      ALPHA_001_74.jpg
      ALPHA_001_184.jpg
    S/
      ALPHA_001_92.jpg
      ...

Usage:
  python build_real_dataset.py <images_root> <jsons_folder> <output_folder>
"""

import os
import sys
import json
import glob
from collections import defaultdict
from crop_utils import load_and_crop


def deduplicate_records(all_records):
    """
    Groups records by (video, frame_id) -- the true unique-image key.
    If duplicates disagree on label, that's flagged loudly (a real data
    question worth asking Task 2), not silently resolved.
    """
    by_key = {}
    label_conflicts = []

    for r in all_records:
        key = (r["video"], r["frame_number"])
        if key in by_key:
            existing_label = by_key[key]["label"]
            if existing_label != r["label"]:
                label_conflicts.append((key, existing_label, r["label"]))
            # keep the first one seen either way; conflicts are reported separately
            continue
        by_key[key] = r

    if label_conflicts:
        print(f"\n*** WARNING: {len(label_conflicts)} duplicate frame(s) have "
              f"DIFFERENT labels across their duplicate entries -- worth asking Task 2 about: ***")
        for key, l1, l2 in label_conflicts:
            print(f"    {key}: '{l1}' vs '{l2}'")

    return list(by_key.values())


def build_dataset(images_root, jsons_folder, output_folder):
    json_files = sorted(glob.glob(os.path.join(jsons_folder, "*.json")))
    print(f"Found {len(json_files)} JSON files.")

    all_records = []
    for jf in json_files:
        with open(jf) as f:
            all_records.extend(json.load(f))
    print(f"Total records across all files (before dedup): {len(all_records)}")

    unique_records = deduplicate_records(all_records)
    print(f"Total UNIQUE (video, frame_id) images (after dedup): {len(unique_records)}")

    class_counts = defaultdict(int)
    saved, skipped = 0, 0

    for r in unique_records:
        label = r["label"]
        video = r["video"]
        frame_id = r["frame_number"]
        frame_name = r["frame_name"]
        bbox = r["bbox"]

        label_dir = os.path.join(output_folder, label)
        os.makedirs(label_dir, exist_ok=True)
        out_path = os.path.join(label_dir, f"{video}_{frame_id}.jpg")

        try:
            cropped = load_and_crop(images_root, video, frame_name, bbox)
            cropped.save(out_path)
            class_counts[label] += 1
            saved += 1
        except (FileNotFoundError, ValueError) as e:
            print(f"  SKIPPED {video}/{frame_name}: {e}")
            skipped += 1

    print(f"\n=== SUMMARY ===")
    print(f"Saved: {saved}, Skipped (errors): {skipped}")
    print(f"\nClass distribution ({len(class_counts)} unique classes):")
    for label, count in sorted(class_counts.items(), key=lambda x: -x[1]):
        flag = "  <-- only 1 example!" if count == 1 else ""
        print(f"  {label}: {count}{flag}")

    single_example_classes = [l for l, c in class_counts.items() if c == 1]
    if single_example_classes:
        print(f"\n*** {len(single_example_classes)} class(es) have only ONE example: "
              f"{single_example_classes} ***")
        print("These cannot be meaningfully split into train/test -- worth discussing")
        print("whether to exclude them, request more data, or accept them as train-only.")

    return class_counts


if __name__ == "__main__":
    if len(sys.argv) != 4:
        print("Usage: python build_real_dataset.py <images_root> <jsons_folder> <output_folder>")
        sys.exit(1)
    build_dataset(sys.argv[1], sys.argv[2], sys.argv[3])