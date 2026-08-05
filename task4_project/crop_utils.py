"""
crop_utils.py
---------------
Day 1 (Part 4): loads a real video frame image and crops it to the
bounding box region from the JSON record. Task 2 confirmed images are the
FULL frame (not pre-cropped), organized per-video in folders matching the
JSON's "video" field, with "frame_name" matching the actual filename
exactly -- so building the correct path is straightforward.

This is intentionally a SMALL, isolated utility -- test it thoroughly on
a handful of real images before trusting it inside the full training
pipeline (Day 2-3).
"""

import os
from PIL import Image


def build_image_path(dataset_root, video, frame_name):
    """
    Builds the path to a real frame image, given Task 2's confirmed
    structure: dataset_root/video/frame_name
    e.g. dataset_root="D:/.../RealImages", video="ALPHA_001",
         frame_name="frame_000074.jpg"
    -> "D:/.../RealImages/ALPHA_001/frame_000074.jpg"
    """
    return os.path.join(dataset_root, video, frame_name)


def load_and_crop(dataset_root, video, frame_name, bbox):
    """
    Loads the full frame image and crops it to the bbox region.

    bbox: [x1, y1, x2, y2] -- same format as the real JSON records.
    Returns: a PIL Image, cropped to the bbox region.

    Raises FileNotFoundError with a clear message if the image is missing
    -- important now that we're dealing with real files that might not all
    be present, rather than an infinite mock generator.
    """
    path = build_image_path(dataset_root, video, frame_name)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Expected image not found: {path}\n"
            f"(video={video!r}, frame_name={frame_name!r} -- check folder structure matches "
            f"dataset_root/video/frame_name)"
        )

    image = Image.open(path).convert("RGB")
    x1, y1, x2, y2 = bbox

    # Defensive check: bbox coordinates should be within the image bounds.
    # Real data can have edge cases (bbox slightly outside frame due to
    # detection near an edge) -- clip rather than crash.
    img_w, img_h = image.size
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(img_w, x2), min(img_h, y2)

    if x2 <= x1 or y2 <= y1:
        raise ValueError(
            f"Invalid bbox after clipping for {path}: original={bbox}, "
            f"image size={image.size} -- bbox may be malformed."
        )

    cropped = image.crop((x1, y1, x2, y2))
    return cropped


def verify_sample_crops(dataset_root, json_records, num_samples=5, output_dir="crop_verification"):
    """
    Day 1 verification step: crops a handful of REAL records and saves
    both the original full frame AND the cropped result side by side, so
    you can visually confirm the crop actually contains the right thing
    before trusting this in the full training pipeline.
    """
    import matplotlib.pyplot as plt

    os.makedirs(output_dir, exist_ok=True)
    samples = json_records[:num_samples]

    for i, record in enumerate(samples):
        video = record["video"]
        frame_name = record["frame_name"]
        bbox = record["bbox"]
        label = record["label"]

        path = build_image_path(dataset_root, video, frame_name)
        full_image = Image.open(path).convert("RGB")
        cropped = load_and_crop(dataset_root, video, frame_name, bbox)

        fig, axes = plt.subplots(1, 2, figsize=(10, 5))
        axes[0].imshow(full_image)
        x1, y1, x2, y2 = bbox
        import matplotlib.patches as patches
        rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=2,
                                  edgecolor="lime", facecolor="none")
        axes[0].add_patch(rect)
        axes[0].set_title(f"Full frame: {video}/{frame_name}\n(green box = bbox)")
        axes[0].axis("off")

        axes[1].imshow(cropped)
        axes[1].set_title(f"Cropped result (label='{label}')")
        axes[1].axis("off")

        plt.tight_layout()
        out_path = os.path.join(output_dir, f"sample_{i}_{label}.png")
        plt.savefig(out_path, dpi=120)
        plt.close()
        print(f"Saved {out_path}")

    print(f"\nOpen the {num_samples} images in ./{output_dir}/ and check: "
          f"does the green box on the LEFT actually surround the letter/number/"
          f"color/shape, and does the crop on the RIGHT show just that region cleanly?")


if __name__ == "__main__":
    import sys
    import json

    if len(sys.argv) != 3:
        print("Usage: python crop_utils.py <dataset_root> <path_to_one_json_file>")
        print('Example: python crop_utils.py "D:/.../RealImages" "D:/.../ALPHA_001_localized.json"')
        sys.exit(1)

    dataset_root, json_path = sys.argv[1], sys.argv[2]
    with open(json_path) as f:
        records = json.load(f)

    verify_sample_crops(dataset_root, records, num_samples=5)