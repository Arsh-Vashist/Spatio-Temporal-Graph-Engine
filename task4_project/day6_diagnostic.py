"""
day6_diagnostic.py
---------------------
Diagnostic for the suspicious "exactly 0.000 for all 30 concepts" result.
Saves ONE full-frame heatmap with the REAL bbox drawn on top, so we can
SEE what's actually happening instead of guessing from a single number.

Two possible honest outcomes when you look at the saved image:
  (a) The heatmap is concentrated somewhere CLEARLY WRONG (e.g. on the
      person's face, the whiteboard frame, empty background) -- this
      would confirm a genuine, real finding: the classifier, having only
      ever been trained on tight crops, cannot localize within a full
      scene. Not a bug -- an honest, explainable limitation to report.
  (b) The heatmap looks essentially BLANK, UNIFORM, or clearly broken
      (e.g. a solid block, or concentrated in a fixed corner regardless
      of content) -- this would point to a real bug in gradient
      computation on out-of-distribution full-frame input, worth
      debugging further before drawing any conclusion from the numbers.
"""

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from graph_api import GraphIntegrationAPI
from crop_utils import build_image_path
from real_explainability import load_real_model, preprocess_image, generate_gradcam
from PIL import Image

IMAGES_ROOT = "D:\\Internship IITM\\Task 4\\Matched_Frames"  # <-- SAME as Day 5/6
DATABASE = "realdata"
CONCEPT = "M"  # change to inspect a different concept


def main():
    api = GraphIntegrationAPI(uri="neo4j://127.0.0.1:7687", user="neo4j",
                               password="77777777", database=DATABASE)
    api.verify_connection()

    model, classes = load_real_model("real_classifier.pth", "real_classifier_classes.txt")

    audio_id = api.get_best_audio_id_for_concept(CONCEPT)
    patch = api.retrieve_visual_patch_probabilistic(audio_id) or api.retrieve_visual_patch(audio_id)

    video = patch["video"]
    frame_name = patch["frame_name"]
    bbox_x, bbox_y = patch["bbox_x"], patch["bbox_y"]
    length, width = patch["length"], patch["width"]

    image_path = build_image_path(IMAGES_ROOT, video, frame_name)
    full_image = Image.open(image_path).convert("RGB")
    orig_w, orig_h = full_image.size

    image_tensor = preprocess_image(full_image)
    true_class_idx = classes.index(CONCEPT)
    heatmap, predicted_idx = generate_gradcam(model, image_tensor, target_class=true_class_idx)

    print(f"Concept: {CONCEPT}")
    print(f"Frame: {video}/{frame_name}, original size {orig_w}x{orig_h}")
    print(f"Heatmap min/max (before normalization inside generate_gradcam): "
          f"min={heatmap.min():.4f}, max={heatmap.max():.4f}")
    print(f"Model's own top prediction on this full frame: {classes[predicted_idx]} "
          f"(irrelevant to the heatmap itself, which was forced to explain '{CONCEPT}')")

    scale_x = 224 / orig_w
    scale_y = 224 / orig_h
    scaled_bbox_x = bbox_x * scale_x
    scaled_bbox_y = bbox_y * scale_y
    scaled_w = length * scale_x
    scaled_h = width * scale_y

    display_image = full_image.resize((224, 224))

    fig, axes = plt.subplots(1, 2, figsize=(12, 6))

    axes[0].imshow(display_image)
    rect = patches.Rectangle((scaled_bbox_x, scaled_bbox_y), scaled_w, scaled_h,
                              linewidth=2, edgecolor="lime", facecolor="none")
    axes[0].add_patch(rect)
    axes[0].set_title(f"Full frame (resized to 224x224)\nGreen box = real bbox for '{CONCEPT}'")
    axes[0].axis("off")

    axes[1].imshow(display_image)
    axes[1].imshow(heatmap, cmap="jet", alpha=0.6)
    rect2 = patches.Rectangle((scaled_bbox_x, scaled_bbox_y), scaled_w, scaled_h,
                               linewidth=2, edgecolor="lime", facecolor="none")
    axes[1].add_patch(rect2)
    axes[1].set_title(f"Grad-CAM heatmap (forced to explain '{CONCEPT}')\nGreen box = where it SHOULD focus")
    axes[1].axis("off")

    plt.tight_layout()
    plt.savefig("day6_diagnostic.png", dpi=150)
    print("\nSaved day6_diagnostic.png -- open it and look at the RIGHT panel:")
    print("does the heat concentrate ANYWHERE specific, or does it look blank/uniform/broken?")

    api.close()


if __name__ == "__main__":
    main()