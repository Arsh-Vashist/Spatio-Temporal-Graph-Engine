"""
explain_real_concept.py
--------------------------
Day 5 (Part 4): the FULL real bridge -- replaces the MNIST stand-in logic
from explain_prediction.py entirely. For a given concept:
  1. Query Task 4's graph for its best-attended visual patch (real video,
     frame_id, frame_name, bbox position -- all real now, not mock).
  2. Load and crop the ACTUAL real image using that data.
  3. Run the REAL fine-tuned classifier (Day 3) and both Grad-CAM and CAM
     (Day 4) on it.
  4. Overlay heatmap + real bounding box + trajectory, all genuinely from
     the same real data source for the first time.

Requires: real_classifier.pth + real_classifier_classes.txt (Day 3),
crop_utils.py (Day 1), real_explainability.py (Day 4), and your real
images root folder.
"""

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from graph_api import GraphIntegrationAPI
from crop_utils import load_and_crop
from real_explainability import load_real_model, preprocess_image, generate_gradcam, generate_cam

IMAGES_ROOT = "D:\Internship IITM\Task 4\Matched_Frames"  # <-- UPDATE THIS to your actual images folder
DATABASE = "realdata"


def explain_real_concept(api, model, classes, concept):
    print(f"\n=== Explaining concept '{concept}' (real data) ===")

    audio_id = api.get_best_audio_id_for_concept(concept)
    if not audio_id:
        print(f"  [{concept}] skipped -- not found in graph.")
        return None

    patch = api.retrieve_visual_patch_probabilistic(audio_id)
    if not patch:
        patch = api.retrieve_visual_patch(audio_id)
    if not patch:
        print(f"  [{concept}] skipped -- no attended patch found.")
        return None

    action = api.retrieve_action_for_concept(concept)

    video = patch.get("video")
    frame_name = patch.get("frame_name")
    bbox_x, bbox_y = patch.get("bbox_x"), patch.get("bbox_y")
    length, width = patch.get("length"), patch.get("width")

    if not video or not frame_name or bbox_x is None or bbox_y is None:
        print(f"  [{concept}] skipped -- missing real image metadata "
              f"(video={video}, frame_name={frame_name}, bbox_x={bbox_x}, bbox_y={bbox_y}). "
              f"This patch may have been ingested before the Day 5 fields were added -- "
              f"re-ingest this concept's data with the current graph_api.py.")
        return None

    bbox = [bbox_x, bbox_y, bbox_x + length, bbox_y + width]

    try:
        cropped_image = load_and_crop(IMAGES_ROOT, video, frame_name, bbox)
    except FileNotFoundError as e:
        print(f"  [{concept}] skipped -- image file not found: {e}")
        return None

    image_tensor = preprocess_image(cropped_image)
    gradcam_heatmap, gradcam_pred_idx = generate_gradcam(model, image_tensor)
    cam_heatmap, cam_pred_idx = generate_cam(model, image_tensor)
    gradcam_pred = classes[gradcam_pred_idx]
    cam_pred = classes[cam_pred_idx]

    print(f"  Real image: {video}/{frame_name}, bbox={bbox}")
    print(f"  Grad-CAM predicted: {gradcam_pred}, CAM predicted: {cam_pred}")
    print(f"  (Ground truth concept: {concept})")

    display_image = cropped_image.resize((224, 224))

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))

    axes[0].imshow(display_image)
    axes[0].set_title(f"Real cropped image\n(concept='{concept}')")
    axes[0].axis("off")

    axes[1].imshow(display_image)
    axes[1].imshow(cam_heatmap, cmap="jet", alpha=0.5)
    axes[1].set_title(f"CAM (predicted={cam_pred})")
    axes[1].axis("off")

    axes[2].imshow(display_image)
    axes[2].imshow(gradcam_heatmap, cmap="jet", alpha=0.5)
    axes[2].set_title(f"Grad-CAM (predicted={gradcam_pred})")
    axes[2].axis("off")

    plt.tight_layout()
    out_path = f"explain_real_{concept}.png"
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  Saved {out_path}")

    return out_path


def main():
    api = GraphIntegrationAPI(uri="neo4j://127.0.0.1:7687", user="neo4j",
                               password="77777777", database=DATABASE)
    api.verify_connection()

    model, classes = load_real_model("real_classifier.pth", "real_classifier_classes.txt")

    test_concepts = ["M", "S", "A"]  # adjust to concepts you know exist
    results = []
    for concept in test_concepts:
        result = explain_real_concept(api, model, classes, concept)
        results.append((concept, "OK" if result else "SKIPPED"))

    print("\n=== SUMMARY ===")
    for concept, status in results:
        print(f"  {concept}: {status}")

    api.close()


if __name__ == "__main__":
    main()