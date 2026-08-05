"""
day6_localization_check.py
-----------------------------
Day 6 (Part 4): the genuinely meaningful version of the heatmap/bbox
alignment check. Runs Grad-CAM on the FULL, UNCROPPED real frame (not the
pre-cropped patch explain_real_concept.py uses) -- using the TRUE label to
generate the heatmap (via target_class), not the model's own guess. This
tests "does the model's attention land near the real labeled region when
shown the whole messy scene" -- independent of whether its raw top-1
prediction on a cluttered full frame is reliable (it likely isn't; the
classifier was fine-tuned on cropped patches, not full scenes -- that's
fine, we're testing WHERE it looks for a KNOWN class, not WHAT it guesses).

This is the test that avoids the "trivially 100%" problem: since Grad-CAM
here sees the ENTIRE frame (whiteboard, person, background -- everything),
a heatmap concentrated near the real bbox is genuine evidence, not a
foregone conclusion the way it would be if we'd already cropped to the
bbox first.
"""

from graph_api import GraphIntegrationAPI
from crop_utils import build_image_path
from real_explainability import load_real_model, preprocess_image, generate_gradcam
from heatmap_bbox_overlap import compute_overlap
from PIL import Image

IMAGES_ROOT = "D:\Internship IITM\Task 4\Matched_Frames"  # <-- UPDATE THIS, same folder as Day 5
DATABASE = "realdata"


def check_localization(api, model, classes, concept):
    print(f"\n=== Localization check: '{concept}' ===")

    audio_id = api.get_best_audio_id_for_concept(concept)
    if not audio_id:
        print(f"  skipped -- not found in graph.")
        return None

    patch = api.retrieve_visual_patch_probabilistic(audio_id)
    if not patch:
        patch = api.retrieve_visual_patch(audio_id)
    if not patch:
        print(f"  skipped -- no attended patch found.")
        return None

    video = patch.get("video")
    frame_name = patch.get("frame_name")
    bbox_x, bbox_y = patch.get("bbox_x"), patch.get("bbox_y")
    length, width = patch.get("length"), patch.get("width")

    if not video or not frame_name or bbox_x is None:
        print(f"  skipped -- missing real image metadata (re-ingest needed).")
        return None

    if concept not in classes:
        print(f"  skipped -- '{concept}' not in classifier's known classes "
              f"(was it a singleton class excluded from training? check real_classifier_classes.txt)")
        return None

    # Load the FULL, uncropped frame -- this is the key difference from Day 5
    image_path = build_image_path(IMAGES_ROOT, video, frame_name)
    full_image = Image.open(image_path).convert("RGB")
    orig_w, orig_h = full_image.size

    # Run Grad-CAM on the FULL frame, forcing it to explain the TRUE class
    # (not the model's own top-1 guess on this cluttered scene)
    image_tensor = preprocess_image(full_image)
    true_class_idx = classes.index(concept)
    heatmap, _ = generate_gradcam(model, image_tensor, target_class=true_class_idx)

    # heatmap is 224x224 (the resized model input space). Scale the real
    # bbox from the ORIGINAL frame's coordinate space into that same
    # 224x224 space, so compute_overlap() compares apples to apples.
    scale_x = 224 / orig_w
    scale_y = 224 / orig_h
    scaled_bbox_x = bbox_x * scale_x
    scaled_bbox_y = bbox_y * scale_y
    scaled_width = length * scale_x
    scaled_height = width * scale_y

    overlap = compute_overlap(heatmap, scaled_bbox_x, scaled_bbox_y, scaled_width, scaled_height,
                               hot_fraction_of_peak=0.5)

    print(f"  Frame: {video}/{frame_name} (original size {orig_w}x{orig_h})")
    print(f"  Real bbox (scaled to 224x224 space): "
          f"x={scaled_bbox_x:.1f}, y={scaled_bbox_y:.1f}, w={scaled_width:.1f}, h={scaled_height:.1f}")
    print(f"  Overlap (fraction of heatmap's hot pixels inside real bbox): {overlap:.3f}")

    return overlap


def main():
    api = GraphIntegrationAPI(uri="neo4j://127.0.0.1:7687", user="neo4j",
                               password="77777777", database=DATABASE)
    api.verify_connection()

    model, classes = load_real_model("real_classifier.pth", "real_classifier_classes.txt")

    test_concepts = ["M", "S", "A"]  # same 3 as Day 5, for direct comparison
    results = []
    for concept in test_concepts:
        overlap = check_localization(api, model, classes, concept)
        if overlap is not None:
            results.append((concept, overlap))

    print("\n=== SUMMARY ===")
    for concept, overlap in results:
        print(f"  {concept}: {overlap:.3f}")
    if results:
        avg = sum(o for _, o in results) / len(results)
        print(f"\nAverage overlap across {len(results)} concepts: {avg:.3f}")
        print("Interpretation: this is genuine spatial evidence (heatmap computed on the")
        print("FULL uncropped frame) -- unlike a crop-then-classify check, this could")
        print("meaningfully have come out LOW if the model attended to background instead.")

    api.close()


if __name__ == "__main__":
    main()