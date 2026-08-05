"""
explain_prediction.py
------------------------
Day 5: the core Task 4 <-> Task 5 bridge. Retrieves the most-attended
visual patch and drawing trajectory for a concept from the Task 4 Neo4j
graph, runs Grad-CAM, and overlays heatmap + bounding box + trajectory onto
one image -- the project's "prove the AI is looking at the hand, not the
background" deliverable.

*** IMPORTANT DESIGN NOTE -- read before running ***
Task 4's graph currently stores DERIVED FEATURES for each visual patch (a
feature vector, length, width, occurrence_probability) -- NOT the raw image
pixels. Grad-CAM needs actual pixel data to run on. Until Task 2 delivers
real cropped patch images (or Task 4's schema is extended to store a
reference to the source frame -- worth raising with the mentor as a
genuine open design question), this script uses a documented PLACEHOLDER:
it deterministically maps each concept to a representative MNIST test
image, purely so the full pipeline mechanism (retrieve -> explain ->
overlay) can be demonstrated end-to-end today. When real patch images
exist, only get_placeholder_image() below needs to change.
"""

import torch
import matplotlib.pyplot as plt
from torchvision import datasets, transforms
from model import SimpleLeNet
from gradcam import generate_gradcam
from graph_api import GraphIntegrationAPI

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

_mnist_test = None  # lazy-loaded once, cached across calls


def get_placeholder_image(concept: str):
    """
    PLACEHOLDER ONLY (see module docstring). Deterministic: the SAME
    concept always maps to the SAME stand-in image, so demos are
    reproducible run to run.
    """
    global _mnist_test
    if _mnist_test is None:
        transform = transforms.Compose([transforms.ToTensor()])
        _mnist_test = datasets.MNIST(root="./data", train=False, download=True, transform=transform)

    if concept.isdigit():
        # For digit concepts, use a REAL matching MNIST image of that digit
        target_digit = int(concept) % 10
        for image, label in _mnist_test:
            if label == target_digit:
                return image
    # For letters / "apple" / anything non-numeric, deterministically hash
    # the concept name to a fixed index -- arbitrary but reproducible.
    index = sum(ord(c) for c in concept) % len(_mnist_test)
    image, _ = _mnist_test[index]
    return image


def explain_concept(api: GraphIntegrationAPI, model, concept: str):
    """Full bridge: Task 4 retrieval -> Task 5 explainability -> combined overlay."""
    # (2.2 fix) was: naive LIMIT 1 query that could arbitrarily pick a
    # concept instance with zero surviving attention edges (the root cause
    # of the "no attended patch found" issue seen during real-data testing).
    # Now uses get_best_audio_id_for_concept(), which picks the instance
    # with the most (and strongest) attention edges.
    audio_id = api.get_best_audio_id_for_concept(concept)
    if not audio_id:
        print(f"  [{concept}] skipped -- not found in Task 4 graph.")
        return None

    # Task 4 retrieval: prefer the probabilistic (fused-belief) version if
    # it's already been computed for this concept (Day 11 did this for
    # A-G, 1-3, M, apple, ScaleTest); otherwise fall back to raw attention.
    patch = api.retrieve_visual_patch_probabilistic(audio_id) or api.retrieve_visual_patch(audio_id)
    action = api.retrieve_action_for_concept(concept)
    if not patch:
        print(f"  [{concept}] skipped -- no attended patch found in graph.")
        return None

    score = patch.get("fused_belief") if patch.get("fused_belief") is not None else patch["attention_weight"]

    # Task 5: run Grad-CAM on the (placeholder) image for this concept
    image = get_placeholder_image(concept)
    image_batch = image.unsqueeze(0).to(DEVICE)
    heatmap, predicted = generate_gradcam(model, image_batch)

    # Combined overlay: heatmap + illustrative bounding box (sized from the
    # patch's stored length/width) + trajectory points (from the Action node)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.imshow(image.squeeze(), cmap="gray")
    ax.imshow(heatmap, cmap="jet", alpha=0.45)

    box_w = min(patch["width"] / 2, 26)
    box_h = min(patch["length"] / 2, 26)
    x0, y0 = 14 - box_w / 2, 14 - box_h / 2
    rect = plt.Rectangle((x0, y0), box_w, box_h, linewidth=2, edgecolor="lime", facecolor="none")
    ax.add_patch(rect)

    if action and action.get("xy_coordinates"):
        xs = [p["x"] % 28 for p in action["xy_coordinates"][:10]]
        ys = [p["y"] % 28 for p in action["xy_coordinates"][:10]]
        ax.plot(xs, ys, "o-", color="yellow", markersize=3, linewidth=1, alpha=0.8)

    ax.set_title(f"'{concept}': patch={patch['micro_id']}, score={score:.3f}, digit_pred={predicted}",
                 fontsize=9)
    ax.axis("off")

    filename = f"explain_{concept}.png"
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.close()
    print(f"  [{concept}] Saved {filename} (patch={patch['micro_id']}, score={score:.3f})")
    return filename


if __name__ == "__main__":
    api = GraphIntegrationAPI(uri="neo4j://127.0.0.1:7687", user="neo4j",
                               password="77777777", database="realdata")
    api.verify_connection()

    model = SimpleLeNet(num_classes=10).to(DEVICE)
    model.load_state_dict(torch.load("simple_lenet.pth", map_location=DEVICE))

    explain_concept(api, model, "M")  # "M" confirmed to exist in realdata

    api.close()