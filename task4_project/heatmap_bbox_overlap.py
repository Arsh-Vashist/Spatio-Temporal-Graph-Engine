"""
heatmap_bbox_overlap.py
--------------------------
(3.2) Computes what fraction of a Grad-CAM heatmap's "hot" pixels fall
inside a given bounding box -- the quantitative alignment metric requested
as a follow-up to Days 5-7's eyeballed "does the box match the heatmap"
observation.

*** DO NOT run compute_overlap() against real concepts yet. ***
Task 4's graph still uses STAND-IN MNIST images for Grad-CAM (Task 2's real
visual pipeline isn't ready). A bounding box from the REAL data has no
genuine spatial relationship to a heatmap computed on an UNRELATED stand-in
image -- any "overlap" number computed that way would be a real,
computable, but semantically MEANINGLESS statistic. It would look like
evidence when it isn't.

This file exists so the metric is READY THE MOMENT Task 2 delivers real
images: swap the stand-in image logic in explain_prediction.py for real
ones, and this function becomes immediately usable with zero changes to it.

Until then, the function below is tested only against synthetic, fully
controlled heatmaps where the correct answer is known in advance --
proving the CODE is correct, without pretending the current data supports
a meaningful score.
"""

import numpy as np


def compute_overlap(heatmap, bbox_x, bbox_y, bbox_width, bbox_height, hot_fraction_of_peak=0.5):
    """
    heatmap: 2D numpy array (e.g. 28x28 Grad-CAM output), values in [0, 1].
    bbox_x, bbox_y: top-left corner of the bounding box, in the SAME pixel
                    coordinate space as the heatmap.
    bbox_width, bbox_height: bounding box dimensions.
    hot_fraction_of_peak: a pixel counts as "hot" if its value is at least
                    this fraction of the heatmap's maximum value. Default
                    0.5 means "at least half as bright as the brightest
                    pixel" -- the standard way to threshold a Grad-CAM
                    heatmap (NOT a percentile of the raw array, which
                    breaks down when the hot region is a small minority of
                    pixels -- caught by the synthetic tests below).

    Returns: fraction (0.0 to 1.0) of hot pixels that fall inside the bbox.
             1.0 = heatmap's activation is entirely inside the box.
             0.0 = heatmap's activation is entirely outside the box.
    """
    peak = heatmap.max()
    if peak == 0:
        return 0.0
    threshold_value = hot_fraction_of_peak * peak
    hot_pixels = np.argwhere(heatmap >= threshold_value)  # array of [row, col] = [y, x]

    if len(hot_pixels) == 0:
        return 0.0

    x_min, x_max = bbox_x, bbox_x + bbox_width
    y_min, y_max = bbox_y, bbox_y + bbox_height

    inside_count = 0
    for y, x in hot_pixels:
        if x_min <= x <= x_max and y_min <= y <= y_max:
            inside_count += 1

    return inside_count / len(hot_pixels)


def _run_synthetic_tests():
    """Proves the function is mathematically correct using fully controlled,
    synthetic heatmaps -- NOT real project data. See module docstring for
    why real data isn't used here yet."""

    # Test 1: heatmap's hot spot is ENTIRELY inside a box covering it -> expect 1.0
    heatmap1 = np.zeros((28, 28))
    heatmap1[10:15, 10:15] = 1.0  # hot square at rows/cols 10-14
    overlap1 = compute_overlap(heatmap1, bbox_x=5, bbox_y=5, bbox_width=15, bbox_height=15,
                                hot_fraction_of_peak=0.5)
    print(f"Test 1 (hot spot fully inside box): overlap = {overlap1:.3f} (expect 1.0)")
    assert overlap1 == 1.0

    # Test 2: heatmap's hot spot is ENTIRELY outside a box -> expect 0.0
    heatmap2 = np.zeros((28, 28))
    heatmap2[0:3, 0:3] = 1.0  # hot spot in top-left corner
    overlap2 = compute_overlap(heatmap2, bbox_x=20, bbox_y=20, bbox_width=5, bbox_height=5,
                                hot_fraction_of_peak=0.5)
    print(f"Test 2 (hot spot fully outside box): overlap = {overlap2:.3f} (expect 0.0)")
    assert overlap2 == 0.0

    # Test 3: hot spot is HALF inside, half outside a box -> expect ~0.5
    heatmap3 = np.zeros((28, 28))
    heatmap3[10:12, 8:12] = 1.0  # 2x4 hot block, columns 8-11
    overlap3 = compute_overlap(heatmap3, bbox_x=10, bbox_y=8, bbox_width=10, bbox_height=10,
                                hot_fraction_of_peak=0.5)
    print(f"Test 3 (hot spot straddling box edge): overlap = {overlap3:.3f} (expect partial, not 0 or 1)")
    assert 0.0 < overlap3 < 1.0

    print("\nAll synthetic tests passed -- the overlap calculation itself is verified correct.")
    print("Reminder: do NOT apply this to real concepts until Task 2 delivers real images.")


if __name__ == "__main__":
    _run_synthetic_tests()