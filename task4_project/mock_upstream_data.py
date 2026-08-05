"""
mock_upstream_data.py
----------------------
Simulates the OUTPUT of Task 0 (BoW/embeddings), Task 1 (video/trajectory prep),
Task 2 (auto-labeled visual dataset + LeNet feature maps), and Task 3 (CAM/Grad-CAM
attention weights) so Task 4 can be built and tested end-to-end without waiting on
teammates.

IMPORTANT: The function signatures and returned dict *keys* here are written to
match exactly what GraphIntegrationAPI.insert_* expects (see graph_api.py) and what
the Technical Specification Document defines as node properties. When a teammate's
real module is ready, you swap the call site (e.g. replace
`generate_mock_visual_patch()` with `task2_model.extract_patch()`), and nothing else
in this file/pipeline needs to change, because the *contract* (dict shape) is fixed.
"""

import random
import string
import numpy as np

ALPHABET = list(string.ascii_uppercase) + list(string.ascii_lowercase) + [str(i) for i in range(10)]

random.seed(42)
np.random.seed(42)


def generate_mock_video(num_frames=60, fps=30):
    """Simulates Task 1 output: a sequence of frame timestamps for one clip."""
    return [{"frame_id": i, "timestamp": round(i / fps, 3)} for i in range(num_frames)]


def generate_mock_visual_patch(concept: str, frame_id: int):
    """
    Simulates Task 2 output: an auto-labeled bounding box + LeNet feature map
    for one visual clue in one frame.

    Returns keys matching insert_visual_node(concept, macro_array, micro_array,
    length, width, probability).
    """
    macro_array = np.round(np.random.rand(32).astype(float), 4).tolist()   # pooled/compressed feature map
    micro_array = np.round(np.random.rand(128).astype(float), 4).tolist()  # high-res patch feature map
    length = round(random.uniform(15, 60), 2)   # px
    width = round(random.uniform(10, 45), 2)    # px
    probability = round(random.uniform(0.4, 0.99), 4)  # occurrence probability
    return {
        "concept": concept,
        "frame_id": frame_id,
        "macro_array": macro_array,
        "micro_array": micro_array,
        "length": length,
        "width": width,
        "probability": probability,
    }


def generate_mock_audio_text(concept: str, timestamp: float):
    """
    Simulates Task 0 (word embeddings) fused with the audio feature extraction
    backbone (MFCC/Mel/LogMel). Returns keys matching
    insert_audio_text_node(concept, embeddings_array, timestamp).
    """
    embeddings_array = np.round(np.random.randn(64).astype(float), 4).tolist()
    return {
        "concept": concept,
        "embeddings_array": embeddings_array,
        "timestamp": timestamp,
        "raw_text": f"Look at this {concept}",
    }


def generate_mock_action(concept: str, num_points=20, start_ts=0.0):
    """
    Simulates Task 1 trajectory tracking output: (X,Y) coordinates of the
    end-effector (finger/pointer) drawing the alphabet, sampled over time.
    Returns keys matching insert_action_node(concept, xy_coordinates_list).
    """
    xy_coordinates_list = []
    x, y = random.uniform(100, 400), random.uniform(100, 400)
    for i in range(num_points):
        x += random.uniform(-5, 5)
        y += random.uniform(-5, 5)
        xy_coordinates_list.append({
            "x": round(x, 2),
            "y": round(y, 2),
            "t": round(start_ts + i * 0.05, 3),
        })
    return {"concept": concept, "xy_coordinates_list": xy_coordinates_list}


def generate_mock_attention_weight():
    """
    Simulates Task 3's cross-attention (CAM/Grad-CAM derived Softmax) output.
    Deliberately skewed so ~30% of weights fall below the 0.15 threshold,
    to exercise the thresholding/pruning logic in graph_api.py.
    """
    if random.random() < 0.3:
        return round(random.uniform(0.0, 0.15), 4)
    return round(random.uniform(0.15, 0.99), 4)


def generate_full_mock_episode(concept: str = None, num_frames=10):
    """
    Bundles one 'episode' of mock upstream data for a single alphabet concept:
    a handful of frames, one audio-text event, one action trajectory, and the
    attention weights linking audio -> each frame's visual patch.

    This is the unit Task 4's ingestion pipeline consumes end-to-end.
    """
    concept = concept or random.choice(ALPHABET)
    frames = generate_mock_video(num_frames=num_frames)
    visual_patches = [generate_mock_visual_patch(concept, f["frame_id"]) for f in frames]
    audio_text = generate_mock_audio_text(concept, timestamp=frames[num_frames // 2]["timestamp"])
    action = generate_mock_action(concept, start_ts=frames[0]["timestamp"])

    # Attention weight from THIS audio event to EACH visual patch (frame).
    # In the real system this comes from the cross-attention layer's Softmax output.
    attentions = [
        {"frame_id": vp["frame_id"], "weight": generate_mock_attention_weight()}
        for vp in visual_patches
    ]

    return {
        "concept": concept,
        "video": f"mock_{concept}",  # keeps mock episodes cleanly isolated per concept
        "frames": frames,
        "visual_patches": visual_patches,
        "audio_text": audio_text,
        "action": action,
        "attentions": attentions,
    }


if __name__ == "__main__":
    episode = generate_full_mock_episode("A", num_frames=5)
    import json
    print(json.dumps(episode, indent=2)[:1200], "...")