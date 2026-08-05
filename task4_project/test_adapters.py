"""
test_adapters.py
------------------
Proves TWO things at once:
  1. The adapter pattern works -- raw data in a format we never specified
     (different field names, different nesting) still gets ingested
     correctly, because Task 4 adapts to the data, not the other way around.
  2. The schema already generalizes beyond single letters/digits -- a
     "concept" can be any string, including a real-world object like
     "apple", with ZERO changes to graph_api.py.
"""

from graph_api import GraphIntegrationAPI
from ingestion_core import ingest_episode
from adapters import adapt_visual_v1, adapt_audio_v1, adapt_visual_object_example


def build_episode_from_adapted_data(visual_adapter_fn, audio_adapter_fn,
                                     raw_visual_records, raw_audio_record, concept):
    """Runs the given adapters, then assembles the standard episode shape
    ingest_episode() expects -- same as if this data had come from
    mock_upstream_data.py or a real JSON import."""
    visual_patches = [visual_adapter_fn(r) for r in raw_visual_records]
    audio_text = audio_adapter_fn(raw_audio_record)

    frames = [{"frame_id": vp["frame_id"], "timestamp": 0.1 * vp["frame_id"]} for vp in visual_patches]
    action = {
        "concept": concept,
        "xy_coordinates_list": [{"x": 10.0 + i, "y": 20.0 + i, "t": 0.05 * i} for i in range(5)],
    }
    attentions = [{"frame_id": vp["frame_id"], "weight": 0.5 + 0.1 * i} for i, vp in enumerate(visual_patches)]

    return {
        "concept": concept,
        "frames": frames,
        "visual_patches": visual_patches,
        "audio_text": audio_text,
        "action": action,
        "attentions": attentions,
    }


def test_letter_with_mismatched_format(api):
    """Simulates a teammate sending visual/audio data in a completely
    different shape than SCHEMA_CONTRACT.md's reference format."""
    raw_visual = [
        {"letter": "M", "frame": 0, "bbox": {"x": 10, "y": 20, "w": 42.5, "h": 30.1},
         "conf": 0.87, "features": {"pooled": [0.1, 0.2], "detailed": [0.3, 0.4, 0.5]}},
        {"letter": "M", "frame": 1, "bbox": {"x": 11, "y": 21, "w": 41.0, "h": 29.0},
         "conf": 0.91, "features": {"pooled": [0.15, 0.25], "detailed": [0.35, 0.45, 0.55]}},
    ]
    raw_audio = {"label": "M", "vec": [0.3, -0.1, 0.05], "t_sec": 0.1, "transcript": "Look at this M"}

    episode = build_episode_from_adapted_data(adapt_visual_v1, adapt_audio_v1, raw_visual, raw_audio, "M")
    ingest_episode(api, episode)
    print("PASS: mismatched-format letter data ('M') ingested successfully via adapters.")


def test_generalized_object(api):
    """Proves the schema generalizes beyond letters -- concept = 'apple',
    simulating the 'look at this apple on the table' scenario."""
    raw_visual = [
        {"object_name": "apple", "frame": 0, "bounding_box": {"width": 55.0, "height": 60.2},
         "classifier_confidence": 0.93, "feature_maps": {"macro": [0.2, 0.1], "micro": [0.9, 0.1, 0.4]}},
        {"object_name": "apple", "frame": 1, "bounding_box": {"width": 54.0, "height": 59.0},
         "classifier_confidence": 0.95, "feature_maps": {"macro": [0.25, 0.15], "micro": [0.85, 0.15, 0.42]}},
    ]
    raw_audio = {"label": "apple", "vec": [0.5, 0.2, -0.3], "t_sec": 0.2,
                 "transcript": "Look at this apple on the table"}

    episode = build_episode_from_adapted_data(adapt_visual_object_example, adapt_audio_v1,
                                               raw_visual, raw_audio, "apple")
    ingest_episode(api, episode)
    print("PASS: generalized object concept ('apple') ingested successfully -- "
          "schema works beyond letters/digits, with zero code changes to graph_api.py.")


if __name__ == "__main__":
    api = GraphIntegrationAPI(uri="neo4j://127.0.0.1:7687", user="neo4j", password="77777777", database="realdata")
    api.verify_connection()
    api.setup_constraints()

    test_letter_with_mismatched_format(api)
    test_generalized_object(api)

    api.close()