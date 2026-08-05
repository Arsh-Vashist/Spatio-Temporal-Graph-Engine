"""
Real-data ingestion path, matching SCHEMA_CONTRACT.md. Reads episodes from
JSON and ingests them via the SAME ingest_episode() function the mock
pipeline uses (ingestion_core.py) -- so once teammates deliver real JSON in
this shape, this script IS your production ingestion path, not a separate
one to maintain alongside the mock one.

Supports two input shapes (see SCHEMA_CONTRACT.md for full spec):
  1. COMBINED: one JSON file containing a list of full episode dicts.
  2. SEPARATE: four JSON files (visual, audio, action, attention), each a
     flat list of records tagged with a "concept" field -- this script
     regroups them by concept into the combined shape before ingesting.

Usage:
  python import_from_json.py combined episodes.json
  python import_from_json.py separate visual.json audio.json action.json attention.json

NOTE on frame timestamps in SEPARATE mode: the "frames" list (frame_id +
timestamp) isn't one of the four files in the contract -- it's derived here
from the visual_patches records. If your visual.json doesn't include a
"timestamp" field per patch, this defaults to 0.0, which will likely break
causal pruning. Ask whoever owns frame/timestamp data to include it in
visual.json, or send a fifth frames.json -- flag this to the team if it
comes up.
"""

import sys
import json
from graph_api import GraphIntegrationAPI
from ingestion_core import ingest_episode


def import_combined(api, filepath):
    with open(filepath) as f:
        episodes = json.load(f)
    print(f"Loaded {len(episodes)} episodes from {filepath}")
    for episode in episodes:
        ingest_episode(api, episode)


def import_separate(api, visual_path, audio_path, action_path, attention_path):
    with open(visual_path) as f:
        visual_records = json.load(f)
    with open(audio_path) as f:
        audio_records = json.load(f)
    with open(action_path) as f:
        action_records = json.load(f)
    with open(attention_path) as f:
        attention_records = json.load(f)

    concepts = sorted(set(r["concept"] for r in audio_records))
    print(f"Found {len(concepts)} concepts across the 4 files: {concepts}")

    for concept in concepts:
        vp_for_concept = [r for r in visual_records if r["concept"] == concept]
        audio_for_concept = next(r for r in audio_records if r["concept"] == concept)
        action_for_concept = next(r for r in action_records if r["concept"] == concept)
        attentions_for_concept = [r for r in attention_records if r["concept"] == concept]

        # See module docstring's NOTE -- "timestamp" here comes from the
        # visual record itself if present, else defaults to 0.0.
        frames = [
            {"frame_id": vp["frame_id"], "timestamp": vp.get("timestamp", 0.0)}
            for vp in vp_for_concept
        ]

        episode = {
            "concept": concept,
            "frames": frames,
            "visual_patches": vp_for_concept,
            "audio_text": audio_for_concept,
            "action": action_for_concept,
            "attentions": attentions_for_concept,
        }
        ingest_episode(api, episode)


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage:")
        print("  python import_from_json.py combined episodes.json")
        print("  python import_from_json.py separate visual.json audio.json action.json attention.json")
        sys.exit(1)

    mode = sys.argv[1]
    api = GraphIntegrationAPI(uri="neo4j://127.0.0.1:7687", user="neo4j", password="77777777", database="realdata")
    api.verify_connection()
    api.setup_constraints()

    if mode == "combined":
        import_combined(api, sys.argv[2])
    elif mode == "separate":
        if len(sys.argv) != 6:
            print("separate mode needs exactly 4 file paths: visual audio action attention")
            sys.exit(1)
        import_separate(api, sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5])
    else:
        print(f"Unknown mode: {mode}")
        sys.exit(1)

    print("\nDone.")
    api.close()