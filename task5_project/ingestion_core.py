"""
ingestion_core.py
-------------------
Shared ingestion logic used by BOTH the mock pipeline (pipeline_demo.py,
run_multiple_episodes.py) and the real-data JSON importer (adapt_real_data.py
+ ingest_real_data.py). Having ONE function that actually talks to
graph_api.py means mock and real ingestion can never silently drift apart.

UPDATED (Section 2.1 + 2.3, senior-dev review): internally now calls
graph_api.py's ingest_episode_fast(), which batches all of an episode's
writes into a handful of UNWIND queries inside a SINGLE Neo4j transaction --
instead of the old approach of one query per frame (1000+ round-trips for
a large episode). The function SIGNATURE below is UNCHANGED
(ingest_episode(api, episode, verbose=True) -> (audio_id, concept)) --
nothing that calls this function (pipeline_demo.py, run_multiple_episodes.py,
ingest_real_data.py) needs any changes.

Expects an "episode" dict with this shape:

{
    "concept": "A",
    "video": "ALPHA_001",       # REQUIRED
    "frames": [{"frame_id": 0, "timestamp": 0.0}, ...],
    "visual_patches": [{"concept", "frame_id", "macro_array", "micro_array",
                         "length", "width", "probability"}, ...],
    "audio_text": {"concept", "embeddings_array", "timestamp", "raw_text"},
    "action": {"concept", "xy_coordinates_list"},
    "attentions": [{"frame_id", "weight"}, ...]
}
"""


def ingest_episode(api, episode: dict, verbose: bool = True):
    concept = episode["concept"]
    video = episode.get("video", "unknown_video")

    if verbose:
        print(f"\n=== Ingesting episode for concept '{concept}' (video='{video}', "
              f"{len(episode['frames'])} frames) ===")

    audio_id, concept, created, pruned = api.ingest_episode_fast(episode)

    if verbose:
        print(f"  Inserted {len(episode['visual_patches'])} Macro/Micro visual pairs "
              f"(batched, single transaction).")
        print(f"  Inserted Audio_Text node: {audio_id}")
        print(f"  Inserted Action node ({len(episode['action']['xy_coordinates_list'])} points).")
        print(f"  Attention edges: {created} created, {pruned} pruned.")

    return audio_id, concept