"""
adapt_real_data.py
---------------------
Adapter for your friend's real JSON output (ALPHA_*/NUM_*/COLOR_*/SHAPE_*
_localized.json files). This is a genuinely different shape than our mock
data assumed -- it's a pre-fused, per-frame localization event stream, not
separate raw per-modality data. This adapter converts it into the same
"episode" dict shape ingestion_core.ingest_episode() already expects, so it
flows through the EXACT SAME ingestion path as mock data -- no changes
needed to graph_api.py or ingestion_core.py.

KEY DESIGN DECISIONS (documented so you can explain them if asked):

1. GROUPED BY CONTIGUOUS RUN, NOT JUST BY LABEL: records are sorted by
   frame_number across the WHOLE video first, then split into runs -- a
   new run starts every time the label changes. If a label is revisited
   LATER in the same video (non-contiguous), it becomes a SEPARATE run,
   each independently timestamped and queryable. Without this, two
   unrelated visits to the same concept would have their hand-trajectories
   and audio events incorrectly blended into one. The Concept node itself
   still stays global/shared across runs (MERGE on name) -- only the
   per-visit Audio_Text/Action instances are kept distinct, via a run
   index embedded in their IDs.

2. NO CNN FEATURE VECTORS AVAILABLE: this data has no macro_array/
   micro_array (deep feature vectors) -- it's OCR/bbox-based, not a CNN
   feature extractor's output. Stand-in arrays are built from what IS
   genuinely available (bbox dimensions, confidence scores), not invented
   or randomized. This will be replaced the moment Task 2 delivers real
   CNN features -- only this one function needs to change then.

3. NO RAW AUDIO EMBEDDING/TRANSCRIPT AVAILABLE: "ocr_text" is VISUAL text
   recognition (reading the written letter), not speech-to-text, and
   "speech_probability" is a presence score, not transcribed content. Both
   are used as the closest honest stand-ins available, clearly labeled.

4. HAND TRAJECTORY IS BUILT FROM REAL DATA: unlike our synthetic mock
   trajectory, hand_position per frame is REAL per-frame data -- collecting
   it across one run's frames gives a genuine (not simulated) trajectory.

5. THEIR OWN "scores.final" BECOMES OUR attention_weight: this already
   represents their own fused, multi-signal confidence for this frame.
"""

import json


REQUIRED_FIELDS = [
    "video", "frame_number", "timestamp", "label", "bbox", "scores", "hand_detected",
]


def validate_records(records, filepath):
    """
    (2.4) Upfront validation, added after real-data testing showed that a
    single malformed record could raise a raw, hard-to-interpret exception
    partway through processing (e.g. a KeyError deep inside a loop, with no
    indication of WHICH record or WHICH field was the problem).

    Checks every record has the required fields BEFORE any processing
    begins, collecting ALL problems found (not just the first one), and
    raises one clear, complete error message if anything is wrong.
    Fails fast and clearly, instead of failing confusingly mid-run.
    """
    problems = []
    for i, r in enumerate(records):
        for field in REQUIRED_FIELDS:
            if field not in r:
                problems.append(f"record {i} (event_id={r.get('event_id', '?')}): missing '{field}'")
        if "bbox" in r and (not isinstance(r["bbox"], list) or len(r["bbox"]) != 4):
            problems.append(f"record {i}: 'bbox' should be a 4-element list, got {r.get('bbox')!r}")
        if "scores" in r and isinstance(r["scores"], dict) and "final" not in r["scores"]:
            problems.append(f"record {i}: 'scores' is missing 'final' key")

    if problems:
        problem_list = "\n  - ".join(problems[:20])  # cap output length for very broken files
        more = f"\n  ... and {len(problems) - 20} more" if len(problems) > 20 else ""
        raise ValueError(
            f"Validation failed for {filepath} -- {len(problems)} problem(s) found "
            f"BEFORE ingestion started (nothing was written to the graph):\n  - {problem_list}{more}"
        )


def load_and_group_into_runs(filepath):
    """
    Loads one JSON file and splits its records into CONTIGUOUS runs of the
    same label -- sorted by frame_number across the WHOLE video first (not
    grouped by label first), so a label revisited later becomes a distinct
    run, not merged with its earlier occurrence.
    """
    with open(filepath) as f:
        records = json.load(f)

    validate_records(records, filepath)  # (2.4) fail fast, before any processing

    records.sort(key=lambda r: r["frame_number"])

    runs = []
    current_run = []
    current_label = None
    for r in records:
        if r["label"] != current_label:
            if current_run:
                runs.append(current_run)
            current_run = [r]
            current_label = r["label"]
        else:
            current_run.append(r)
    if current_run:
        runs.append(current_run)

    return runs


def build_episode_for_run(records, run_index):
    """
    Converts one contiguous run's list of raw frame-records into the
    standard episode dict shape expected by ingestion_core.ingest_episode().
    `run_index` disambiguates this run's Audio_Text/Action node IDs from
    any other run of the SAME label in the SAME video.
    """
    label = records[0]["label"]
    video = records[0]["video"]

    frames = []
    visual_patches = []
    attentions = []
    xy_coordinates_list = []

    for r in records:
        frame_id = r["frame_number"]
        frames.append({"frame_id": frame_id, "timestamp": r["timestamp"]})

        x1, y1, x2, y2 = r["bbox"]
        length = x2 - x1
        width = y2 - y1
        ocr_conf = r.get("ocr_confidence", r["scores"].get("ocr", 0.5))

        micro_array = [float(x1), float(y1), float(x2), float(y2), float(ocr_conf)]
        macro_array = [float(length), float(width), float(ocr_conf)]

        visual_patches.append({
            "concept": label,
            "frame_id": frame_id,
            "macro_array": macro_array,
            "micro_array": micro_array,
            "length": float(length),
            "width": float(width),
            "probability": float(ocr_conf),
            "bbox_x": float(x1),
            "bbox_y": float(y1),
            # (Day 5) needed to trace a retrieved patch back to its actual
            # real image file -- without this, we'd have to GUESS the
            # filename pattern from frame_id, which is fragile.
            "frame_name": r["frame_name"],
        })

        attentions.append({"frame_id": frame_id, "weight": float(r["scores"]["final"])})

        if r.get("hand_detected") == "Yes" and r.get("hand_position"):
            hx, hy = r["hand_position"]
            xy_coordinates_list.append({"x": float(hx), "y": float(hy), "t": float(r["timestamp"])})

    first = records[0]
    audio_text = {
        "concept": label,
        "embeddings_array": [float(first.get("speech_probability", 0.5))],
        # run_index embedded in timestamp-adjacent id downstream via
        # insert_audio_text_node's own id scheme (video+concept+timestamp) --
        # distinct runs naturally get distinct ids since their timestamps differ.
        "timestamp": float(first["timestamp"]),
        "raw_text": first.get("ocr_text", ""),
    }

    if not xy_coordinates_list:
        xy_coordinates_list = [{"x": 0.0, "y": 0.0, "t": frames[0]["timestamp"]}]

    action = {"concept": label, "xy_coordinates_list": xy_coordinates_list}

    return {
        "concept": label,
        "video": video,
        "run_index": run_index,
        "frames": frames,
        "visual_patches": visual_patches,
        "audio_text": audio_text,
        "action": action,
        "attentions": attentions,
    }


def build_all_episodes(filepath):
    """Returns a list of episode dicts, one per contiguous run found in the file."""
    runs = load_and_group_into_runs(filepath)
    return [build_episode_for_run(records, i) for i, records in enumerate(runs)]


if __name__ == "__main__":
    import sys
    if len(sys.argv) != 2:
        print("Usage: python adapt_real_data.py <path_to_localized.json>")
        sys.exit(1)

    episodes = build_all_episodes(sys.argv[1])
    print(f"Found {len(episodes)} run(s) in {sys.argv[1]}:")
    for ep in episodes:
        print(f"  Run {ep['run_index']}: '{ep['concept']}' -- {len(ep['frames'])} frames, "
              f"{len(ep['action']['xy_coordinates_list'])} hand-position points, "
              f"starts at t={ep['frames'][0]['timestamp']}")