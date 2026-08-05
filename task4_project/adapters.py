"""
DESIGN PRINCIPLE: Task 4 adapts to whatever teammates actually produce --
teammates do NOT need to learn our internal Neo4j schema (Macro/Micro
hierarchy, node/relationship names, etc.). Each adapter function here takes
a raw record in SOME format and converts it into the dict shape
ingestion_core.ingest_episode() expects. When a teammate's real format is
known, write a new adapter matching their real structure -- these three
below are deliberately different HYPOTHETICAL examples, written to prove
the pattern handles genuinely different shapes, not just to restate
SCHEMA_CONTRACT.md's suggested format.
"""


# ---------------------------------------------------------------------
# EXAMPLE 1: a visual-team output using bounding boxes + nested "features"
# dict -- completely different field names from our internal schema.
# ---------------------------------------------------------------------

def adapt_visual_v1(raw: dict) -> dict:
    """
    Example raw shape (hypothetical):
    {
        "letter": "A",
        "frame": 3,
        "bbox": {"x": 10, "y": 20, "w": 42.5, "h": 30.1},
        "conf": 0.87,
        "features": {"pooled": [0.1, 0.2], "detailed": [0.3, 0.4, 0.5]}
    }
    """
    return {
        "concept": raw["letter"],
        "frame_id": raw["frame"],
        "macro_array": raw["features"]["pooled"],
        "micro_array": raw["features"]["detailed"],
        "length": raw["bbox"]["w"],
        "width": raw["bbox"]["h"],
        "probability": raw["conf"],
    }


# ---------------------------------------------------------------------
# EXAMPLE 2: an audio-team output using differently-named fields
# ("t_sec" instead of "timestamp", "vec" instead of "embeddings_array").
# ---------------------------------------------------------------------

def adapt_audio_v1(raw: dict) -> dict:
    """
    Example raw shape:
    {
        "label": "A",
        "vec": [0.3, -0.1, 0.05],
        "t_sec": 0.5,
        "transcript": "Look at this A"
    }
    """
    return {
        "concept": raw["label"],
        "embeddings_array": raw["vec"],
        "timestamp": raw["t_sec"],
        "raw_text": raw.get("transcript"),
    }


# ---------------------------------------------------------------------
# EXAMPLE 3: proves the schema generalizes beyond single letters/digits.
# "concept" can be ANY string -- graph_api.py never assumes it's a letter.
# This is what handles the "look at this apple on the table" case.
# ---------------------------------------------------------------------

def adapt_visual_object_example(raw: dict) -> dict:
    """
    Example: teacher says "look at this apple on the table" -- visual team
    draws a bounding box around the apple instead of a letter stroke.
    {
        "object_name": "apple",
        "frame": 0,
        "bounding_box": {"width": 55.0, "height": 60.2},
        "classifier_confidence": 0.93,
        "feature_maps": {"macro": [0.2, 0.1], "micro": [0.9, 0.1, 0.4]}
    }
    """
    return {
        "concept": raw["object_name"],
        "frame_id": raw["frame"],
        "macro_array": raw["feature_maps"]["macro"],
        "micro_array": raw["feature_maps"]["micro"],
        "length": raw["bounding_box"]["width"],
        "width": raw["bounding_box"]["height"],
        "probability": raw["classifier_confidence"],
    }