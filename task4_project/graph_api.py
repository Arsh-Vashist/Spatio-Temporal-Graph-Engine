"""
graph_api.py
------------
Task 4: GraphIntegrationAPI — the Neo4j middleware described in the Technical
Specification Document (sections 3-7).

Design decisions implemented here, mapped back to the spec:

  - Nodes: Concept, Macro_Visual, Micro_Visual, Frame, Audio_Text, Action
  - Edges:
      (Macro_Visual)-[:CONTAINS_PATCH]->(Micro_Visual)      hierarchical spatial routing
      (Frame)-[:PRECEDES]->(Frame)                          causal temporal routing
      (Audio_Text)-[:ATTENDS_TO_SPATIALLY {weight}]->(Micro_Visual)
      (Audio_Text)-[:ATTENDS_TO_TEMPORALLY {weight}]->(Frame)
  - Section 6.2 Thresholding: an ATTENDS_TO edge is only created if weight > 0.15
  - Section 6.3 Causal Pruning: an edge is rejected if audio.timestamp is
    later than the target frame's timestamp by more than a configurable
    "impossibly late" window (default: rejects only strictly-later violations
    outside a small tolerance, per "unless governed by the memory-retention module")

All Cypher uses MERGE (not CREATE) for entity nodes so re-ingesting the same
concept/frame/audio event is idempotent -- safe to re-run during development.
"""

from neo4j import GraphDatabase
import logging
import functools

logger = logging.getLogger("graph_api")
logging.basicConfig(level=logging.INFO)

ATTENTION_THRESHOLD = 0.15
# How far (in seconds) an audio event is allowed to point *backward in time*
# past a frame before we call it "impossibly late" and prune it. Small positive
# tolerance because audio and frame timestamps won't align to the millisecond.
CAUSAL_TOLERANCE_SECONDS = 0.5


def safe_query(func):
    """
    Day 10: consistent error handling. Wraps a GraphIntegrationAPI method so
    any Neo4j driver exception (bad connection, malformed query, missing
    node, etc.) is caught and logged clearly -- e.g. "insert_visual_node
    failed: <reason>" -- instead of a raw, hard-to-read stack trace bubbling
    all the way up. Returns None on failure so calling code can check for
    that instead of crashing outright.
    """
    @functools.wraps(func)
    def wrapper(self, *args, **kwargs):
        try:
            return func(self, *args, **kwargs)
        except Exception as e:
            logger.error(f"{func.__name__} failed: {e}")
            return None
    return wrapper


class GraphIntegrationAPI:
    def __init__(self, uri="bolt://localhost:7687", user="neo4j", password="77777777", database=None):
        """
        `database`: if set, every session targets this specific Neo4j
        database within the DBMS instance (e.g. "realdata"), instead of the
        server's default database. This is how mock/test data and real data
        are kept in physically separate databases within the same instance,
        avoiding any risk of the contamination discovered when real data
        was first ingested into the same database as earlier mock testing.
        """
        self.driver = GraphDatabase.driver(uri, auth=(user, password))
        self.database = database

    def _session(self):
        """Internal helper: opens a session targeting self.database if set,
        otherwise the server's default database. Every method below uses
        this instead of calling self.driver.session() directly."""
        if self.database:
            return self.driver.session(database=self.database)
        return self.driver.session()

    def close(self):
        self.driver.close()

    def verify_connection(self):
        self.driver.verify_connectivity()
        logger.info("Connected to Neo4j at driver target.")

    # ------------------------------------------------------------------
    # Schema setup (run once)
    # ------------------------------------------------------------------
    def setup_constraints(self):
        """Uniqueness constraints double as indexes -- required before bulk ingestion."""
        statements = [
            "CREATE CONSTRAINT concept_name IF NOT EXISTS FOR (c:Concept) REQUIRE c.name IS UNIQUE",
            "CREATE CONSTRAINT frame_id IF NOT EXISTS FOR (f:Frame) REQUIRE (f.video, f.frame_id) IS UNIQUE",
            "CREATE CONSTRAINT micro_id IF NOT EXISTS FOR (m:Micro_Visual) REQUIRE m.id IS UNIQUE",
            "CREATE CONSTRAINT macro_id IF NOT EXISTS FOR (m:Macro_Visual) REQUIRE m.id IS UNIQUE",
            "CREATE CONSTRAINT audio_id IF NOT EXISTS FOR (a:Audio_Text) REQUIRE a.id IS UNIQUE",
            "CREATE CONSTRAINT action_id IF NOT EXISTS FOR (a:Action) REQUIRE a.id IS UNIQUE",
            # (2.5) Index for the video/timestamp-scoped queries
            # (retrieve_concepts_near_timestamp, retrieve_video_timeline) --
            # without this, those queries do a full scan of all Frame nodes
            # as real data grows. Cheap to add now, prevents a slowdown later.
            "CREATE INDEX frame_video_timestamp IF NOT EXISTS FOR (f:Frame) ON (f.video, f.timestamp)",
            "CREATE INDEX frame_video_timestamp IF NOT EXISTS FOR (f:Frame) ON (f.video, f.timestamp)",
        ]
        with self._session() as session:
            for stmt in statements:
                session.run(stmt)
        logger.info("Constraints/indexes ensured.")

    # ------------------------------------------------------------------
    # INPUT / INGESTION API  (spec section 5, exposed to Tasks 0,1,2)
    # ------------------------------------------------------------------
    @safe_query
    def insert_visual_node(self, concept, macro_array, micro_array, length, width, probability,
                            frame_id, video="unknown_video", timestamp=None):
        """
        Creates/merges the Macro_Visual + Micro_Visual pair for one frame of
        a concept IN A SPECIFIC VIDEO, links Macro->CONTAINS_PATCH->Micro,
        and attaches both to a Frame node (merged) which is itself attached
        to the parent Concept. Returns the micro_id (needed later for
        attention edges).

        IMPORTANT: `video` is required, not optional. Frame identity is keyed
        by (video, frame_id), NOT (concept, frame_id) -- two different real
        videos can easily share the same frame_number, and without `video`
        in the key, those would incorrectly merge into one Frame node,
        silently mixing unrelated moments from different videos. This
        matters once multiple real videos exist for the same concept (e.g.
        two different videos both teaching "M") -- the Concept node itself
        stays global/shared (correct -- same concept), but each video's
        Frame/Macro/Micro/Audio/Action nodes stay distinct (also correct).
        """
        micro_id = f"{video}_{concept}_{frame_id}_micro"
        macro_id = f"{video}_{concept}_{frame_id}_macro"
        query = """
        MERGE (c:Concept {name: $concept})
        MERGE (f:Frame {video: $video, frame_id: $frame_id})
          SET f.concept = $concept, f.video = $video, f.timestamp = $timestamp
        MERGE (c)-[:HAS_FRAME]->(f)
        MERGE (mac:Macro_Visual {id: $macro_id})
          SET mac.feature_vector = $macro_array, mac.concept = $concept, mac.video = $video
        MERGE (mic:Micro_Visual {id: $micro_id})
          SET mic.feature_vector = $micro_array,
              mic.length = $length,
              mic.width = $width,
              mic.occurrence_probability = $probability,
              mic.concept = $concept,
              mic.video = $video
        MERGE (mac)-[:CONTAINS_PATCH]->(mic)
        MERGE (f)-[:HAS_MACRO]->(mac)
        RETURN mic.id AS micro_id
        """
        with self._session() as session:
            result = session.run(query, concept=concept, frame_id=frame_id, video=video,
                                  timestamp=timestamp,
                                  macro_id=macro_id, micro_id=micro_id,
                                  macro_array=macro_array, micro_array=micro_array,
                                  length=length, width=width, probability=probability)
            return result.single()["micro_id"]

    @safe_query
    def insert_audio_text_node(self, concept, embeddings_array, timestamp, video="unknown_video", raw_text=None):
        """Creates/merges an Audio_Text node (scoped to a specific video) and
        links it to its Concept. Returns its id."""
        audio_id = f"{video}_{concept}_audio_{timestamp}"
        query = """
        MERGE (c:Concept {name: $concept})
        MERGE (a:Audio_Text {id: $audio_id})
          SET a.embeddings_array = $embeddings_array,
              a.timestamp = $timestamp,
              a.raw_text = $raw_text,
              a.concept = $concept,
              a.video = $video
        MERGE (c)-[:HAS_AUDIO]->(a)
        RETURN a.id AS audio_id
        """
        with self._session() as session:
            result = session.run(query, concept=concept, audio_id=audio_id,
                                  embeddings_array=embeddings_array, timestamp=timestamp,
                                  raw_text=raw_text, video=video)
            return result.single()["audio_id"]

    @safe_query
    def insert_action_node(self, concept, xy_coordinates_list, video="unknown_video"):
        """
        Creates/merges an Action node (scoped to a specific video) holding
        the full trajectory.

        NOTE: Neo4j property values must be primitives or flat arrays of
        primitives -- a list of maps like [{x:.., y:.., t:..}, ...] is
        rejected (Neo.ClientError.Statement.TypeError). So we split the
        trajectory into three parallel flat arrays instead. Index i across
        x_coords/y_coords/t_coords always refers to the same point.
        """
        x_coords = [p["x"] for p in xy_coordinates_list]
        y_coords = [p["y"] for p in xy_coordinates_list]
        t_coords = [p["t"] for p in xy_coordinates_list]
        action_id = f"{video}_{concept}_action_{t_coords[0]}"
        query = """
        MERGE (c:Concept {name: $concept})
        MERGE (act:Action {id: $action_id})
          SET act.x_coords = $x_coords,
              act.y_coords = $y_coords,
              act.t_coords = $t_coords,
              act.concept = $concept,
              act.video = $video
        MERGE (c)-[:HAS_ACTION]->(act)
        RETURN act.id AS action_id
        """
        with self._session() as session:
            result = session.run(query, concept=concept, action_id=action_id,
                                  x_coords=x_coords, y_coords=y_coords, t_coords=t_coords,
                                  video=video)
            return result.single()["action_id"]

    @safe_query
    def link_frames_temporally(self, concept, frame_ids_in_order, video="unknown_video"):
        """
        Causal Temporal Routing (spec 4.C): (Frame i)-[:PRECEDES]->(Frame i+1)
        Called once per clip after all Frame nodes for that concept/video exist.
        Matches Frame nodes by (video, frame_id) -- see insert_visual_node's
        docstring for why video must be part of the key.
        """
        query = """
        UNWIND range(0, size($frame_ids) - 2) AS idx
        MATCH (f1:Frame {video: $video, frame_id: $frame_ids[idx]})
        MATCH (f2:Frame {video: $video, frame_id: $frame_ids[idx + 1]})
        MERGE (f1)-[:PRECEDES]->(f2)
        """
        with self._session() as session:
            session.run(query, concept=concept, frame_ids=frame_ids_in_order, video=video)

    @safe_query
    def insert_visual_nodes_batch(self, visual_patches, video):
        """
        Section 2.1 fix: batch version of insert_visual_node. Inserts ALL
        visual patches for one episode in a SINGLE Cypher query via UNWIND,
        instead of one network round-trip per frame. A 500-frame episode
        previously made ~500 separate round-trips for this step alone --
        this was the confirmed main cause of the 26.76s scale-test time.

        `visual_patches`: list of dicts, each with the same fields
        insert_visual_node() takes (concept, macro_array, micro_array,
        length, width, probability, frame_id), PLUS a "timestamp" key
        (ingestion_core.py adds this before calling, so Frame nodes still
        get their timestamp set correctly).

        Returns a dict {frame_id: micro_id}, matching what a loop calling
        insert_visual_node() would have collected -- callers do not need to
        change how they use the result.

        NOTE: this does NOT replace insert_visual_node() -- that method is
        left untouched for existing callers (manual test scripts) that
        insert one frame at a time.
        """
        rows = []
        for vp in visual_patches:
            frame_id = vp["frame_id"]
            concept = vp["concept"]
            rows.append({
                "concept": concept,
                "frame_id": frame_id,
                "timestamp": vp.get("timestamp"),
                "macro_id": f"{video}_{concept}_{frame_id}_macro",
                "micro_id": f"{video}_{concept}_{frame_id}_micro",
                "macro_array": vp["macro_array"],
                "micro_array": vp["micro_array"],
                "length": vp["length"],
                "width": vp["width"],
                "probability": vp["probability"],
            })

        query = """
        UNWIND $rows AS row
        MERGE (c:Concept {name: row.concept})
        MERGE (f:Frame {video: $video, frame_id: row.frame_id})
          SET f.concept = row.concept, f.video = $video, f.timestamp = row.timestamp
        MERGE (c)-[:HAS_FRAME]->(f)
        MERGE (mac:Macro_Visual {id: row.macro_id})
          SET mac.feature_vector = row.macro_array, mac.concept = row.concept, mac.video = $video
        MERGE (mic:Micro_Visual {id: row.micro_id})
          SET mic.feature_vector = row.micro_array,
              mic.length = row.length,
              mic.width = row.width,
              mic.occurrence_probability = row.probability,
              mic.concept = row.concept,
              mic.video = $video
        MERGE (mac)-[:CONTAINS_PATCH]->(mic)
        MERGE (f)-[:HAS_MACRO]->(mac)
        RETURN row.frame_id AS frame_id, mic.id AS micro_id
        """
        with self._session() as session:
            result = session.run(query, rows=rows, video=video)
            return {record["frame_id"]: record["micro_id"] for record in result}

    @safe_query
    def create_attention_edges_batch(self, audio_id, attentions, micro_ids, frame_ts_by_id,
                                       audio_timestamp, video):
        """
        Section 2.1 fix: batch version of create_attention_edge. Runs the
        SAME thresholding + causal-pruning logic as before (unchanged), in
        Python, then creates all SURVIVING edges in one Cypher UNWIND query
        instead of one round-trip per candidate.

        Also carries forward the Section-3.5 fix from earlier (checking
        that MATCH actually found something): if fewer edges were matched
        than expected, it logs a clear error instead of silently reporting
        success -- same protection as the original bug fix, now in the
        batched path too.

        Returns (created_count, pruned_count) -- same information the
        looped version exposed via ingest_episode()'s print statements.
        """
        surviving = []
        pruned_count = 0
        for att in attentions:
            frame_id = att["frame_id"]
            weight = att["weight"]
            frame_timestamp = frame_ts_by_id[frame_id]

            if weight <= ATTENTION_THRESHOLD:
                pruned_count += 1
                continue
            if frame_timestamp < audio_timestamp - CAUSAL_TOLERANCE_SECONDS:
                pruned_count += 1
                continue

            surviving.append({
                "frame_id": frame_id,
                "micro_id": micro_ids[frame_id],
                "weight": weight,
            })

        if not surviving:
            return 0, pruned_count

        query = """
        UNWIND $rows AS row
        MATCH (a:Audio_Text {id: $audio_id})
        MATCH (mic:Micro_Visual {id: row.micro_id})
        MATCH (f:Frame {video: $video, frame_id: row.frame_id})
        MERGE (a)-[r1:ATTENDS_TO_SPATIALLY]->(mic)
          SET r1.weight = row.weight
        MERGE (a)-[r2:ATTENDS_TO_TEMPORALLY]->(f)
          SET r2.weight = row.weight
        RETURN count(*) AS matched
        """
        with self._session() as session:
            result = session.run(query, rows=surviving, audio_id=audio_id, video=video)
            record = result.single()
            matched = record["matched"] if record else 0
            if matched < len(surviving):
                logger.error(
                    f"create_attention_edges_batch: expected {len(surviving)} edges, "
                    f"only {matched} matched -- some micro_id/frame combinations did not "
                    f"exist. Check that insert_visual_nodes_batch succeeded for all frames."
                )
        return matched, pruned_count

    @safe_query
    def find_best_audio_id_for_concept(self, concept):
        """
        Section 2.2 fix: when a concept has multiple Audio_Text instances
        (e.g. revisited non-contiguously in a video -- see contiguous-run
        splitting in adapt_real_data.py), a naive `LIMIT 1` lookup picks an
        ARBITRARY instance, which might happen to have zero surviving
        attention edges while a different instance of the same concept has
        valid ones. This was the actual root cause of today's "no attended
        patch found" confusion for concepts that genuinely had real data.

        This instead checks ALL Audio_Text instances for the concept and
        returns the one with the MOST attention edges -- the one most
        likely to have real data to retrieve. Returns None if the concept
        has no Audio_Text nodes at all.
        """
        query = """
        MATCH (a:Audio_Text {concept: $concept})
        OPTIONAL MATCH (a)-[r:ATTENDS_TO_SPATIALLY]->()
        WITH a, count(r) AS edge_count
        RETURN a.id AS audio_id, edge_count
        ORDER BY edge_count DESC
        LIMIT 1
        """
        with self._session() as session:
            result = session.run(query, concept=concept)
            record = result.single()
            return record["audio_id"] if record else None

    @safe_query
    def create_attention_edge(self, audio_id, micro_id, frame_id, concept,
                               attention_weight, audio_timestamp, frame_timestamp, video="unknown_video"):
        """
        Probabilistic Edge Creation with Thresholding (6.2) + Causal Pruning (6.3).

        Only creates ATTENDS_TO_SPATIALLY (Audio_Text -> Micro_Visual) and
        ATTENDS_TO_TEMPORALLY (Audio_Text -> Frame) edges if:
          (a) attention_weight > ATTENTION_THRESHOLD, AND
          (b) the audio does not point to a frame "impossibly late" relative
              to when the audio was spoken (causal integrity).

        Returns True if the edge was created, False if pruned (with reason logged).
        Frame is matched by (video, frame_id) -- see insert_visual_node's
        docstring for why video must be part of the key.
        """
        if attention_weight <= ATTENTION_THRESHOLD:
            logger.debug(f"Pruned (below threshold): weight={attention_weight}")
            return False

        # Causal check: audio should not be attending to a frame that occurs
        # before the audio was ever spoken by more than tolerance -- i.e. audio
        # referencing the future beyond what's plausible for immediate reference.
        if frame_timestamp < audio_timestamp - CAUSAL_TOLERANCE_SECONDS:
            logger.debug(
                f"Pruned (causal violation): audio_ts={audio_timestamp} frame_ts={frame_timestamp}"
            )
            return False

        query = """
        MATCH (a:Audio_Text {id: $audio_id})
        MATCH (mic:Micro_Visual {id: $micro_id})
        MATCH (f:Frame {video: $video, frame_id: $frame_id})
        MERGE (a)-[r1:ATTENDS_TO_SPATIALLY]->(mic)
          SET r1.weight = $weight
        MERGE (a)-[r2:ATTENDS_TO_TEMPORALLY]->(f)
          SET r2.weight = $weight
        RETURN count(*) AS matched
        """
        with self._session() as session:
            result = session.run(query, audio_id=audio_id, micro_id=micro_id,
                                  concept=concept, frame_id=frame_id, weight=attention_weight, video=video)
            record = result.single()
            if record is None or record["matched"] == 0:
                # The MATCH clauses found nothing -- meaning audio_id, micro_id,
                # or the (video, frame_id) Frame doesn't actually exist in the
                # database, even though this function was called as if it does
                # (e.g. because insert_visual_node silently failed upstream and
                # returned an id that was never actually written). Previously
                # this case returned True unconditionally -- a real bug that
                # made ingestion logs claim success for edges that were never
                # created. Now it's surfaced loudly instead.
                logger.error(
                    f"create_attention_edge: MATCH found NOTHING for "
                    f"audio_id={audio_id!r}, micro_id={micro_id!r}, "
                    f"video={video!r}, frame_id={frame_id!r} -- one of these "
                    f"nodes does not exist. No edge was created."
                )
                return False
        return True

    # ------------------------------------------------------------------
    # OUTPUT / RETRIEVAL API  (spec section 5, exposed to Task 5)
    # ------------------------------------------------------------------
    @safe_query
    def retrieve_visual_patch(self, audio_text_query_id):
        """
        Given an Audio_Text node id, returns the highest-probability
        Micro_Visual node it attends to (spatially), plus its bounding-box
        style features -- this is the exact call Task 5 makes to build its
        Grad-CAM overlay evidence.
        """
        query = """
        MATCH (a:Audio_Text {id: $audio_id})-[r:ATTENDS_TO_SPATIALLY]->(mic:Micro_Visual)
        RETURN mic.id AS micro_id, mic.length AS length, mic.width AS width,
               mic.occurrence_probability AS probability, r.weight AS attention_weight,
               mic.video AS video, mic.frame_id AS frame_id, mic.frame_name AS frame_name,
               mic.bbox_x AS bbox_x, mic.bbox_y AS bbox_y
        ORDER BY r.weight DESC
        LIMIT 1
        """
        with self._session() as session:
            result = session.run(query, audio_id=audio_text_query_id)
            record = result.single()
            return dict(record) if record else None

    @safe_query
    def retrieve_action_for_concept(self, concept):
        """Returns the (X,Y) trajectory Task 5 overlays on the heatmap frame."""
        query = """
        MATCH (c:Concept {name: $concept})-[:HAS_ACTION]->(act:Action)
        RETURN act.id AS action_id, act.x_coords AS x_coords,
               act.y_coords AS y_coords, act.t_coords AS t_coords
        LIMIT 1
        """
        with self._session() as session:
            result = session.run(query, concept=concept)
            record = result.single()
            if not record:
                return None
            # Recombine the three flat arrays back into a list of {x,y,t} points
            # for convenience at the call site (e.g. Task 5 overlay code).
            xy_coordinates = [
                {"x": x, "y": y, "t": t}
                for x, y, t in zip(record["x_coords"], record["y_coords"], record["t_coords"])
            ]
            return {"action_id": record["action_id"], "xy_coordinates": xy_coordinates}

    @safe_query
    def count_attention_edges(self, concept):
        """
        Counts ATTENDS_TO_SPATIALLY edges created for one concept's audio
        node. Used to empirically measure the effect of ATTENTION_THRESHOLD
        -- graph_stats() only counts nodes, not edges, so this is the metric
        that actually shows thresholding working.
        """
        query = """
        MATCH (a:Audio_Text {concept: $concept})-[r:ATTENDS_TO_SPATIALLY]->(mic:Micro_Visual)
        RETURN count(r) AS count
        """
        with self._session() as session:
            result = session.run(query, concept=concept)
            return result.single()["count"]

    @safe_query
    def compute_fused_belief(self, concept):
        """
        PROTOTYPE -- probabilistic knowledge base extension (per mentor's
        guidance, 6 July discussion).

        Right now the graph stores TWO independent confidence signals per
        audio-visual link: the Micro_Visual node's occurrence_probability
        (how confident Task 2's classifier is that this patch shows the
        concept) and the ATTENDS_TO_SPATIALLY edge's attention_weight (how
        strongly the audio attends to this patch). Until now these were only
        used separately (attention_weight for thresholding). This method
        COMBINES them into one fused belief score, using Bayesian odds
        fusion -- the standard way to merge two independent pieces of
        evidence for the same underlying hypothesis ("this patch truly
        corresponds to this concept"):

            odds(x) = x / (1 - x)
            combined_odds = odds(p) * odds(w)
            fused_belief = combined_odds / (1 + combined_odds)

        IMPORTANT CAVEAT (state this explicitly in any report): this assumes
        p and w are conditionally independent evidence for the same
        hypothesis. That's a simplifying assumption, not a proven fact about
        the data -- worth flagging rather than presenting as certain.

        Writes the result back onto each ATTENDS_TO_SPATIALLY edge as
        `fused_belief`, and returns the list of (micro_id, fused_belief)
        computed, for inspection/testing.
        """
        EPSILON = 1e-6

        def to_odds(x):
            x = min(max(x, EPSILON), 1 - EPSILON)  # clip to avoid divide-by-zero
            return x / (1 - x)

        read_query = """
        MATCH (a:Audio_Text {concept: $concept})-[r:ATTENDS_TO_SPATIALLY]->(mic:Micro_Visual)
        RETURN mic.id AS micro_id, mic.occurrence_probability AS p, r.weight AS w
        """
        results = []
        with self._session() as session:
            for record in session.run(read_query, concept=concept):
                p, w = record["p"], record["w"]
                combined_odds = to_odds(p) * to_odds(w)
                fused = combined_odds / (1 + combined_odds)
                results.append((record["micro_id"], fused))

        write_query = """
        MATCH (a:Audio_Text {concept: $concept})-[r:ATTENDS_TO_SPATIALLY]->(mic:Micro_Visual {id: $micro_id})
        SET r.fused_belief = $fused
        """
        with self._session() as session:
            for micro_id, fused in results:
                session.run(write_query, concept=concept, micro_id=micro_id, fused=fused)

        return results

    @safe_query
    def retrieve_visual_patch_probabilistic(self, audio_text_query_id):
        """
        Probabilistic-knowledge-base version of retrieve_visual_patch():
        orders by the FUSED belief score (compute_fused_belief() must be run
        for this concept first) instead of the raw attention_weight alone.
        """
        query = """
        MATCH (a:Audio_Text {id: $audio_id})-[r:ATTENDS_TO_SPATIALLY]->(mic:Micro_Visual)
        WHERE r.fused_belief IS NOT NULL
        RETURN mic.id AS micro_id, mic.length AS length, mic.width AS width,
               mic.occurrence_probability AS probability, r.weight AS attention_weight,
               r.fused_belief AS fused_belief,
               mic.video AS video, mic.frame_id AS frame_id, mic.frame_name AS frame_name,
               mic.bbox_x AS bbox_x, mic.bbox_y AS bbox_y
        ORDER BY r.fused_belief DESC
        LIMIT 1
        """
        with self._session() as session:
            result = session.run(query, audio_id=audio_text_query_id)
            record = result.single()
            return dict(record) if record else None

    @safe_query
    def graph_stats(self):
        """Quick sanity-check counts, useful while developing against mock data."""
        query = """
        MATCH (n) RETURN labels(n)[0] AS label, count(*) AS count
        """
        with self._session() as session:
            result = session.run(query)
            return {row["label"]: row["count"] for row in result}

    @safe_query
    def retrieve_top_k_patches(self, audio_text_query_id, k=3):
        """
        Day 10: like retrieve_visual_patch(), but returns the top-k matches
        instead of only the single best one. Task 5 may want to consider a
        few alternatives (e.g. for showing "second guess" heatmaps), not
        just the single highest-attention patch.
        """
        query = """
        MATCH (a:Audio_Text {id: $audio_id})-[r:ATTENDS_TO_SPATIALLY]->(mic:Micro_Visual)
        RETURN mic.id AS micro_id, mic.length AS length, mic.width AS width,
               mic.occurrence_probability AS probability, r.weight AS attention_weight
        ORDER BY r.weight DESC
        LIMIT $k
        """
        with self._session() as session:
            result = session.run(query, audio_id=audio_text_query_id, k=k)
            return [dict(record) for record in result]

    @safe_query
    def retrieve_frame_sequence(self, concept, video):
        """
        Day 10 (updated): returns all Frame nodes for a concept IN A SPECIFIC
        VIDEO, in PRECEDES (temporal) order. Now requires `video` since
        PRECEDES chains are built per-video (a concept appearing in multiple
        videos has a SEPARATE frame sequence per video).
        """
        query = """
        MATCH path = (first:Frame {video: $video})-[:PRECEDES*0..]->(f:Frame {video: $video})
        WHERE f.concept = $concept
          AND NOT ()-[:PRECEDES]->(first)
        WITH f, length(path) AS position
        RETURN f.frame_id AS frame_id, position
        ORDER BY position
        """
        with self._session() as session:
            result = session.run(query, concept=concept, video=video)
            return [dict(record) for record in result]

    @safe_query
    def retrieve_concept_timeline(self, concept, video=None):
        """
        Answers the core cross-video query: "at what time, in which
        video(s), was this concept pointed to?" If `video` is given, scoped
        to just that video; if omitted, returns every occurrence of this
        concept ACROSS ALL VIDEOS -- e.g. every time any video pointed at
        concept "portrait", regardless of which video it was.

        Returns a list of {video, frame_id, timestamp}, ordered by video
        then timestamp.
        """
        if video:
            query = """
            MATCH (c:Concept {name: $concept})-[:HAS_FRAME]->(f:Frame {video: $video})
            RETURN f.video AS video, f.frame_id AS frame_id, f.timestamp AS timestamp
            ORDER BY f.timestamp
            """
            params = {"concept": concept, "video": video}
        else:
            query = """
            MATCH (c:Concept {name: $concept})-[:HAS_FRAME]->(f:Frame)
            RETURN f.video AS video, f.frame_id AS frame_id, f.timestamp AS timestamp
            ORDER BY f.video, f.timestamp
            """
            params = {"concept": concept}

        with self._session() as session:
            result = session.run(query, **params)
            return [dict(record) for record in result]

    @safe_query
    def retrieve_video_timeline(self, video):
        """
        Reverse direction of retrieve_concept_timeline: reconstructs the
        FULL narrative of one video -- every concept pointed to, in
        chronological order, throughout its entire length. Answers
        "what was this video actually about, moment by moment?"
        """
        query = """
        MATCH (c:Concept)-[:HAS_FRAME]->(f:Frame {video: $video})
        RETURN c.name AS concept, f.frame_id AS frame_id, f.timestamp AS timestamp
        ORDER BY f.timestamp
        """
        with self._session() as session:
            result = session.run(query, video=video)
            return [dict(record) for record in result]

    @safe_query
    def retrieve_concepts_near_timestamp(self, video, timestamp, window_seconds=2.0):
        """
        Answers "what concept(s) were being pointed to around THIS specific
        moment in THIS video?" -- e.g. scrubbing to t=73.5s in ALPHA_001 and
        asking what was on screen. `window_seconds` controls how much
        before/after timestamp counts as "near".
        """
        query = """
        MATCH (c:Concept)-[:HAS_FRAME]->(f:Frame {video: $video})
        WHERE f.timestamp >= $timestamp - $window AND f.timestamp <= $timestamp + $window
        RETURN c.name AS concept, f.frame_id AS frame_id, f.timestamp AS timestamp
        ORDER BY f.timestamp
        """
        with self._session() as session:
            result = session.run(query, video=video, timestamp=timestamp, window=window_seconds)
            return [dict(record) for record in result]

    @safe_query
    def compare_concept_across_videos(self, concept):
        """
        Per-video statistics for a given concept: how many frames, and
        average cross-modal attention confidence, in EACH video it appears
        in. Useful for spotting whether a concept is consistently detected
        across different videos, or if one video's data looks anomalous
        (e.g. much lower average confidence than the others).
        """
        query = """
        MATCH (c:Concept {name: $concept})-[:HAS_FRAME]->(f:Frame)
        OPTIONAL MATCH (c)-[:HAS_AUDIO]->(a:Audio_Text {video: f.video})
                        -[r:ATTENDS_TO_TEMPORALLY]->(f)
        RETURN f.video AS video,
               count(DISTINCT f) AS frame_count,
               avg(r.weight) AS avg_attention_weight
        ORDER BY video
        """
        with self._session() as session:
            result = session.run(query, concept=concept)
            return [dict(record) for record in result]

    # ------------------------------------------------------------------
    # NEW (senior-dev review, July 17): batched + atomic ingestion, and
    # correct "best audio instance" selection. These are ADDITIONS -- none
    # of the methods above were modified, so anything already using them
    # (test scripts, pipeline_demo.py, etc.) is completely unaffected.
    # ------------------------------------------------------------------

    def ingest_episode_fast(self, episode):
        """
        Combines two fixes at once:

        (2.1 -- performance) The old path called insert_visual_node() and
        create_attention_edge() ONCE PER FRAME -- for a 500-frame episode,
        that's 1000+ separate Neo4j round-trips. This method instead uses
        UNWIND to insert all frames' visual data in ONE query, and all
        attention edges in ONE query -- a handful of round-trips per
        episode instead of thousands.

        (2.3 -- atomicity) All of this runs inside a SINGLE Neo4j
        transaction (session.execute_write). If anything fails partway
        through, NONE of the episode is written -- no more risk of a
        half-written episode (e.g. frames present but no matching audio
        node) from a failure partway through ingestion.

        Thresholding and causal-pruning logic is IDENTICAL to the original
        create_attention_edge() -- same threshold, same tolerance -- just
        evaluated in Python before batching the writes, instead of one
        edge at a time.

        Returns (audio_id, concept, edges_created, edges_pruned) -- same
        information ingest_episode() in ingestion_core.py already prints,
        so no changes are needed anywhere that calls ingest_episode().
        """
        concept = episode["concept"]
        video = episode.get("video", "unknown_video")
        frames = episode["frames"]
        visual_patches = episode["visual_patches"]
        audio_text = episode["audio_text"]
        action = episode["action"]
        attentions = episode["attentions"]

        frame_ts_by_id = {f["frame_id"]: f["timestamp"] for f in frames}
        audio_id = f"{video}_{concept}_audio_{audio_text['timestamp']}"

        x_coords = [p["x"] for p in action["xy_coordinates_list"]]
        y_coords = [p["y"] for p in action["xy_coordinates_list"]]
        t_coords = [p["t"] for p in action["xy_coordinates_list"]]
        action_id = f"{video}_{concept}_action_{t_coords[0]}"

        visual_records = []
        for vp in visual_patches:
            visual_records.append({
                "concept": vp["concept"], "frame_id": vp["frame_id"], "video": video,
                "timestamp": frame_ts_by_id.get(vp["frame_id"]),
                "macro_id": f"{video}_{vp['concept']}_{vp['frame_id']}_macro",
                "micro_id": f"{video}_{vp['concept']}_{vp['frame_id']}_micro",
                "macro_array": vp["macro_array"], "micro_array": vp["micro_array"],
                "length": vp["length"], "width": vp["width"], "probability": vp["probability"],
                # (3.2) optional -- defaults to None so mock data (which never
                # had position data) keeps working completely unchanged.
                "bbox_x": vp.get("bbox_x"), "bbox_y": vp.get("bbox_y"),
                # (Day 5) needed to trace a retrieved patch back to its real
                # image file -- optional, defaults to None for mock data.
                "frame_name": vp.get("frame_name"),
            })

        edge_records = []
        pruned = 0
        for att in attentions:
            weight = att["weight"]
            frame_ts = frame_ts_by_id[att["frame_id"]]
            if weight <= ATTENTION_THRESHOLD:
                pruned += 1
                continue
            if frame_ts < audio_text["timestamp"] - CAUSAL_TOLERANCE_SECONDS:
                pruned += 1
                continue
            edge_records.append({
                "micro_id": f"{video}_{concept}_{att['frame_id']}_micro",
                "frame_id": att["frame_id"],
                "weight": weight,
            })

        frame_ids_in_order = [f["frame_id"] for f in frames]

        def _work(tx):
            tx.run("""
                UNWIND $records AS rec
                MERGE (c:Concept {name: rec.concept})
                MERGE (f:Frame {video: rec.video, frame_id: rec.frame_id})
                  SET f.concept = rec.concept, f.video = rec.video, f.timestamp = rec.timestamp
                MERGE (c)-[:HAS_FRAME]->(f)
                MERGE (mac:Macro_Visual {id: rec.macro_id})
                  SET mac.feature_vector = rec.macro_array, mac.concept = rec.concept, mac.video = rec.video
                MERGE (mic:Micro_Visual {id: rec.micro_id})
                  SET mic.feature_vector = rec.micro_array, mic.length = rec.length,
                      mic.width = rec.width, mic.occurrence_probability = rec.probability,
                      mic.concept = rec.concept, mic.video = rec.video,
                      mic.bbox_x = rec.bbox_x, mic.bbox_y = rec.bbox_y,
                      mic.frame_id = rec.frame_id, mic.frame_name = rec.frame_name
                MERGE (mac)-[:CONTAINS_PATCH]->(mic)
                MERGE (f)-[:HAS_MACRO]->(mac)
            """, records=visual_records)

            tx.run("""
                UNWIND range(0, size($frame_ids) - 2) AS idx
                MATCH (f1:Frame {video: $video, frame_id: $frame_ids[idx]})
                MATCH (f2:Frame {video: $video, frame_id: $frame_ids[idx + 1]})
                MERGE (f1)-[:PRECEDES]->(f2)
            """, video=video, frame_ids=frame_ids_in_order)

            tx.run("""
                MERGE (c:Concept {name: $concept})
                MERGE (a:Audio_Text {id: $audio_id})
                  SET a.embeddings_array = $embeddings_array, a.timestamp = $timestamp,
                      a.raw_text = $raw_text, a.concept = $concept, a.video = $video
                MERGE (c)-[:HAS_AUDIO]->(a)
            """, concept=concept, audio_id=audio_id,
                 embeddings_array=audio_text["embeddings_array"], timestamp=audio_text["timestamp"],
                 raw_text=audio_text.get("raw_text"), video=video)

            tx.run("""
                MERGE (c:Concept {name: $concept})
                MERGE (act:Action {id: $action_id})
                  SET act.x_coords = $x_coords, act.y_coords = $y_coords,
                      act.t_coords = $t_coords, act.concept = $concept, act.video = $video
                MERGE (c)-[:HAS_ACTION]->(act)
            """, concept=concept, action_id=action_id,
                 x_coords=x_coords, y_coords=y_coords, t_coords=t_coords, video=video)

            matched = 0
            if edge_records:
                result = tx.run("""
                    UNWIND $edges AS edge
                    MATCH (a:Audio_Text {id: $audio_id})
                    MATCH (mic:Micro_Visual {id: edge.micro_id})
                    MATCH (f:Frame {video: $video, frame_id: edge.frame_id})
                    MERGE (a)-[r1:ATTENDS_TO_SPATIALLY]->(mic)
                      SET r1.weight = edge.weight
                    MERGE (a)-[r2:ATTENDS_TO_TEMPORALLY]->(f)
                      SET r2.weight = edge.weight
                    RETURN count(*) AS matched
                """, audio_id=audio_id, edges=edge_records, video=video)
                record = result.single()
                matched = record["matched"] if record else 0
            return matched

        try:
            with self._session() as session:
                matched = session.execute_write(_work)
        except Exception as e:
            logger.error(f"ingest_episode_fast failed for concept={concept!r} video={video!r}: {e}")
            raise

        created = matched
        unmatched = len(edge_records) - matched
        if unmatched > 0:
            logger.error(
                f"ingest_episode_fast: {unmatched} attention edge(s) for concept={concept!r} "
                f"could not be matched to existing nodes -- check micro_id/audio_id consistency."
            )
        total_pruned = pruned + unmatched

        return audio_id, concept, created, total_pruned

    @safe_query
    def get_best_audio_id_for_concept(self, concept):
        """
        Fixes the "LIMIT 1 arbitrary pick" problem (2.2): a concept can have
        MULTIPLE Audio_Text instances (e.g. revisited non-contiguously in a
        video, producing separate runs -- see adapt_real_data.py's
        contiguous-run splitting). Naively picking any one via `LIMIT 1`
        can select an instance with zero surviving attention edges, making
        retrieval falsely report "no data" even though the concept has
        valid data elsewhere. This instead picks the instance with the
        MOST attention edges (ties broken by highest average edge weight).
        """
        query = """
        MATCH (a:Audio_Text {concept: $concept})
        OPTIONAL MATCH (a)-[r:ATTENDS_TO_SPATIALLY]->()
        WITH a, count(r) AS edge_count, avg(r.weight) AS avg_weight
        RETURN a.id AS audio_id, edge_count, avg_weight
        ORDER BY edge_count DESC, avg_weight DESC
        LIMIT 1
        """
        with self._session() as session:
            result = session.run(query, concept=concept)
            record = result.single()
            return record["audio_id"] if record else None