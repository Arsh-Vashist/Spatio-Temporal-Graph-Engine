"""
compare_fusion_vs_original.py
--------------------------------
(3.1) Compares YOUR probabilistic fusion (compute_fused_belief -- Bayesian
odds combination of visual occurrence_probability + attention weight)
against the real dataset's OWN pre-computed confidence, scores.final.

Note: attention_weight on every ATTENDS_TO_SPATIALLY edge already IS
scores.final (that's exactly what adapt_real_data.py maps it from) -- so
this compares `fused_belief` against `weight` on the SAME edges, across
EVERY edge in the graph, not just top-1-per-concept like the earlier
disagreement-rate test. This gives a much more precise, continuous
comparison (correlation + mean difference) instead of a blunt yes/no.
"""

import matplotlib.pyplot as plt
from graph_api import GraphIntegrationAPI


def pearson_correlation(xs, ys):
    """Pure-Python Pearson correlation coefficient -- no extra dependency needed."""
    n = len(xs)
    mean_x, mean_y = sum(xs) / n, sum(ys) / n
    cov = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    std_x = sum((x - mean_x) ** 2 for x in xs) ** 0.5
    std_y = sum((y - mean_y) ** 2 for y in ys) ** 0.5
    if std_x == 0 or std_y == 0:
        return None
    return cov / (std_x * std_y)


def main():
    api = GraphIntegrationAPI(uri="neo4j://127.0.0.1:7687", user="neo4j",
                               password="77777777", database="realdata")
    api.verify_connection()

    with api._session() as session:
        concepts = [r["name"] for r in session.run("MATCH (c:Concept) RETURN c.name AS name")]

    print(f"Computing fused belief for {len(concepts)} concepts...")
    for concept in concepts:
        api.compute_fused_belief(concept)

    with api._session() as session:
        result = session.run("""
            MATCH (a:Audio_Text)-[r:ATTENDS_TO_SPATIALLY]->(mic:Micro_Visual)
            WHERE r.fused_belief IS NOT NULL
            RETURN a.concept AS concept, r.weight AS original_score, r.fused_belief AS fused_belief
        """)
        rows = [dict(record) for record in result]

    if not rows:
        print("No edges with fused_belief found -- did compute_fused_belief() run successfully?")
        api.close()
        return

    original_scores = [r["original_score"] for r in rows]
    fused_scores = [r["fused_belief"] for r in rows]
    diffs = [abs(o - f) for o, f in zip(original_scores, fused_scores)]

    corr = pearson_correlation(original_scores, fused_scores)
    mean_diff = sum(diffs) / len(diffs)
    max_diff = max(diffs)

    print(f"\n=== SUMMARY ({len(rows)} edges compared) ===")
    print(f"Pearson correlation (their score vs your fused belief): {corr:.3f}" if corr is not None
          else "Pearson correlation: undefined (no variance in one of the series)")
    print(f"Mean absolute difference: {mean_diff:.4f}")
    print(f"Max absolute difference: {max_diff:.4f}")

    print(f"\nInterpretation guide:")
    print(f"  correlation > 0.7  -> the two methods largely agree numerically")
    print(f"  correlation 0.3-0.7 -> partial agreement, worth discussing which signal to trust more")
    print(f"  correlation < 0.3  -> the methods are capturing meaningfully different information")

    # Scatter plot: their score (x) vs your fused belief (y), with y=x reference line
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(original_scores, fused_scores, alpha=0.5, s=20)
    ax.plot([0, 1], [0, 1], "r--", label="y = x (perfect agreement)")
    ax.set_xlabel("Their scores.final")
    ax.set_ylabel("Your fused_belief")
    ax.set_title(f"Fusion Comparison ({len(rows)} edges, r={corr:.3f})" if corr is not None
                 else "Fusion Comparison")
    ax.legend()
    plt.tight_layout()
    plt.savefig("fusion_comparison_scatter.png", dpi=150)
    print("\nSaved fusion_comparison_scatter.png")

    api.close()


if __name__ == "__main__":
    main()