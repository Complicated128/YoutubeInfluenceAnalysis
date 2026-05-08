from __future__ import annotations

from pathlib import Path

from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.window import Window


def _add_positions(df: DataFrame, order_columns: list[F.Column], position_column: str) -> DataFrame:
    """Add a 1-based position column using a deterministic global sort."""
    ordered = df.orderBy(*order_columns)
    rows_with_position = ordered.rdd.zipWithIndex().map(lambda item: tuple(item[0]) + (item[1] + 1,))
    schema = ordered.schema.add(position_column, "long")
    return ordered.sparkSession.createDataFrame(rows_with_position, schema=schema)


def compare_influence_to_views(videos: DataFrame, ranks: DataFrame) -> DataFrame:
    """Join rank scores with metadata and compute rank positions for comparison."""
    # Keep all videos and fill missing scores so disconnected videos remain visible.
    combined = videos.join(ranks, "id", "left").fillna(0.0, subset=["pagerank"])
    ranked = _add_positions(combined, [F.col("pagerank").desc(), F.col("id")], "page_rank_position")
    ranked = _add_positions(ranked, [F.col("views").desc(), F.col("id")], "view_position")
    return ranked.withColumn("position_gap", F.col("view_position") - F.col("page_rank_position"))


def top_k_by_pagerank(ranked_videos: DataFrame, k: int) -> DataFrame:
    """Return the top-k rows sorted by PageRank, then views/id as tie-breakers."""
    return ranked_videos.orderBy(F.col("pagerank").desc(), F.col("views").desc(), F.col("id")).limit(k)


def summarize_rank_correlation(ranked_videos: DataFrame) -> DataFrame:
    """Compute simple correlation summaries between popularity and influence."""
    ranked = _add_positions(ranked_videos, [F.col("pagerank").desc(), F.col("id")], "page_rank_position")
    ranked = _add_positions(ranked, [F.col("views").desc(), F.col("id")], "view_position")
    return ranked.agg(
        F.corr("pagerank", "views").alias("pearson_rank_to_views"),
        F.corr("page_rank_position", "view_position").alias("spearman_proxy"),
    )


def plot_pagerank_vs_views(top_videos: DataFrame, output_path: Path) -> None:
    """Save a scatter plot comparing PageRank and views for the selected videos."""
    pdf = (
        top_videos.select("id", "views", "pagerank")
        .orderBy(F.col("pagerank").desc(), F.col("views").desc(), F.col("id"))
        .toPandas()
    )
    if pdf.empty:
        return

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    max_rank = float(pdf["pagerank"].max()) if not pdf["pagerank"].empty else 0.0
    sizes = 120 if max_rank <= 0 else 120 + (pdf["pagerank"] / max_rank) * 380

    figure, axis = plt.subplots(figsize=(10, 7))
    axis.scatter(
        pdf["views"],
        pdf["pagerank"],
        s=sizes,
        alpha=0.8,
        color="#0f766e",
        edgecolors="white",
        linewidths=0.8,
    )

    for row in pdf.itertuples(index=False):
        axis.annotate(
            row.id,
            (row.views, row.pagerank),
            textcoords="offset points",
            xytext=(6, 6),
            fontsize=8,
        )

    axis.set_title("PageRank vs Views for Top Videos")
    axis.set_xlabel("Views")
    axis.set_ylabel("PageRank")
    axis.grid(True, linestyle="--", alpha=0.3)
    figure.tight_layout()
    figure.savefig(output_path, dpi=200)
    plt.close(figure)