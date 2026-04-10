from __future__ import annotations

from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.window import Window


def compare_influence_to_views(videos: DataFrame, ranks: DataFrame) -> DataFrame:
    """Join rank scores with metadata and compute rank positions for comparison."""
    # Keep all videos and fill missing scores so disconnected videos remain visible.
    combined = videos.join(ranks, "id", "left").fillna(0.0, subset=["pagerank"])
    rank_window = Window.orderBy(F.col("pagerank").desc(), F.col("id"))
    views_window = Window.orderBy(F.col("views").desc(), F.col("id"))

    return (
        combined.withColumn("page_rank_position", F.row_number().over(rank_window))
        .withColumn("view_position", F.row_number().over(views_window))
        .withColumn("position_gap", F.col("view_position") - F.col("page_rank_position"))
    )


def top_k_by_pagerank(ranked_videos: DataFrame, k: int) -> DataFrame:
    """Return the top-k rows sorted by PageRank, then views/id as tie-breakers."""
    return ranked_videos.orderBy(F.col("pagerank").desc(), F.col("views").desc(), F.col("id")).limit(k)


def summarize_rank_correlation(ranked_videos: DataFrame) -> DataFrame:
    """Compute simple correlation summaries between popularity and influence."""
    rank_window = Window.orderBy(F.col("pagerank").desc(), F.col("id"))
    views_window = Window.orderBy(F.col("views").desc(), F.col("id"))
    ranked = (
        ranked_videos.withColumn("page_rank_position", F.row_number().over(rank_window))
        .withColumn("view_position", F.row_number().over(views_window))
    )
    return ranked.agg(
        F.corr("pagerank", "views").alias("pearson_rank_to_views"),
        F.corr("page_rank_position", "view_position").alias("spearman_proxy"),
    )