from __future__ import annotations

from dataclasses import dataclass

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from config import PipelineConfig


@dataclass(frozen=True)
class PageRankResult:
    """Result wrapper for rank output plus iteration count."""
    ranks: DataFrame
    iterations: int


def _run_graphframes_pagerank(vertices: DataFrame, edges: DataFrame, config: PipelineConfig) -> DataFrame:
    """Run PageRank using GraphFrames when available."""
    from graphframes import GraphFrame  # type: ignore[import-not-found]

    graph = GraphFrame(vertices, edges)
    result = graph.pageRank(resetProbability=1.0 - config.damping, maxIter=config.max_iter)
    return result.vertices.select(F.col("id"), F.col("pagerank"))


def _run_custom_pagerank(spark: SparkSession, vertices: DataFrame, edges: DataFrame, config: PipelineConfig) -> PageRankResult:
    """Run a pure-Spark PageRank fallback with dangling-node handling."""
    vertices = vertices.select("id").distinct().cache()
    edges = edges.select("src", "dst").dropDuplicates(["src", "dst"]).cache()

    vertex_count = vertices.count()
    if vertex_count == 0:
        empty = spark.createDataFrame([], schema="id string, pagerank double")
        return PageRankResult(ranks=empty, iterations=0)

    # Initialize each vertex with equal probability mass.
    ranks = vertices.withColumn("pagerank", F.lit(1.0 / vertex_count)).cache()
    # Precompute out-degree once; reused every iteration.
    out_degree = edges.groupBy("src").agg(F.count(F.lit(1)).alias("out_degree")).cache()
    damping = F.lit(config.damping)
    base_rank = F.lit((1.0 - config.damping) / vertex_count)

    iteration = 0
    while iteration < config.max_iter:
        iteration += 1

        # Attach out-degree so each node can split its score across outgoing edges.
        ranks_with_degree = ranks.join(out_degree, ranks.id == out_degree.src, "left").select(
            ranks.id.alias("id"),
            ranks.pagerank.alias("pagerank"),
            F.coalesce(F.col("out_degree"), F.lit(0)).cast("double").alias("out_degree"),
        )

        # Dangling mass is redistributed uniformly to all nodes each round.
        dangling_mass = ranks_with_degree.where(F.col("out_degree") == 0).agg(F.coalesce(F.sum("pagerank"), F.lit(0.0)).alias("mass")).collect()[0]["mass"]

        # Sum incoming contributions for each destination vertex.
        contributions = (
            edges.join(ranks_with_degree, edges.src == ranks_with_degree.id, "left")
            .where(F.col("out_degree") > 0)
            .select(edges.dst.alias("id"), (F.col("pagerank") / F.col("out_degree")).alias("contribution"))
            .groupBy("id")
            .agg(F.sum("contribution").alias("incoming_rank"))
        )

        # Apply PageRank update equation with teleportation and dangling redistribution.
        updated = (
            vertices.join(contributions, "id", "left")
            .fillna(0.0, subset=["incoming_rank"])
            .withColumn("pagerank", base_rank + damping * (F.col("incoming_rank") + F.lit(dangling_mass / vertex_count)))
            .select("id", "pagerank")
            .cache()
        )

        # Measure max rank change to support convergence stopping.
        delta = (
            ranks.select(F.col("id"), F.col("pagerank").alias("old_pagerank"))
            .join(updated.select(F.col("id"), F.col("pagerank").alias("new_pagerank")), "id")
            .select(F.abs(F.col("old_pagerank") - F.col("new_pagerank")).alias("delta"))
            .agg(F.max("delta").alias("max_delta"))
            .collect()[0]["max_delta"]
        )

        ranks.unpersist()
        # Materialize each iteration to prevent Spark plan lineage from exploding.
        ranks = updated.localCheckpoint(eager=True)
        if delta is not None and delta < config.tolerance:
            break

    return PageRankResult(ranks=ranks, iterations=iteration)


def run_pagerank(spark: SparkSession, vertices: DataFrame, edges: DataFrame, config: PipelineConfig) -> DataFrame:
    """Run PageRank via GraphFrames when requested, else use Spark fallback."""
    if config.use_graphframes:
        try:
            return _run_graphframes_pagerank(vertices, edges, config)
        except Exception:
            # Fallback keeps the pipeline usable on machines without GraphFrames.
            pass

    return _run_custom_pagerank(spark, vertices, edges, config).ranks