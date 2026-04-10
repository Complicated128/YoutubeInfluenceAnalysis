from __future__ import annotations

from dataclasses import dataclass

from pyspark.sql import DataFrame
from pyspark.sql import functions as F


@dataclass(frozen=True)
class GraphInputs:
    """Container for vertex and edge DataFrames used by PageRank."""
    vertices: DataFrame
    edges: DataFrame


def build_graph_inputs(videos: DataFrame, edges: DataFrame) -> GraphInputs:
    """Build a clean graph from video metadata and relationship edges."""
    # Start with explicit video ids from metadata.
    vertices_from_videos = videos.select(F.col("id")).distinct()
    # Also include ids that only appear in edges so graph traversal is complete.
    vertices_from_edges = edges.select(F.col("src").alias("id")).union(edges.select(F.col("dst").alias("id"))).distinct()
    # Cache because vertices/edges are reused across iterative ranking steps.
    vertices = vertices_from_videos.union(vertices_from_edges).distinct().cache()
    cleaned_edges = edges.select("src", "dst").dropDuplicates(["src", "dst"]).cache()
    return GraphInputs(vertices=vertices, edges=cleaned_edges)