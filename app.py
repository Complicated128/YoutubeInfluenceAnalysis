from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

from pyspark.sql import SparkSession

from analysis import compare_influence_to_views, top_k_by_pagerank
from config import PipelineConfig
from data_preprocessing import (
	build_sample_edges,
	build_sample_videos,
	load_raw_dataset,
	preprocess_edges,
	preprocess_videos,
	write_parquet,
)
from graph_builder import build_graph_inputs
from pagerank_engine import run_pagerank


def parse_args() -> argparse.Namespace:
	"""Define CLI arguments for the full pipeline run."""
	parser = argparse.ArgumentParser(description="YouTube influence analysis with PageRank")
	parser.add_argument("--metadata", help="Path to the raw metadata dataset")
	parser.add_argument("--edges", help="Path to the raw related-video edges dataset")
	parser.add_argument("--metadata-format", choices=["csv", "json", "parquet"], help="Optional explicit metadata format")
	parser.add_argument("--edges-format", choices=["csv", "json", "parquet"], help="Optional explicit edges format")
	parser.add_argument("--output-dir", default="data/processed", help="Directory for processed outputs")
	parser.add_argument("--top-k", type=int, default=10, help="Number of top videos to display")
	parser.add_argument("--damping", type=float, default=0.85, help="PageRank damping factor")
	parser.add_argument("--max-iter", type=int, default=20, help="Maximum PageRank iterations")
	parser.add_argument("--tolerance", type=float, default=1e-6, help="Convergence threshold for PageRank")
	parser.add_argument("--use-graphframes", action="store_true", help="Prefer GraphFrames if installed")
	parser.add_argument("--sample-data", action="store_true", help="Run against a built-in sample graph")
	return parser.parse_args()


def create_spark_session() -> SparkSession:
	"""Create a local Spark session and configure checkpointing for iterative jobs."""
	spark = (
		SparkSession.builder.appName("YouTubeInfluenceAnalysis")
		.master("local[*]")
		.config("spark.sql.shuffle.partitions", "4")
		.getOrCreate()
	)
	# The custom PageRank implementation is iterative; checkpointing limits plan lineage growth.
	spark.sparkContext.setCheckpointDir(tempfile.mkdtemp(prefix="youtube-pagerank-checkpoints-"))
	return spark


def main() -> None:
	"""Run preprocessing, graph construction, PageRank, and analysis in sequence."""
	args = parse_args()
	config = PipelineConfig(
		output_dir=args.output_dir,
		top_k=args.top_k,
		damping=args.damping,
		max_iter=args.max_iter,
		tolerance=args.tolerance,
		use_graphframes=args.use_graphframes,
	)

	spark = create_spark_session()
	output_dir = Path(config.output_dir)
	output_dir.mkdir(parents=True, exist_ok=True)

	try:
		# Use in-memory sample data when requested or when raw paths are not provided.
		if args.sample_data or not args.metadata or not args.edges:
			raw_videos = build_sample_videos(spark)
			raw_edges = build_sample_edges(spark)
		else:
			raw_videos = load_raw_dataset(spark, args.metadata, args.metadata_format)
			raw_edges = load_raw_dataset(spark, args.edges, args.edges_format)

		# Normalize source schemas before graph processing.
		videos = preprocess_videos(raw_videos)
		edges = preprocess_edges(raw_edges)
		graph = build_graph_inputs(videos, edges)

		# Persist clean intermediates so downstream stages can be rerun quickly.
		write_parquet(videos, output_dir / "videos.parquet")
		write_parquet(edges, output_dir / "edges.parquet")

		# Compute structural influence and compare it to popularity.
		ranks = run_pagerank(spark, graph.vertices, graph.edges, config)
		ranked_videos = compare_influence_to_views(videos, ranks)
		top_k = top_k_by_pagerank(ranked_videos, config.top_k)

		write_parquet(ranks, output_dir / "pagerank.parquet")
		write_parquet(top_k, output_dir / "top_k.parquet")

		print("Top videos by PageRank")
		top_k.show(config.top_k, truncate=False)
		print("Influence vs views summary")
		ranked_videos.select("id", "views", "pagerank", "page_rank_position", "view_position").show(config.top_k, truncate=False)
	finally:
		spark.stop()


if __name__ == "__main__":
	main()
