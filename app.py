from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from pyspark.sql import SparkSession

from analysis import compare_influence_to_views, plot_pagerank_vs_views, top_k_by_pagerank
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


def _parquet_output_exists(path: Path) -> bool:
	"""Check that Spark wrote a parquet directory with at least one visible file."""
	return path.exists() and any(item.is_file() and not item.name.startswith(".") for item in path.iterdir())


def print_processing_summary(summary: dict[str, int | bool | str]) -> None:
	"""Print only the statistics used to judge whether processing succeeded."""
	print("Processing summary")
	print(f"status: {'success' if summary['success'] else 'failed'}")
	print("success criteria: all counts are greater than zero and every expected parquet output directory exists")
	for key in [
		"raw_videos_rows",
		"raw_edges_rows",
		"cleaned_videos_rows",
		"cleaned_edges_rows",
		"graph_vertices_rows",
		"graph_edges_rows",
		"pagerank_rows",
		"top_k_rows",
		"comparison_rows",
	]:
		print(f"{key}: {summary[key]}")
	print(f"output_dir: {summary['output_dir']}")
	print(f"videos_output_written: {summary['videos_output_written']}")
	print(f"edges_output_written: {summary['edges_output_written']}")
	print(f"pagerank_output_written: {summary['pagerank_output_written']}")
	print(f"top_k_output_written: {summary['top_k_output_written']}")
	print(f"comparison_output_written: {summary['comparison_output_written']}")
	print(f"comparison_plot_written: {summary['comparison_plot_written']}")


def parse_args() -> argparse.Namespace:
	"""Define CLI arguments for the full pipeline run."""
	parser = argparse.ArgumentParser(description="YouTube influence analysis with PageRank")
	parser.add_argument("--metadata", help="Path to the raw metadata dataset")
	parser.add_argument("--edges", help="Path to the raw related-video edges dataset")
	parser.add_argument("--metadata-format", choices=["csv", "json", "parquet"], help="Optional explicit metadata format")
	parser.add_argument("--edges-format", choices=["csv", "json", "parquet"], help="Optional explicit edges format")
	parser.add_argument("--output-dir", default="processed", help="Directory for processed outputs")
	parser.add_argument("--top-k", type=int, default=10, help="Number of top videos to display")
	parser.add_argument("--damping", type=float, default=0.85, help="PageRank damping factor")
	parser.add_argument("--max-iter", type=int, default=20, help="Maximum PageRank iterations")
	parser.add_argument("--tolerance", type=float, default=1e-6, help="Convergence threshold for PageRank")
	parser.add_argument("--comparison-k", type=int, default=20, help="Number of top PageRank videos to compare against views")
	parser.add_argument("--use-graphframes", action="store_true", help="Prefer GraphFrames if installed")
	parser.add_argument("--sample-data", action="store_true", help="Run against a built-in sample graph")
	return parser.parse_args()


def create_spark_session() -> SparkSession:
	"""Create a local Spark session and configure checkpointing for iterative jobs."""
	os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")
	os.environ["PYSPARK_DRIVER_PYTHON"] = os.environ.get("PYSPARK_DRIVER_PYTHON", sys.executable)
	os.environ["PYSPARK_PYTHON"] = os.environ.get("PYSPARK_PYTHON", sys.executable)
	spark = (
		SparkSession.builder.appName("YouTubeInfluenceAnalysis")
		.master("local[*]")
		.config("spark.driver.host", "127.0.0.1")
		.config("spark.driver.bindAddress", "127.0.0.1")
		.config("spark.driver.memory", "4g")
		.config("spark.executor.memory", "4g")
		.config("spark.executorEnv.PYSPARK_PYTHON", os.environ["PYSPARK_PYTHON"])
		.config("spark.sql.execution.arrow.pyspark.enabled", "false")
		.config("spark.sql.adaptive.enabled", "false")
		.config("spark.sql.shuffle.partitions", "32")
		.getOrCreate()
	)
	spark.sparkContext.setLogLevel("ERROR")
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
			# Skip log.txt files when loading data directories (they are diagnostic only)
			exclude_logs = "log.txt"
			raw_videos = load_raw_dataset(spark, args.metadata, args.metadata_format, exclude_pattern=exclude_logs)
			raw_edges = load_raw_dataset(spark, args.edges, args.edges_format, exclude_pattern=exclude_logs)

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
		comparison_top_k = top_k_by_pagerank(ranked_videos, args.comparison_k)

		write_parquet(ranks, output_dir / "pagerank.parquet")
		write_parquet(top_k, output_dir / "top_k.parquet")
		comparison_output_path = output_dir / f"pagerank_vs_views_top{args.comparison_k}.parquet"
		comparison_plot_path = output_dir / f"pagerank_vs_views_top{args.comparison_k}.png"
		write_parquet(comparison_top_k, comparison_output_path)
		plot_pagerank_vs_views(comparison_top_k, comparison_plot_path)

		raw_videos_rows = raw_videos.count()
		raw_edges_rows = raw_edges.count()
		videos_rows = videos.count()
		edges_rows = edges.count()
		graph_vertices_rows = graph.vertices.count()
		graph_edges_rows = graph.edges.count()
		ranks_rows = ranks.count()
		top_k_rows = top_k.count()
		comparison_rows = comparison_top_k.count()
		videos_output_written = _parquet_output_exists(output_dir / "videos.parquet")
		edges_output_written = _parquet_output_exists(output_dir / "edges.parquet")
		pagerank_output_written = _parquet_output_exists(output_dir / "pagerank.parquet")
		top_k_output_written = _parquet_output_exists(output_dir / "top_k.parquet")
		comparison_output_written = _parquet_output_exists(comparison_output_path)
		comparison_plot_written = comparison_plot_path.exists()
		print_processing_summary(
			{
				"success": (
					raw_videos_rows > 0
					and raw_edges_rows > 0
					and videos_rows > 0
					and edges_rows > 0
					and graph_vertices_rows > 0
					and graph_edges_rows > 0
					and ranks_rows > 0
					and top_k_rows > 0
					and comparison_rows > 0
					and videos_output_written
					and edges_output_written
					and pagerank_output_written
					and top_k_output_written
					and comparison_output_written
					and comparison_plot_written
				),
				"raw_videos_rows": raw_videos_rows,
				"raw_edges_rows": raw_edges_rows,
				"cleaned_videos_rows": videos_rows,
				"cleaned_edges_rows": edges_rows,
				"graph_vertices_rows": graph_vertices_rows,
				"graph_edges_rows": graph_edges_rows,
				"pagerank_rows": ranks_rows,
				"top_k_rows": top_k_rows,
				"comparison_rows": comparison_rows,
				"output_dir": str(output_dir),
				"videos_output_written": videos_output_written,
				"edges_output_written": edges_output_written,
				"pagerank_output_written": pagerank_output_written,
				"top_k_output_written": top_k_output_written,
				"comparison_output_written": comparison_output_written,
				"comparison_plot_written": comparison_plot_written,
			}
		)
	finally:
		spark.stop()


if __name__ == "__main__":
	main()
