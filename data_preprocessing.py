from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql import types as T


def _first_existing_column(columns: Iterable[str], candidates: list[str]) -> Optional[str]:
    """Return the first matching column name from a list of expected aliases."""
    lookup = {column.lower(): column for column in columns}
    for candidate in candidates:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]
    return None


def _standardize_videos(df: DataFrame) -> DataFrame:
    """Normalize video metadata to a stable schema: id, views, category."""
    # Support multiple possible raw column names so different datasets can be loaded.
    id_column = _first_existing_column(df.columns, ["id", "video_id", "videoid"])
    views_column = _first_existing_column(df.columns, ["views", "view_count", "viewcount"])
    category_column = _first_existing_column(df.columns, ["category", "video_category"])

    if id_column is None:
        raise ValueError("Video dataset must contain an ID column")

    # Force output types so later Spark jobs get predictable schemas.
    result = df.select(
        F.col(id_column).cast(T.StringType()).alias("id"),
        F.col(views_column).cast(T.LongType()).alias("views") if views_column else F.lit(None).cast(T.LongType()).alias("views"),
        F.col(category_column).cast(T.StringType()).alias("category") if category_column else F.lit(None).cast(T.StringType()).alias("category"),
    )
    return (
        # Keep one row per video id and default missing views to 0 for downstream math.
        result.where(F.col("id").isNotNull())
        .dropDuplicates(["id"])
        .withColumn("views", F.coalesce(F.col("views"), F.lit(0)).cast(T.LongType()))
    )


def _standardize_edges(df: DataFrame) -> DataFrame:
    """Normalize relationship data to directed edges: src -> dst."""
    src_column = _first_existing_column(df.columns, ["src", "source", "video_id", "from"])
    dst_column = _first_existing_column(df.columns, ["dst", "dest", "destination", "related_video_id", "to"])

    if src_column is None or dst_column is None:
        raise ValueError("Edge dataset must contain source and destination columns")

    result = df.select(
        F.col(src_column).cast(T.StringType()).alias("src"),
        F.col(dst_column).cast(T.StringType()).alias("dst"),
    )
    # Remove nulls, self-loops, and duplicates before graph construction.
    return result.where(F.col("src").isNotNull() & F.col("dst").isNotNull() & (F.col("src") != F.col("dst"))).dropDuplicates(["src", "dst"])


def preprocess_videos(df: DataFrame) -> DataFrame:
    """Preprocess and cache cleaned video metadata."""
    return _standardize_videos(df).cache()


def preprocess_edges(df: DataFrame) -> DataFrame:
    """Preprocess and cache cleaned edge relationships."""
    return _standardize_edges(df).cache()


def load_raw_dataset(spark: SparkSession, path: str, format_hint: str | None = None) -> DataFrame:
    """Load raw data from csv/json/parquet with automatic format detection."""
    input_path = Path(path)
    file_format = format_hint
    if file_format is None:
        suffix = input_path.suffix.lower()
        if suffix == ".json":
            file_format = "json"
        elif suffix == ".parquet":
            file_format = "parquet"
        else:
            file_format = "csv"

    reader = spark.read
    if file_format == "csv":
        return reader.option("header", True).option("inferSchema", True).csv(path)
    if file_format == "json":
        return reader.json(path)
    if file_format == "parquet":
        return reader.parquet(path)
    raise ValueError(f"Unsupported dataset format: {file_format}")


def build_sample_videos(spark: SparkSession) -> DataFrame:
    """Build a tiny metadata dataset for local smoke testing."""
    rows = [
        ("v1", 1000, "music"),
        ("v2", 2500, "music"),
        ("v3", 700, "education"),
        ("v4", 1800, "education"),
        ("v5", 4200, "sports"),
    ]
    return spark.createDataFrame(rows, schema=["id", "views", "category"])


def build_sample_edges(spark: SparkSession) -> DataFrame:
    """Build a tiny directed graph for local smoke testing."""
    rows = [
        ("v1", "v2"),
        ("v1", "v3"),
        ("v2", "v3"),
        ("v2", "v4"),
        ("v3", "v4"),
        ("v4", "v5"),
        ("v5", "v2"),
    ]
    return spark.createDataFrame(rows, schema=["src", "dst"])


def write_parquet(df: DataFrame, path: Path) -> None:
    """Write a DataFrame to parquet, replacing any existing output."""
    df.write.mode("overwrite").parquet(str(path))