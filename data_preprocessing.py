from __future__ import annotations

import os
import shutil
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

    if id_column is None and "_c0" in df.columns:
        # Raw YouTube format fallback: _c0=id, _c3=category, _c5=views
        id_column = "_c0"
        views_column = "_c5" if "_c5" in df.columns else views_column
        category_column = "_c3" if "_c3" in df.columns else category_column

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

    if (src_column is None or dst_column is None) and "_c0" in df.columns:
        # Raw YouTube format fallback: _c0 is source id, related ids start at _c9.
        related_columns = [
            column
            for column in df.columns
            if column.startswith("_c") and column[2:].isdigit() and int(column[2:]) >= 9
        ]
        if not related_columns:
            raise ValueError("Raw edge dataset does not contain related video columns")

        exploded = df.select(
            F.col("_c0").cast(T.StringType()).alias("src"),
            F.explode(F.array(*[F.col(column).cast(T.StringType()) for column in related_columns])).alias("dst"),
        )
        return (
            exploded.where(F.col("src").isNotNull() & F.col("dst").isNotNull() & (F.col("src") != F.col("dst")))
            .dropDuplicates(["src", "dst"])
        )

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


def _resolve_input_files(path: Path, exclude_filename: str | None = None) -> list[str]:
    """Resolve file inputs for Spark readers, optionally excluding one filename."""
    if path.is_file():
        return [str(path)]
    if not path.exists():
        raise FileNotFoundError(f"Input path does not exist: {path}")

    files = sorted(
        item for item in path.iterdir() if item.is_file() and (exclude_filename is None or item.name != exclude_filename)
    )
    if not files:
        raise ValueError(f"No readable input files found in: {path}")
    return [str(item) for item in files]


def load_raw_dataset(spark: SparkSession, path: str, format_hint: str | None = None, exclude_pattern: str | None = None) -> DataFrame:
    """Load raw data from csv/json/parquet with automatic format detection.

    Args:
        spark: SparkSession instance
        path: Path to file or directory to load
        format_hint: Optional format ('csv', 'json', 'parquet'); auto-detected if omitted
        exclude_pattern: Optional regex pattern for files to exclude (e.g., 'log\\.txt' to skip log files)
    """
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
    input_files = _resolve_input_files(input_path, exclude_filename=exclude_pattern)
    if file_format == "csv":
        raw_txt_mode = all(Path(file).suffix.lower() == ".txt" for file in input_files)
        if raw_txt_mode:
            return reader.option("header", False).option("sep", "\t").option("inferSchema", False).csv(input_files)
        return reader.option("header", True).option("inferSchema", True).csv(input_files)
    if file_format == "json":
        return reader.json(input_files)
    if file_format == "parquet":
        return reader.parquet(input_files)
    raise ValueError(f"Unsupported dataset format: {file_format}")


def build_sample_videos(spark: SparkSession) -> DataFrame:
    """Build a small metadata dataset that resembles the crawl's value patterns."""
    rows = [
        ("dMH0bHeiRNg", 42513417, "Music"),
        ("0XxI-hvPRRA", 20282464, "Entertainment"),
        ("1dmVU08zVpA", 16087899, "Sports"),
        ("RB-wUgnyGv0", 15712924, "UNA"),
        ("QjA5faZF1A8", 15256922, "Comedy"),
        ("pv5zWaTEVkI", 11672017, "Music"),
        ("vr3x_RRJdd4", 10786529, "Sports"),
        ("lsO6D1rwrKc", 10334975, "Film & Animation"),
        ("5P6UU6m3cqk", 10107491, "Entertainment"),
        ("8bbTtPL1jRs", 9579911, "Autos & Vehicles"),
        ("_BuRwH59oAo", 9566609, "Comedy"),
        ("aRNzWyD7C9o", 8825788, "UNA"),
        ("ixsZy2425eY", 7456875, "Sports"),
        ("RUCZJVJ_M8o", 6952767, "Music"),
        ("nypYVhnGbcQ", 61824, "Sports"),
        ("9nbeqmXEbj8", 2073, "Autos & Vehicles"),
        ("22uYDgZXoJQ", 302, "Entertainment"),
        ("Sv-Z-tCoORk", 7170, "Sports"),
    ]
    return spark.createDataFrame(rows, schema=["id", "views", "category"])


def build_sample_edges(spark: SparkSession) -> DataFrame:
    """Build a compact directed graph with hub, chain, and dangling behaviors."""
    rows = [
        ("dMH0bHeiRNg", "0XxI-hvPRRA"),
        ("dMH0bHeiRNg", "1dmVU08zVpA"),
        ("dMH0bHeiRNg", "QjA5faZF1A8"),
        ("0XxI-hvPRRA", "dMH0bHeiRNg"),
        ("0XxI-hvPRRA", "pv5zWaTEVkI"),
        ("1dmVU08zVpA", "vr3x_RRJdd4"),
        ("1dmVU08zVpA", "lsO6D1rwrKc"),
        ("RB-wUgnyGv0", "QjA5faZF1A8"),
        ("RB-wUgnyGv0", "5P6UU6m3cqk"),
        ("QjA5faZF1A8", "_BuRwH59oAo"),
        ("pv5zWaTEVkI", "dMH0bHeiRNg"),
        ("pv5zWaTEVkI", "5P6UU6m3cqk"),
        ("vr3x_RRJdd4", "dMH0bHeiRNg"),
        ("lsO6D1rwrKc", "5P6UU6m3cqk"),
        ("5P6UU6m3cqk", "8bbTtPL1jRs"),
        ("8bbTtPL1jRs", "_BuRwH59oAo"),
        ("_BuRwH59oAo", "RUCZJVJ_M8o"),
        ("aRNzWyD7C9o", "RUCZJVJ_M8o"),
        ("ixsZy2425eY", "dMH0bHeiRNg"),
        ("RUCZJVJ_M8o", "0XxI-hvPRRA"),
        ("nypYVhnGbcQ", "Sv-Z-tCoORk"),
        ("nypYVhnGbcQ", "9nbeqmXEbj8"),
        ("Sv-Z-tCoORk", "22uYDgZXoJQ"),
        ("9nbeqmXEbj8", "22uYDgZXoJQ"),
        ("22uYDgZXoJQ", "dMH0bHeiRNg"),
    ]
    return spark.createDataFrame(rows, schema=["src", "dst"])


def write_parquet(df: DataFrame, path: Path) -> None:
    """Write a DataFrame to parquet, replacing any existing output."""
    if os.name != "nt":
        df.write.mode("overwrite").parquet(str(path))
        return

    import pyarrow as pa
    import pyarrow.parquet as pq

    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)
    pdf = df.toPandas()
    table = pa.Table.from_pandas(pdf, preserve_index=False)
    pq.write_table(table, path / "part-00000.parquet")