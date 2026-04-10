from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PipelineConfig:
    """Central runtime settings for preprocessing, ranking, and reporting."""
    output_dir: str = "data/processed"
    top_k: int = 10
    damping: float = 0.85
    max_iter: int = 20
    tolerance: float = 1e-6
    use_graphframes: bool = False