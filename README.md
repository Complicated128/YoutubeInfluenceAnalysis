# 📊 YouTube Influence Analysis with PageRank (PySpark)

## 🧠 Project Overview
Popularity (e.g., views) does not fully capture influence in video networks like YouTube.

A video can be influential if it occupies a central position in the related-video graph, even if it does not have the highest views.

This project models the YouTube dataset as a directed graph and applies the PageRank algorithm using PySpark to identify influential videos. We then compare structural influence vs raw popularity using statistical analysis.

---

## ❓ Problem
View count measures popularity, but it does not always measure network influence.

In a related-video graph, a video can become influential by being connected to other important videos, even when its own views are moderate.

The problem addressed in this project is:
- How do we identify truly influential YouTube videos from graph structure, not just raw view totals?

---

## 🚀 Quick Start / How to Run

### Prerequisites
- Python 3.8+
- PySpark 3.5.0+
- pandas, matplotlib

### Installation

1. **Clone or navigate to the project directory:**
  ```bash
  cd YoutubeInfluenceAnalysis
  ```

2. **Install dependencies:**
  ```bash
  pip install -r requirements.txt
  ```

3. **Open the notebook:**
   ```bash
   jupyter notebook all_data.ipynb
   ```

   The notebook automatically discovers the repository root, so it can be run from a fresh clone without editing any paths.

4. **(Optional) Install GraphFrames for optimized PageRank:**
  ```bash
  pip install graphframes
  ```

### Notebook Workflow

If you only want to reproduce the figures and tables, the fastest path is:

1. Install the dependencies with `pip install -r requirements.txt`.
2. Open `all_data.ipynb` from the repository root.
3. Run the cells from top to bottom.

The notebook writes the processed parquet files and the PageRank-vs-views plot into `processed/`.

### Running the Pipeline

#### Option 1: Run with Sample Data (Quickest)
For testing and demonstration without external datasets:

```bash
python app.py --sample-data
```

This will:
- Generate an in-memory sample video network
- Run PageRank computation
- Output results to `processed/` directory
- Display top-10 influential videos by default

#### Option 2: Run with Your Own Data
Provide paths to your metadata and edges datasets:

```bash
python app.py --metadata /path/to/metadata.csv --edges /path/to/edges.csv
```

**Supported formats:** CSV, JSON, Parquet

#### Option 3: Advanced Configuration
Customize PageRank parameters and behavior:

```bash
python app.py \
  --metadata /path/to/metadata.csv \
  --edges /path/to/edges.csv \
  --output-dir results \
  --top-k 50 \
  --comparison-k 20 \
  --damping 0.85 \
  --max-iter 30 \
  --tolerance 1e-6 \
  --use-graphframes
```

**Parameter Guide:**
- `--metadata`: Path to video metadata file (IDs, views, categories)
- `--edges`: Path to related-video edges file (source → destination links)
- `--output-dir`: Directory to store processed outputs (default: `processed/`)
- `--top-k`: Number of top influential videos to extract (default: 10)
- `--comparison-k`: Number of top PageRank videos to compare against views and plot (default: 20)
- `--damping`: PageRank damping factor 0.0-1.0 (default: 0.85)
- `--max-iter`: Maximum PageRank iterations (default: 20)
- `--tolerance`: Convergence threshold for custom PageRank (default: 1e-6)
- `--use-graphframes`: Use GraphFrames implementation if available
- `--sample-data`: Run against built-in sample data

### Output Files

After running, the `processed/` directory (or custom `--output-dir`) contains:

- **videos.parquet** — Preprocessed video metadata
- **edges.parquet** — Cleaned related-video links
- **pagerank.parquet** — Full PageRank scores for all videos
- **top_k.parquet** — Top-k influential videos with metadata
- **pagerank_vs_views_top20.parquet** — Comparison of PageRank vs views for the top comparison set
- **pagerank_vs_views_top20.png** — Scatter plot of PageRank vs views for the top 20 videos

On Windows, the pipeline uses a `pyarrow` fallback for local parquet writes so you do not need to configure `HADOOP_HOME` or `winutils.exe` for the standard workflow.

---

## 🧪 Method


The core algorithm computes structural importance on a directed graph using PageRank, which models the probability of randomly "surfing" from one video to another via related-video links.
## ⚙️ Algorithm

### PageRank Formulation
- $d$ = damping factor (typically 0.85), representing probability of following a link
- $N$ = total number of nodes (videos)
- $\text{in}(v)$ = set of videos linking to $v$
- $|out(u)|$ = out-degree (number of outgoing links from $u$)

**With Dangling Node Handling:**

$$PR(v)=\frac{1-d}{N}+d\cdot(\text{incoming}(v)+\frac{\text{dangling\_mass}}{N})$$

Where `dangling_mass` is the total rank from nodes with no outgoing edges, redistributed uniformly.

### Implementation Approaches

**Option A: GraphFrames (Recommended for large graphs)**
- Uses highly optimized Spark GraphFrame library
- Built-in convergence handling and fault tolerance
- Faster on distributed clusters
- Requires: `pip install graphframes`
- Enable with: `--use-graphframes`

**Option B: Custom Iterative Implementation (Default)**
- Pure PySpark implementation (no external dependencies)
- Iterative approach:
  1. Initialize: $PR(v) = 1/N$ for all $v$
  2. For each iteration $i$:
     - Compute out-degree for each source node
     - Distribute ranks across outgoing edges
     - Aggregate incoming contributions
     - Apply damping update with dangling-node redistribution
     - Checkpoint graph lineage to prevent memory issues
  3. Convergence: Stop when max rank delta $< \epsilon$ (tolerance) or max iterations reached

**Top-k Extraction:**

After convergence, videos are ranked by PageRank (descending) and top-k are selected:

```python
top_k = ranks.orderBy("pagerank", ascending=False) \
    .orderBy("views", ascending=False) \
    .orderBy("id") \
    .limit(k)
```

Tie-breaking uses views and ID for deterministic ordering.

---

## 🎯 Objectives
- Build a directed graph from YouTube data
- Compute influence using PageRank in PySpark
- Extract top-k influential videos
- Analyze how influence differs from views

---

## 📁 Dataset
Source: http://netsg.cs.sfu.ca/youtubedata/

The dataset includes:
- Video metadata (views, category, etc.)
- Related-video links (graph edges)


| File | Purpose |
|------|---------|
| `app.py` | CLI entry point; orchestrates pipeline |
| `data_preprocessing.py` | Raw data loading and schema normalization |
| `graph_builder.py` | Graph construction from video & edge data |
| `pagerank_engine.py` | PageRank computation (GraphFrames or custom) |
| `analysis.py` | Influence analysis and ranking |
| `config.py` | Configuration dataclass for pipeline parameters |

---

## 🔑 Key Concepts

### Influence vs. Popularity
- **Popularity**: Measured by view count (raw metric)
- **Influence**: Measured by PageRank score (structural importance in graph)  
- **Position Gap**: Difference in rankings indicates divergence between popularity and influence

### Damping Factor (d = 0.85)
- Represents probability of following a link vs. random jump
- Lower damping → more random behavior, faster convergence
- Higher damping → more directed influence, slower convergence

### Dangling Nodes
- Videos with no outgoing related-video links
- Their accumulated rank is redistributed uniformly to all nodes
- Critical for accurate convergence in sparse graphs

---

## 🛠️ Implementation Details (Tasks Breakdown)

### 1. Data Preprocessing
- Parse raw dataset files using Python
- Extract:
  - Video IDs
  - Metadata (views, category)
  - Related video links
- Clean and validate data

Output:
- Structured dataset (Parquet recommended)

---

### 2. Distributed Graph Construction (PySpark)
- Load data into Spark DataFrames
- Build directed edges:
  - src = video ID
  - dst = related video ID

Example schema:
- edges(src: string, dst: string)
- videos(id: string, views: int, category: string)

---

### 3. PageRank Implementation (PySpark)

Two approaches:

Option A (Recommended): GraphFrames
- Use built-in PageRank API

Option B: Custom Implementation
- Initialize ranks (1/N)
- Iteratively:
  - Distribute rank across outgoing edges
  - Apply damping factor (0.85)
- Handle dangling nodes
- Stop at convergence or max iterations

---

### 4. Top-k Extraction
- Rank videos by PageRank score
- Extract top-k:

```python
top_k = ranks.orderBy("pagerank", ascending=False).limit(k)
```