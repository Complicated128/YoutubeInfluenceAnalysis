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

## 🧪 Method
We use a graph analytics pipeline in PySpark:
- Parse raw YouTube files into clean video and edge tables
- Build a directed graph where each edge is `src -> dst` (video to related video)
- Run PageRank to estimate structural influence
- Compare PageRank ranking against views ranking
- Extract top-k influential videos and summarize by category and degree statistics

---

## ⚙️ Algorithm
Primary algorithm: PageRank on a directed graph.

Current implementation supports two modes:
- GraphFrames PageRank (library-based)
- Custom iterative Spark implementation (default fallback)

Custom PageRank logic:
1. Initialize each node rank to `1 / N`
2. Compute out-degree for each source node
3. For each iteration:
  - Distribute each node's rank across outgoing edges
  - Sum incoming contributions for each destination
  - Redistribute dangling-node mass uniformly
  - Apply damping update:

$$PR(v)=\frac{1-d}{N}+d\cdot(\text{incoming}(v)+\frac{\text{dangling mass}}{N})$$

4. Stop when max rank delta is below tolerance or max iterations is reached

Top-k meaning:
- Sort videos by PageRank descending and keep the first `k` rows.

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

---

## 🛠️ Tasks Breakdown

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