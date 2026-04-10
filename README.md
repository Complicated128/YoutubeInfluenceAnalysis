# 📊 YouTube Influence Analysis with PageRank (PySpark)

## 🧠 Project Overview
Popularity (e.g., views) does not fully capture influence in video networks like YouTube.

A video can be influential if it occupies a central position in the related-video graph, even if it does not have the highest views.

This project models the YouTube dataset as a directed graph and applies the PageRank algorithm using PySpark to identify influential videos. We then compare structural influence vs raw popularity using statistical analysis.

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