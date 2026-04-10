# 🎯 Expected End Results

## Overview
The goal of this project is to go beyond simple popularity metrics (such as views) and identify **true influence** within a video network using the PageRank algorithm.

The final outcome should provide both:
- A **technical result** (computed PageRank scores)
- A **data-driven explanation** of how influence differs from popularity

---

## 📊 1. Core Output: Ranked Influential Videos

The main output will be a dataset structured like:

| Video ID | PageRank Score | Views | Category | In-Degree | Out-Degree |
|----------|---------------|-------|----------|-----------|------------|
| vid_123  | 0.00231        | 50,000 | Music   | 120       | 15         |
| vid_456  | 0.00210        | 2,000,000 | Sports | 15        | 5          |

### Interpretation
- **PageRank Score** represents structural importance in the graph
- **Views** represent popularity
- This table enables direct comparison between the two

---

## 🏆 2. Top-K Influential Videos

You will extract the top-k videos ranked by PageRank.

### Expected Insight
- Some videos with relatively **low views may rank highly**
- These videos are structurally important within the network

---

## 📉 3. Key Analysis Results

### A. Correlation: PageRank vs Views
- Compute correlation (e.g., Pearson correlation)

#### Interpretation
- Low correlation → popularity does not equal influence
- High correlation → popularity aligns with influence

---

### B. Degree Distribution
- Analyze how many connections each video has (in-degree and out-degree)

#### Expected Pattern
- Heavy-tailed / power-law distribution

#### Insight
- A small number of videos dominate connectivity

---

### C. Category-Based Patterns
- Analyze influence across video categories

#### Possible Findings
- Some categories dominate views (e.g., entertainment)
- Others may have higher structural importance (e.g., niche content)

---

## 📈 4. Visual Outputs

You should generate visualizations such as:

### 1. PageRank vs Views Scatter Plot
- Shows relationship between influence and popularity

### 2. Degree Distribution Plot
- Displays connectivity patterns

### 3. Top-K Bar Chart
- Highlights most influential videos

---

## 🧠 5. Final Insight

The project should demonstrate:

> Influence in a network is not the same as popularity.

Key idea:
- A video can be influential if it is well-connected or central
- Even if it does not have many views

---

## 🧪 6. Technical Deliverables

### Code
- PySpark pipeline:
  - Data preprocessing
  - Graph construction
  - PageRank computation
  - Analysis

### Data Outputs
- Cleaned dataset
- Graph edge list
- PageRank results
- Top-k results

### Analysis Outputs
- Correlation metrics
- Visualizations
- Summary findings

---

## 🧾 7. Final Conclusion

Your final report should demonstrate that:
- PageRank identifies hidden influential videos
- High-view videos are not always structurally important
- Network position plays a key role in influence
- Structural metrics can improve recommendation systems

---

## 🧭 Conceptual Summary

- Views = "How many people watched this?"
- PageRank = "How important is this video in the network?"