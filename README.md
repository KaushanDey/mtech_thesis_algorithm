# 📊 DeepHub + CTDNE Temporal Graph Embedding


A **high-performance spatio-temporal graph embedding pipeline** combining:
- 🔹 DeepHub (spatial embeddings)
- 🔹 CTDNE-inspired temporal embeddings
- 🔹 Trajectory classification & analysis

---

## 🚀 Highlights

- 📈 Handles dynamic graph snapshots
- ⚡ Fast temporal embedding (Colab optimized)
- 🧠 Ensemble classification (RF + SVM)
- 🔍 Change point detection
- 📊 PCA visualization
- 🔬 Embedding arithmetic analysis

---

## 📦 Installation

```bash
pip install networkx gensim numpy scikit-learn tqdm matplotlib pandas lxml
```

---

## 📂 Project Structure

```
.
├── data/          # GraphML snapshots
├── results/       # Experiment outputs
├── embeddings/    # Generated embeddings
├── main.py        # Full pipeline
```

---

## ⚙️ Quick Start

```bash
python main.py
```

Or test quickly:

```python
quick_test_fast()
```

---

## 🧠 Architecture Overview

```
Graph Snapshots
      ↓
Spatial Embedding (DeepHub)
      ↓
Temporal Embedding (CTDNE)
      ↓
Combine Embeddings
      ↓
Classification + Analysis
```

---

# 🧩 Core Modules

## 1. Data Processing

### load_graphml_files()
Loads temporal graph snapshots and sorts them by timestamp.

### preprocess_dblp_data()
Assigns labels using degree-based heuristics.

### preprocess_review_dataset()
Labels users based on behavioral patterns.

---

## 2. Spatial Embedding (DeepHub)

### DeepHubSelector
Implements biased random walk:
- Backtracking (p)
- Random exploration (u)
- Degree-based transitions

### sample_random_walks()
Generates node sequences for training.

### generate_spatial_embeddings()
Incrementally trains Word2Vec across snapshots.

---

## 3. Temporal Embedding

### FastCTDNE
Efficient temporal walk generation:
- Time-respecting transitions
- Word2Vec-based training

### Alternatives:
- generate_temporal_embeddings_fast → weighted temporal graph
- generate_temporal_embeddings_simple → latest graph only

---

## 4. Embedding Fusion

### combine_embeddings()

Methods:
- add
- concat
- average

---

## 5. Evaluation

### evaluate_trajectory_classification()
- Random Forest + SVM ensemble
- Cross-validation

### visualize_embeddings()
- PCA-based visualization

### perform_change_point_detection()
- Detects behavioral shifts over time

### arithmetic_operations_analysis()
- Embedding algebra validation

---

## 📊 Example Workflow

```python
graphs = load_graphml_files("data/dblp", "DBLP")

embeddings = generate_trajectory_embeddings_fast(graphs)

results = evaluate_trajectory_classification(embeddings, labels)
```

---

## 📈 Performance

- Faster than classic CTDNE
- Comparable to STWalk baselines
- Optimized for large-scale graphs


