import os
import random
import math
import pickle
import warnings
from typing import Callable, Dict, Iterable, List, Set, Tuple, Any, Optional, Union
from collections import defaultdict, Counter
from datetime import datetime

import numpy as np
import pandas as pd
import networkx as nx
from tqdm.auto import tqdm
import matplotlib.pyplot as plt
from gensim.models import Word2Vec
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.decomposition import PCA

warnings.filterwarnings('ignore')

# Set random seeds for reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

# ============================================
# 1. DATA LOADING AND PROCESSING
# ============================================

# Add this after the import statements (around line 30-40)

def check_dataset_structure(dataset_path: str, dataset_name: str):
    """Check if dataset is properly structured."""
    if not os.path.exists(dataset_path):
        print(f"❌ {dataset_name}: Path does not exist: {dataset_path}")
        return False
    
    files = os.listdir(dataset_path)
    graphml_files = [f for f in files if f.endswith('.graphml')]
    
    if not graphml_files:
        print(f"❌ {dataset_name}: No .graphml files found in {dataset_path}")
        print(f"   Found files: {files[:5]}")
        return False
    
    print(f"✅ {dataset_name}: Found {len(graphml_files)} .graphml files")
    print(f"   Sample files: {graphml_files[:3]}")
    return True

def load_graphml_files(data_dir: str, dataset_name: str) -> List[nx.Graph]:
    """
    Load all .graphml files from a directory as temporal graph snapshots.
    Files should be named with timestamps (e.g., dblp_1970.graphml, dblp_1971.graphml)
    or numbered (e.g., 0.graphml, 1.graphml).
    """
    files = sorted([f for f in os.listdir(data_dir) if f.endswith('.graphml')])

    # Sort by year/number in filename
    def extract_number(f):
        # Try to extract year/number from filename
        import re
        match = re.search(r'(\d{4})', f)  # Look for 4-digit year
        if match:
            return int(match.group(1))
        match = re.search(r'(\d+)', f)  # Look for any number
        if match:
            return int(match.group(1))
        return 0

    files.sort(key=extract_number)

    graphs = []
    print(f"Loading {len(files)} graph files for {dataset_name}...")
    for f in tqdm(files, desc="Loading graphs"):
        filepath = os.path.join(data_dir, f)
        try:
            G = nx.read_graphml(filepath)
            # Convert node IDs to strings if needed
            mapping = {node: str(node) for node in G.nodes()}
            G = nx.relabel_nodes(G, mapping)
            graphs.append(G)
        except Exception as e:
            print(f"Error loading {filepath}: {e}")
            continue

    print(f"Loaded {len(graphs)} graphs with {sum(len(G.nodes()) for G in graphs)} total nodes")
    return graphs

def preprocess_dblp_data(graphs: List[nx.Graph], time_window: int = 5) -> Tuple[List[nx.Graph], Dict[str, List[str]]]:
    """
    Preprocess DBLP dataset for trajectory classification.
    Returns processed graphs and trajectory labels.
    """
    # For DBLP, we need conference/venue information
    # This is a simplified version - in reality you'd need venue metadata
    print("Preprocessing DBLP data...")

    # In the real dataset, you would have venue information
    # For now, we'll assign random labels for demonstration
    # You should replace this with actual venue-based labeling

    trajectory_labels = {}

    # Generate labels based on some heuristic (e.g., node degree pattern)
    for i, G in enumerate(graphs):
        for node in G.nodes():
            node_id = f"{node}_t{i}"
            if G.degree(node) > np.median(list(dict(G.degree()).values())):
                trajectory_labels[node_id] = "Expert Researcher"
            else:
                trajectory_labels[node_id] = "Interdisciplinary Researcher"

    return graphs, trajectory_labels

# Add this function after preprocess_dblp_data() around line 100-120

def preprocess_review_dataset(graphs: List[nx.Graph], dataset_name: str) -> Dict[str, str]:
    """
    Preprocess CIAO/Epinion datasets for trajectory classification.
    
    For these datasets, nodes represent users and edges represent co-reviewing 
    relationships. Each graph snapshot represents a time period.
    
    Returns trajectory labels based on category switching behavior.
    """
    print(f"Preprocessing {dataset_name} data...")
    
    trajectory_labels = {}
    
    # For each user across all snapshots
    all_users = set()
    for G in graphs:
        all_users.update(G.nodes())
    
    for user in tqdm(all_users, desc="Generating labels"):
        # Track categories reviewed by user over time
        user_categories = []
        
        for t, G in enumerate(graphs):
            if user in G.nodes():
                # In real datasets, you'd have category information from node attributes
                # For now, we'll simulate categories based on node degree
                # In production, you should load actual category data
                
                # Simulate category (replace with actual category loading)
                if G.degree(user) > np.median(list(dict(G.degree()).values())):
                    category = "Popular"  # High degree = popular category
                else:
                    category = "Niche"    # Low degree = niche category
                
                user_categories.append(category)
                
                # Create label key
                label_key = f"{user}_t{t}"
                
                # Determine trajectory label
                if len(set(user_categories)) > 1:
                    # User reviewed multiple categories
                    trajectory_labels[label_key] = "Versatile Reviewer"
                else:
                    # User stuck to one category
                    trajectory_labels[label_key] = "Focused Reviewer"
    
    print(f"Generated {len(trajectory_labels)} labels for {dataset_name}")
    return trajectory_labels

def create_temporal_edge_list(graphs: List[nx.Graph]) -> Dict[str, List[Tuple[str, float]]]:
    """
    Create temporal edge list for CTDNE from sequence of graphs.
    Each edge gets a timestamp based on the graph index.
    """
    temporal_graph = defaultdict(list)

    for t, G in enumerate(graphs):
        timestamp = float(t)  # Use graph index as timestamp
        for u, v in G.edges():
            temporal_graph[u].append((v, timestamp))
            temporal_graph[v].append((u, timestamp))  # Assuming undirected

    return dict(temporal_graph)

# ============================================
# 2. SPATIAL EMBEDDING (DeepHub + Dynamic RW)
# ============================================

# Utility functions
def constant_fnw(k: int) -> Callable[[str], int]:
    def fnw(node_id: str) -> int:
        return k
    return fnw

def constant_fwl(l: int) -> Callable[[str], int]:
    def fwl(node_id: str) -> int:
        return l
    return fwl

# DeepHub Selector (Algorithm 3)
class DeepHubSelector:
    def __init__(self, graph: nx.Graph,
                 p: float = 0.3,
                 u: float = 0.1,
                 inverse: bool = False,
                 log_scaling: bool = False):
        assert 0.0 <= p <= 1.0 and 0.0 <= u <= 1.0
        self.G = graph
        self.p = p
        self.u = u
        self.inverse = inverse
        self.log_scaling = log_scaling

    def select_next(self, current_node: Any, prev_node: Optional[Any]) -> Any:
        NC = list(self.G.neighbors(current_node))
        if len(NC) == 0:
            return prev_node

        # 1) backtracking with prob p
        r = random.random()
        if prev_node is not None and r < self.p:
            return prev_node if prev_node in NC else random.choice(NC)

        # 2) uniform random move with prob u
        r = random.random()
        if r < self.u:
            return random.choice(NC)

        # 3) degree-based scoring
        degs = [self.G.degree(n) for n in NC]
        max_deg = max(degs) if degs else 0

        scores = []
        for n, d in zip(NC, degs):
            if self.inverse:
                score = 1 + (max_deg - d)
            else:
                score = 1 + d
            if self.log_scaling:
                score = math.log(1 + score)
            score = max(score, 1e-8)
            scores.append(score)

        s_sum = float(sum(scores))
        probs = [s / s_sum for s in scores]
        next_node = random.choices(NC, weights=probs, k=1)[0]
        return next_node

# Random Walk Sampling (Algorithm 2)
def sample_random_walks(G: nx.Graph,
                        W: Iterable[Any],
                        Fnw: Callable[[Any], int],
                        Fwl: Callable[[Any], int],
                        selector: Callable[[Any, Optional[Any]], Any]) -> List[List[str]]:
    walks: List[List[str]] = []
    for v in tqdm(W, desc="Sampling walks", leave=False):
        num_walks = Fnw(v)
        for _ in range(num_walks):
            s: List[str] = []
            c = v
            prev = None
            walk_len = Fwl(v)
            for _ in range(walk_len):
                s.append(str(c))
                next_node = selector(c, prev)
                prev = c
                c = next_node
                if c is None:
                    break
            walks.append(s)
    return walks

# Delta function
def dynnode_delta_nodes(Gi: nx.Graph, Gi_1: nx.Graph) -> Set[Any]:
    Vi = set(Gi.nodes())
    Vi_1 = set(Gi_1.nodes())
    new_nodes = Vi - Vi_1

    intersect_nodes = Vi & Vi_1
    changed_nodes = set()
    for v in intersect_nodes:
        nei_i = set(Gi.neighbors(v))
        nei_i1 = set(Gi_1.neighbors(v))
        if nei_i != nei_i1:
            changed_nodes.add(v)

    return set(new_nodes) | changed_nodes

# Model training helpers
def train_model(initial_sentences: List[List[str]],
                vector_size: int = 64,
                window: int = 5,
                min_count: int = 0,
                workers: int = 4,
                sg: int = 1,
                epochs: int = 5) -> Word2Vec:
    model = Word2Vec(
        sentences=initial_sentences,
        vector_size=vector_size,
        window=window,
        min_count=min_count,
        workers=workers,
        sg=sg,
    )
    model.train(initial_sentences, total_examples=len(initial_sentences), epochs=epochs)
    return model

def update_model(model: Word2Vec,
                 new_sentences: List[List[str]],
                 epochs: int = 3) -> Word2Vec:
    model.build_vocab(new_sentences, update=True)
    model.train(new_sentences, total_examples=len(new_sentences), epochs=epochs)
    return model

def extract_embedding_singleton(model: Word2Vec) -> Dict[str, np.ndarray]:
    embeddings: Dict[str, np.ndarray] = {}
    for node in model.wv.index_to_key:
        embeddings[node] = model.wv.get_vector(node)
    return embeddings

# Main spatial embedding pipeline
def generate_spatial_embeddings(G_sequence: List[nx.Graph],
                                Fnw: Callable[[Any], int] = None,
                                Fwl: Callable[[Any], int] = None,
                                vector_size: int = 64,
                                p: float = 0.3,
                                u: float = 0.1,
                                inverse: bool = False,
                                log_scaling: bool = False) -> List[Dict[str, np.ndarray]]:
    """
    Generate spatial embeddings for each graph snapshot.
    """
    if not G_sequence:
        return []

    if Fnw is None:
        Fnw = constant_fnw(10)
    if Fwl is None:
        Fwl = constant_fwl(40)

    train_params = {
        "vector_size": vector_size,
        "window": 5,
        "min_count": 0,
        "workers": 4,
        "sg": 1,
        "epochs": 5
    }

    # Initial training on G1
    print("Generating spatial embeddings...")
    G1 = G_sequence[0]
    selector1 = DeepHubSelector(G1, p=p, u=u, inverse=inverse, log_scaling=log_scaling)
    V1 = list(G1.nodes())

    with tqdm(total=len(G_sequence), desc="Spatial embedding snapshots") as pbar:
        T1 = sample_random_walks(G1, V1, Fnw, Fwl, selector1.select_next)
        model = train_model(T1, **train_params)

        E_spatial = [extract_embedding_singleton(model)]
        pbar.update(1)

        # Iterate through remaining snapshots
        for i in range(1, len(G_sequence)):
            Gi = G_sequence[i]
            Gi_1 = G_sequence[i-1]
            d_nodes = dynnode_delta_nodes(Gi, Gi_1)

            if not d_nodes:
                E_spatial.append(extract_embedding_singleton(model))
            else:
                selector_i = DeepHubSelector(Gi, p=p, u=u, inverse=inverse, log_scaling=log_scaling)
                T_i = sample_random_walks(Gi, d_nodes, Fnw, Fwl, selector_i.select_next)
                model = update_model(model, T_i, epochs=3)
                E_spatial.append(extract_embedding_singleton(model))

            pbar.update(1)

    return E_spatial

# # ============================================
# # 3. TEMPORAL EMBEDDING (CTDNE)
# # ============================================

# class CTDNE:
#     def __init__(self, graph: Dict[Any, List[Tuple[Any, float]]],
#                  embedding_dim: int = 128,
#                  context_window_size: int = 10,
#                  temporal_context_count: int = None,
#                  max_walk_length: int = 80,
#                  initial_edge_sampling: str = 'uniform',
#                  neighbor_sampling: str = 'uniform',
#                  num_walks_per_node: int = 10):
#         self.graph = graph
#         self.embedding_dim = embedding_dim
#         self.context_window_size = context_window_size
#         self.max_walk_length = max_walk_length
#         self.initial_edge_sampling = initial_edge_sampling
#         self.neighbor_sampling = neighbor_sampling

#         if temporal_context_count is None:
#             self.temporal_context_count = len(graph) * num_walks_per_node
#         else:
#             self.temporal_context_count = temporal_context_count

#         self.edges = self._get_all_edges()
#         self.min_time = min(edge[2] for edge in self.edges) if self.edges else 0

#         self.nodes = list(graph.keys())
#         self.embeddings = {}
#         for node in self.nodes:
#             self.embeddings[node] = np.random.normal(0, 0.1, embedding_dim)

#         self.initial_edge_probs = self._compute_initial_edge_distribution()

#     def _get_all_edges(self) -> List[Tuple[Any, Any, float]]:
#         edges = []
#         for u in self.graph:
#             for v, t in self.graph[u]:
#                 edges.append((u, v, t))
#         return edges

#     def _compute_initial_edge_distribution(self) -> Dict[Tuple, float]:
#         if self.initial_edge_sampling == 'uniform':
#             prob = 1.0 / len(self.edges) if self.edges else 0
#             return {edge: prob for edge in self.edges}
#         elif self.initial_edge_sampling == 'exponential':
#             weights = {}
#             total_weight = 0.0
#             for edge in self.edges:
#                 weight = np.exp(edge[2] - self.min_time)
#                 weights[edge] = weight
#                 total_weight += weight
#             return {edge: weight/total_weight for edge, weight in weights.items()}
#         elif self.initial_edge_sampling == 'linear':
#             sorted_edges = sorted(self.edges, key=lambda x: x[2])
#             total_rank = sum(i+1 for i in range(len(sorted_edges)))
#             probs = {}
#             for i, edge in enumerate(sorted_edges):
#                 probs[edge] = (i + 1) / total_rank
#             return probs
#         else:
#             raise ValueError(f"Unknown sampling method: {self.initial_edge_sampling}")

#     def _get_temporal_neighbors(self, node: Any, current_time: float) -> List[Tuple[Any, float]]:
#         neighbors = []
#         if node in self.graph:
#             for neighbor, timestamp in self.graph[node]:
#                 if timestamp > current_time:
#                     neighbors.append((neighbor, timestamp))
#         return neighbors

#     def _sample_next_node(self, current_node: Any, current_time: float,
#                          temporal_neighbors: List[Tuple[Any, float]]) -> Tuple[Any, float]:
#         if not temporal_neighbors:
#             return None, None

#         if self.neighbor_sampling == 'uniform':
#             return random.choice(temporal_neighbors)
#         elif self.neighbor_sampling == 'exponential':
#             weights = [np.exp(timestamp - current_time) for _, timestamp in temporal_neighbors]
#             total_weight = sum(weights)
#             probs = [w/total_weight for w in weights]
#             idx = np.random.choice(len(temporal_neighbors), p=probs)
#             return temporal_neighbors[idx]
#         elif self.neighbor_sampling == 'linear':
#             sorted_neighbors = sorted(temporal_neighbors, key=lambda x: x[1])
#             weights = [i+1 for i in range(len(sorted_neighbors))]
#             total_weight = sum(weights)
#             probs = [w/total_weight for w in weights]
#             idx = np.random.choice(len(sorted_neighbors), p=probs)
#             return sorted_neighbors[idx]
#         else:
#             raise ValueError(f"Unknown sampling method: {self.neighbor_sampling}")

#     def temporal_random_walk(self, start_edge: Tuple[Any, Any, float],
#                            remaining_context_windows: int) -> List[Any]:
#         u, v, start_time = start_edge
#         temporal_walk = [u, v]
#         current_node = v
#         current_time = start_time

#         max_steps = min(self.max_walk_length, self.context_window_size + remaining_context_windows - 1) - 1

#         for step in range(max_steps):
#             temporal_neighbors = self._get_temporal_neighbors(current_node, current_time)
#             if not temporal_neighbors:
#                 break

#             next_node, next_time = self._sample_next_node(current_node, current_time, temporal_neighbors)
#             if next_node is None:
#                 break

#             temporal_walk.append(next_node)
#             current_node = next_node
#             current_time = next_time

#         return temporal_walk

#     def sample_initial_edge(self) -> Tuple[Any, Any, float]:
#         if self.initial_edge_sampling == 'uniform':
#             return random.choice(self.edges) if self.edges else None
#         else:
#             edges = list(self.initial_edge_probs.keys())
#             probs = list(self.initial_edge_probs.values())
#             idx = np.random.choice(len(edges), p=probs)
#             return edges[idx]

#     def generate_temporal_walks(self) -> List[List[Any]]:
#         temporal_walks = []
#         context_window_count = 0

#         with tqdm(total=self.temporal_context_count, desc="Generating temporal walks") as pbar:
#             while context_window_count < self.temporal_context_count:
#                 start_edge = self.sample_initial_edge()
#                 if start_edge is None:
#                     break

#                 remaining_context = self.temporal_context_count - context_window_count
#                 temporal_walk = self.temporal_random_walk(start_edge, remaining_context)

#                 if len(temporal_walk) > self.context_window_size:
#                     temporal_walks.append(temporal_walk)
#                     context_window_count += (len(temporal_walk) - self.context_window_size + 1)
#                     pbar.update(len(temporal_walk) - self.context_window_size + 1)

#         return temporal_walks

#     def sigmoid(self, x: float) -> float:
#         return 1 / (1 + np.exp(-x))

#     def train_embeddings(self, temporal_walks: List[List[Any]],
#                         learning_rate: float = 0.025,
#                         negative_samples: int = 5,
#                         epochs: int = 5):
#         node_freq = defaultdict(int)
#         for walk in temporal_walks:
#             for node in walk:
#                 node_freq[node] += 1

#         total_nodes = sum(node_freq.values())
#         neg_dist = [node_freq.get(node, 1) ** 0.75 for node in self.nodes]
#         neg_dist = np.array(neg_dist) / sum(neg_dist)

#         for epoch in range(epochs):
#             total_loss = 0
#             count = 0

#             for walk in tqdm(temporal_walks, desc=f"Epoch {epoch+1}/{epochs}", leave=False):
#                 for i, center_node in enumerate(walk):
#                     start = max(0, i - self.context_window_size)
#                     end = min(len(walk), i + self.context_window_size + 1)
#                     context_nodes = walk[start:i] + walk[i+1:end]

#                     for context_node in context_nodes:
#                         center_vec = self.embeddings[center_node]
#                         context_vec = self.embeddings[context_node]

#                         pos_score = self.sigmoid(np.dot(center_vec, context_vec))
#                         pos_grad = (1 - pos_score) * learning_rate

#                         self.embeddings[center_node] += pos_grad * context_vec
#                         self.embeddings[context_node] += pos_grad * center_vec

#                         for _ in range(negative_samples):
#                             neg_node = np.random.choice(self.nodes, p=neg_dist)
#                             if neg_node != context_node and neg_node != center_node:
#                                 neg_vec = self.embeddings[neg_node]
#                                 neg_score = self.sigmoid(np.dot(center_vec, neg_vec))
#                                 neg_grad = -neg_score * learning_rate

#                                 self.embeddings[center_node] += neg_grad * neg_vec
#                                 self.embeddings[neg_node] += neg_grad * center_vec

#                                 total_loss += -np.log(1 - neg_score)

#                         total_loss += -np.log(pos_score)
#                         count += 1

#             avg_loss = total_loss / count if count > 0 else 0
#             print(f"Epoch {epoch+1}/{epochs}, Average Loss: {avg_loss:.4f}")

#     def fit(self, learning_rate: float = 0.025, negative_samples: int = 5, epochs: int = 5):
#         print("Generating temporal walks...")
#         temporal_walks = self.generate_temporal_walks()
#         print(f"Generated {len(temporal_walks)} temporal walks")

#         print("Training temporal embeddings...")
#         self.train_embeddings(temporal_walks, learning_rate, negative_samples, epochs)

#         return self.embeddings
# ============================================
# ULTRA-FAST CTDNE IMPLEMENTATION
# ============================================

class FastCTDNE:
    def __init__(self, graphs: List[nx.Graph],
                 embedding_dim: int = 64,
                 window_size: int = 5,
                 walks_per_node: int = 10,
                 walk_length: int = 40):
        """
        Ultra-fast CTDNE implementation optimized for Colab.
        """
        self.graphs = graphs
        self.embedding_dim = embedding_dim
        self.window_size = window_size
        self.walks_per_node = walks_per_node
        self.walk_length = walk_length

        # Precompute all temporal information
        self._precompute_temporal_data()

        # Initialize embeddings
        self.nodes = sorted(set().union(*[set(G.nodes()) for G in graphs]))
        self.node_to_idx = {node: i for i, node in enumerate(self.nodes)}
        self.embeddings = np.random.randn(len(self.nodes), embedding_dim) * 0.01

    def _precompute_temporal_data(self):
        """Precompute all temporal connections for fast access."""
        print("Precomputing temporal data...")

        # Create adjacency list with timestamps
        self.temporal_adj = defaultdict(list)
        for t, G in enumerate(self.graphs):
            for u, v in G.edges():
                # Add both directions for undirected graph
                self.temporal_adj[u].append((v, t))
                self.temporal_adj[v].append((u, t))

        # Sort by timestamp for each node
        for node in self.temporal_adj:
            self.temporal_adj[node].sort(key=lambda x: x[1])

        # Precompute edges with timestamps
        self.edges_with_time = []
        for t, G in enumerate(self.graphs):
            for u, v in G.edges():
                self.edges_with_time.append((u, v, t))

        print(f"Precomputed {len(self.edges_with_time)} temporal edges")

    def generate_temporal_walks_fast(self) -> List[List[str]]:
        """
        Generate temporal walks using vectorized operations.
        """
        print(f"Generating {self.walks_per_node} walks per node...")

        all_walks = []
        total_walks = len(self.nodes) * self.walks_per_node

        with tqdm(total=total_walks, desc="Temporal walks") as pbar:
            for node in self.nodes:
                for _ in range(self.walks_per_node):
                    walk = self._single_temporal_walk_fast(node)
                    if walk:
                        all_walks.append(walk)
                    pbar.update(1)

        print(f"Generated {len(all_walks)} temporal walks")
        return all_walks

    def _single_temporal_walk_fast(self, start_node: str) -> List[str]:
        """Generate a single temporal walk efficiently."""
        walk = [start_node]
        current_node = start_node
        current_time = -1  # Start before any timestamp

        for _ in range(self.walk_length - 1):
            # Get temporal neighbors after current time
            neighbors = self.temporal_adj.get(current_node, [])

            # Filter for neighbors with timestamp > current_time
            # Using bisect for O(log n) search
            import bisect
            idx = bisect.bisect_right([t for _, t in neighbors], current_time)
            future_neighbors = neighbors[idx:]

            if not future_neighbors:
                break

            # Randomly choose next node (uniform distribution)
            next_node, next_time = random.choice(future_neighbors)
            walk.append(next_node)
            current_node = next_node
            current_time = next_time

        return walk

    def train_fast(self, walks: List[List[str]],
                   learning_rate: float = 0.025,
                   negative_samples: int = 5,
                   epochs: int = 5):
        """
        Fast training using Word2Vec (same as spatial embeddings).
        This is much faster than custom negative sampling.
        """
        print("Training temporal embeddings with Word2Vec...")

        # Convert walks to sentences (list of strings)
        sentences = [[str(node) for node in walk] for walk in walks]

        # Train Word2Vec model
        model = Word2Vec(
            sentences=sentences,
            vector_size=self.embedding_dim,
            window=self.window_size,
            min_count=0,
            workers=4,  # Use 4 workers for parallel processing
            sg=1,  # Skip-gram
            epochs=epochs,
            negative=negative_samples,  # Negative sampling
            alpha=learning_rate
        )

        # Extract embeddings
        temporal_embeddings = {}
        for node in self.nodes:
            if str(node) in model.wv:
                temporal_embeddings[node] = model.wv[str(node)]
            else:
                # For nodes not in vocabulary, use random embedding
                temporal_embeddings[node] = np.random.randn(self.embedding_dim) * 0.01

        return temporal_embeddings

    def fit_fast(self):
        """Complete fast training pipeline."""
        # 1. Generate walks
        walks = self.generate_temporal_walks_fast()

        # 2. Train with Word2Vec
        embeddings = self.train_fast(walks)

        return embeddings

# ============================================
# EVEN FASTER: SIMPLIFIED TEMPORAL EMBEDDING
# ============================================

def generate_temporal_embeddings_fast(graphs: List[nx.Graph],
                                     embedding_dim: int = 64,
                                     window_size: int = 5,
                                     walks_per_node: int = 10,
                                     walk_length: int = 40) -> Dict[str, np.ndarray]:
    """
    Super fast temporal embedding using combined time-aware random walks.
    """
    print("Generating fast temporal embeddings...")

    # 1. Create a single combined temporal graph
    combined_G = nx.Graph()
    for t, G in enumerate(graphs):
        for u, v in G.edges():
            # Add edge with timestamp as weight
            if combined_G.has_edge(u, v):
                # Update to latest timestamp
                combined_G[u][v]['weight'] = max(combined_G[u][v].get('weight', 0), t)
            else:
                combined_G.add_edge(u, v, weight=t)

    # 2. Generate time-aware random walks
    all_nodes = list(combined_G.nodes())
    walks = []

    print(f"Generating {walks_per_node} walks per node...")
    with tqdm(total=len(all_nodes) * walks_per_node, desc="Temporal walks") as pbar:
        for node in all_nodes:
            for _ in range(walks_per_node):
                walk = [node]
                current = node

                for _ in range(walk_length - 1):
                    neighbors = list(combined_G.neighbors(current))
                    if not neighbors:
                        break

                    # Prefer edges with more recent timestamps
                    neighbor_weights = []
                    for nbr in neighbors:
                        # Recent edges get higher weight
                        timestamp = combined_G[current][nbr].get('weight', 0)
                        weight = np.exp(timestamp)  # Exponential weighting
                        neighbor_weights.append(weight)

                    # Normalize weights
                    total_weight = sum(neighbor_weights)
                    if total_weight > 0:
                        probs = [w/total_weight for w in neighbor_weights]
                        next_node = np.random.choice(neighbors, p=probs)
                    else:
                        next_node = random.choice(neighbors)

                    walk.append(next_node)
                    current = next_node

                walks.append([str(n) for n in walk])
                pbar.update(1)

    # 3. Train embeddings with Word2Vec
    print("Training Word2Vec model...")
    model = Word2Vec(
        sentences=walks,
        vector_size=embedding_dim,
        window=window_size,
        min_count=0,
        workers=4,
        sg=1,
        epochs=5
    )

    # 4. Extract embeddings
    embeddings = {}
    for node in all_nodes:
        node_str = str(node)
        if node_str in model.wv:
            embeddings[node] = model.wv[node_str]
        else:
            embeddings[node] = np.zeros(embedding_dim)

    print(f"Generated temporal embeddings for {len(embeddings)} nodes")
    return embeddings

# ============================================
# ULTRA-SIMPLE TEMPORAL EMBEDDING (FASTEST)
# ============================================

def generate_temporal_embeddings_simple(graphs: List[nx.Graph],
                                       embedding_dim: int = 64) -> Dict[str, np.ndarray]:
    """
    Simplest and fastest temporal embedding: just use the last graph's structure.
    This assumes recent structure is most important for temporal behavior.
    """
    print("Generating simple temporal embeddings (using latest graph)...")

    if not graphs:
        return {}

    # Use the most recent graph
    latest_graph = graphs[-1]

    # Generate random walks on latest graph
    all_nodes = list(latest_graph.nodes())
    walks = []

    for node in tqdm(all_nodes, desc="Generating walks"):
        for _ in range(10):  # 10 walks per node
            walk = [node]
            current = node

            for _ in range(40):  # Walk length 40
                neighbors = list(latest_graph.neighbors(current))
                if not neighbors:
                    break
                next_node = random.choice(neighbors)
                walk.append(next_node)
                current = next_node

            walks.append([str(n) for n in walk])

    # Train Word2Vec
    model = Word2Vec(
        sentences=walks,
        vector_size=embedding_dim,
        window=5,
        min_count=0,
        workers=4,
        sg=1,
        epochs=5
    )

    # Extract embeddings
    embeddings = {}
    for node in all_nodes:
        node_str = str(node)
        if node_str in model.wv:
            embeddings[node] = model.wv[node_str]
        else:
            embeddings[node] = np.zeros(embedding_dim)

    return embeddings



# ============================================
# 4. COMBINED SPATIO-TEMPORAL EMBEDDING
# ============================================

def combine_embeddings(spatial_embeddings: List[Dict[str, np.ndarray]],
                      temporal_embeddings: Dict[str, np.ndarray],
                      combine_method: str = 'add') -> Dict[str, np.ndarray]:
    """
    Combine spatial and temporal embeddings.
    """
    combined = {}

    if combine_method == 'add':
        for t, spatial_dict in enumerate(spatial_embeddings):
            for node in spatial_dict.keys():
                if node in temporal_embeddings:  # Check if node exists in temporal
                    combined_key = f"{node}_t{t}"
                    combined[combined_key] = spatial_dict[node] + temporal_embeddings[node]
                else:
                    # If no temporal embedding, just use spatial
                    combined_key = f"{node}_t{t}"
                    combined[combined_key] = spatial_dict[node]

    elif combine_method == 'concat':
        for t, spatial_dict in enumerate(spatial_embeddings):
            for node in spatial_dict.keys():
                if node in temporal_embeddings:
                    combined_key = f"{node}_t{t}"
                    combined[combined_key] = np.concatenate([spatial_dict[node],
                                                           temporal_embeddings[node]])
                else:
                    combined_key = f"{node}_t{t}"
                    combined[combined_key] = spatial_dict[node]

    elif combine_method == 'average':
        for t, spatial_dict in enumerate(spatial_embeddings):
            for node in spatial_dict.keys():
                if node in temporal_embeddings:
                    combined_key = f"{node}_t{t}"
                    combined[combined_key] = (spatial_dict[node] + temporal_embeddings[node]) / 2.0
                else:
                    combined_key = f"{node}_t{t}"
                    combined[combined_key] = spatial_dict[node]

    print(f"Combined {len(combined)} embeddings")
    print(f"Sample keys: {list(combined.keys())[:5]}")
    return combined

# def generate_trajectory_embeddings(graphs: List[nx.Graph],
#                                    time_window: int = 5,
#                                    spatial_dim: int = 64,
#                                    temporal_dim: int = 64,
#                                    combine_method: str = 'add') -> Dict[str, np.ndarray]:
#     """
#     Generate combined spatio-temporal embeddings for node trajectories.
#     """
#     print(f"\n{'='*60}")
#     print("GENERATING TRAJECTORY EMBEDDINGS")
#     print(f"{'='*60}")

#     # Generate spatial embeddings
#     spatial_emb = generate_spatial_embeddings(
#         graphs,
#         vector_size=spatial_dim,
#         p=0.3,
#         u=0.1,
#         inverse=False,
#         log_scaling=False
#     )

#     # Generate temporal graph for CTDNE
#     print("\nCreating temporal edge list for CTDNE...")
#     temporal_graph = create_temporal_edge_list(graphs)

#     # Generate temporal embeddings
#     print("\nTraining CTDNE model...")
#     ctdne = CTDNE(
#         temporal_graph,
#         embedding_dim=temporal_dim,
#         context_window_size=10,
#         max_walk_length=80,
#         initial_edge_sampling='exponential',
#         neighbor_sampling='exponential'
#     )
#     temporal_emb = ctdne.fit(learning_rate=0.025, epochs=5)

#     # Combine embeddings
#     print("\nCombining spatial and temporal embeddings...")
#     combined_emb = combine_embeddings(spatial_emb, temporal_emb, combine_method=combine_method)

#     print(f"Generated {len(combined_emb)} combined embeddings")
#     return combined_emb
# ============================================
# MODIFIED MAIN FUNCTION WITH FAST TEMPORAL
# ============================================

def generate_trajectory_embeddings_fast(graphs: List[nx.Graph],
                                       time_window: int = 5,
                                       spatial_dim: int = 64,
                                       temporal_dim: int = 64,
                                       combine_method: str = 'add',
                                       temporal_method: str = 'simple') -> Dict[str, np.ndarray]:
    """
    Fast version of trajectory embedding generation.

    temporal_method options:
    - 'simple': Fastest, uses only latest graph
    - 'fast': Fast, uses combined temporal graph
    - 'full': Full CTDNE (uses FastCTDNE class)
    """
    print(f"\n{'='*60}")
    print("GENERATING TRAJECTORY EMBEDDINGS (FAST MODE)")
    print(f"{'='*60}")

    # Generate spatial embeddings
    print("\n1. Generating spatial embeddings...")
    spatial_emb = generate_spatial_embeddings(
        graphs,
        vector_size=spatial_dim,
        p=0.3,
        u=0.1,
        inverse=False,
        log_scaling=False
    )

    # Generate temporal embeddings based on chosen method
    print(f"\n2. Generating temporal embeddings ({temporal_method} method)...")

    if temporal_method == 'simple':
        temporal_emb = generate_temporal_embeddings_simple(graphs, temporal_dim)

    elif temporal_method == 'fast':
        temporal_emb = generate_temporal_embeddings_fast(
            graphs,
            embedding_dim=temporal_dim,
            window_size=5,
            walks_per_node=10,
            walk_length=40
        )

    else:  # 'full' - use FastCTDNE class
        print("Creating FastCTDNE model...")
        # Create FastCTDNE instance with proper parameters
        ctdne = FastCTDNE(
            graphs,  # Pass graphs directly, not temporal_graph
            embedding_dim=temporal_dim,
            window_size=5,
            walks_per_node=5,  # Reduced for speed
            walk_length=20  # Reduced for speed
        )
        # Call fit_fast method (not fit)
        temporal_emb = ctdne.fit_fast()

    # Combine embeddings
    print("\n3. Combining spatial and temporal embeddings...")
    combined_emb = combine_embeddings(spatial_emb, temporal_emb, combine_method)

    print(f"Generated {len(combined_emb)} combined embeddings")
    return combined_emb

# ============================================
# 5. EVALUATION AND VISUALIZATION
# ============================================

def evaluate_trajectory_classification(embeddings: Dict[str, np.ndarray],
                                      labels: Dict[str, str],
                                      test_size: float = 0.3,
                                      n_repeats: int = 5) -> Dict[str, float]:
    """
    Evaluate embeddings using trajectory classification.
    Follows STWalk paper methodology.
    """
    print(f"\n{'='*60}")
    print("EVALUATING TRAJECTORY CLASSIFICATION")
    print(f"{'='*60}")

    # Prepare data
    X = []
    y = []
    node_ids = []

    for node_id, emb in embeddings.items():
        if node_id in labels:
            X.append(emb)
            y.append(labels[node_id])
            node_ids.append(node_id)

    X = np.array(X)
    y = np.array(y)

    print(f"Dataset size: {len(X)} samples")
    print(f"Classes: {set(y)}")
    print(f"Class distribution: {Counter(y)}")

    # Ensemble classifier (Random Forest + SVM) as in STWalk
    rf = RandomForestClassifier(n_estimators=100, random_state=SEED)
    svm = SVC(kernel='rbf', probability=True, random_state=SEED)
    ensemble = VotingClassifier(
        estimators=[('rf', rf), ('svm', svm)],
        voting='soft'
    )

    accuracies = []
    reports = []

    for i in range(n_repeats):
        print(f"\nRun {i+1}/{n_repeats}")

        # Split data
        X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
            X, y, node_ids, test_size=test_size, stratify=y, random_state=SEED+i
        )

        # Cross-validation for hyperparameter tuning
        skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=SEED+i)

        best_score = 0
        best_clf = None

        for train_idx, val_idx in skf.split(X_train, y_train):
            X_tr, X_val = X_train[train_idx], X_train[val_idx]
            y_tr, y_val = y_train[train_idx], y_train[val_idx]

            clf = ensemble.fit(X_tr, y_tr)
            score = clf.score(X_val, y_val)

            if score > best_score:
                best_score = score
                best_clf = clf

        # Train on full training set with best classifier
        best_clf.fit(X_train, y_train)

        # Evaluate
        y_pred = best_clf.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        accuracies.append(accuracy)

        # Store report
        report = classification_report(y_test, y_pred, output_dict=True)
        reports.append(report)

        print(f"  Accuracy: {accuracy:.4f}")

    # Calculate statistics
    mean_accuracy = np.mean(accuracies)
    std_accuracy = np.std(accuracies)

    # Aggregate classification reports
    avg_report = {}
    for metric in ['precision', 'recall', 'f1-score']:
        avg_report[metric] = {}
        for class_name in set(y):
            scores = [r[class_name][metric] for r in reports if class_name in r]
            avg_report[metric][class_name] = np.mean(scores) if scores else 0.0

    print(f"\n{'='*40}")
    print("FINAL RESULTS")
    print(f"{'='*40}")
    print(f"Mean Accuracy: {mean_accuracy:.4f} ± {std_accuracy:.4f}")
    print(f"Accuracy over {n_repeats} runs: {accuracies}")

    return {
        'mean_accuracy': mean_accuracy,
        'std_accuracy': std_accuracy,
        'accuracies': accuracies,
        'classification_report': avg_report,
        'embeddings': embeddings,
        'labels': labels
    }

def visualize_embeddings(embeddings: Dict[str, np.ndarray],
                        labels: Dict[str, str],
                        title: str = "Embedding Visualization"):
    """
    Visualize embeddings using PCA.
    """
    X = []
    y = []

    for node_id, emb in embeddings.items():
        if node_id in labels:
            X.append(emb)
            y.append(labels[node_id])

    X = np.array(X)

    # Apply PCA
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X)

    # Plot
    plt.figure(figsize=(10, 8))

    unique_labels = list(set(y))
    colors = plt.cm.Set3(np.linspace(0, 1, len(unique_labels)))

    for label, color in zip(unique_labels, colors):
        mask = np.array(y) == label
        plt.scatter(X_pca[mask, 0], X_pca[mask, 1],
                   label=label, color=color, alpha=0.7, s=50)

    plt.title(title, fontsize=14)
    plt.xlabel("PC1", fontsize=12)
    plt.ylabel("PC2", fontsize=12)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()

    print(f"Explained variance ratio: {pca.explained_variance_ratio_}")

def perform_change_point_detection(embeddings: Dict[str, np.ndarray],
                                  labels: Dict[str, str]):
    """
    Perform change point detection analysis as in STWalk Section 4.4.
    """
    print(f"\n{'='*60}")
    print("CHANGE POINT DETECTION ANALYSIS")
    print(f"{'='*60}")

    # Group embeddings by node (strip time suffix)
    node_sequences = defaultdict(list)
    node_labels = defaultdict(list)

    for node_time_id, emb in embeddings.items():
        # Parse node_id_timestamp format
        if '_t' in node_time_id:
            parts = node_time_id.rsplit('_t', 1)
            if len(parts) == 2:
                node_id, time_str = parts
                try:
                    time_idx = int(time_str)
                    node_sequences[node_id].append((time_idx, emb))
                    if node_time_id in labels:
                        node_labels[node_id].append((time_idx, labels[node_time_id]))
                except:
                    continue

    # Analyze each node's trajectory
    change_points_by_node = {}

    for node_id, seq in node_sequences.items():
        seq.sort(key=lambda x: x[0])  # Sort by time
        times, embs = zip(*seq)

        if len(embs) < 2:
            continue

        # Calculate cosine similarity between consecutive embeddings
        similarities = []
        for i in range(len(embs) - 1):
            sim = np.dot(embs[i], embs[i+1]) / (np.linalg.norm(embs[i]) * np.linalg.norm(embs[i+1]))
            similarities.append(sim)

        # Find change points (where similarity drops below threshold)
        threshold = np.mean(similarities) - np.std(similarities)
        change_points = []
        for i, sim in enumerate(similarities):
            if sim < threshold:
                change_points.append(times[i])

        change_points_by_node[node_id] = {
            'times': times,
            'similarities': similarities,
            'change_points': change_points,
            'labels': dict(node_labels.get(node_id, []))
        }

    # Aggregate statistics
    all_change_intervals = []
    for node_data in change_points_by_node.values():
        change_points = node_data['change_points']
        if len(change_points) >= 2:
            intervals = np.diff(sorted(change_points))
            all_change_intervals.extend(intervals)

    if all_change_intervals:
        print(f"\nChange Point Statistics:")
        print(f"  Number of nodes analyzed: {len(change_points_by_node)}")
        print(f"  Total change points: {sum(len(data['change_points']) for data in change_points_by_node.values())}")
        print(f"  Average interval between changes: {np.mean(all_change_intervals):.2f} time steps")
        print(f"  Std of intervals: {np.std(all_change_intervals):.2f} time steps")

        # Plot histogram
        plt.figure(figsize=(10, 6))
        plt.hist(all_change_intervals, bins=20, alpha=0.7, color='skyblue', edgecolor='black')
        plt.title('Distribution of Intervals Between Change Points', fontsize=14)
        plt.xlabel('Time Steps Between Changes', fontsize=12)
        plt.ylabel('Frequency', fontsize=12)
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.show()

    return change_points_by_node

def arithmetic_operations_analysis(embeddings: Dict[str, np.ndarray],
                                  labels: Dict[str, str]):
    """
    Perform arithmetic operations on embeddings as in STWalk Section 4.5.
    """
    print(f"\n{'='*60}")
    print("ARITHMETIC OPERATIONS ANALYSIS")
    print(f"{'='*60}")

    # Group embeddings by class
    class_embeddings = defaultdict(list)
    class_centroids = {}

    for node_id, emb in embeddings.items():
        if node_id in labels:
            class_embeddings[labels[node_id]].append(emb)

    # Calculate class centroids
    for class_name, embs in class_embeddings.items():
        class_centroids[class_name] = np.mean(embs, axis=0)

    # Perform arithmetic operations
    print("\nClass centroids:")
    for class_name, centroid in class_centroids.items():
        print(f"  {class_name}: vector shape {centroid.shape}")

    if len(class_centroids) >= 2:
        # Example: (ClassA - ClassB) + ClassC
        classes = list(class_centroids.keys())
        print(f"\nAvailable classes: {classes}")

        if len(classes) >= 3:
            # Try: (interdisciplinary - expert) + other_expert
            # This is simplified - you should adapt based on your actual classes
            vec_diff = class_centroids[classes[0]] - class_centroids[classes[1]]
            vec_result = vec_diff + class_centroids[classes[2]]

            print(f"\nOperation: {classes[0]} - {classes[1]} + {classes[2]}")
            print(f"Result vector norm: {np.linalg.norm(vec_result):.4f}")

            # Find nearest class centroid
            distances = {}
            for class_name, centroid in class_centroids.items():
                dist = np.linalg.norm(vec_result - centroid)
                distances[class_name] = dist

            nearest_class = min(distances, key=distances.get)
            print(f"Nearest class to result: {nearest_class} (distance: {distances[nearest_class]:.4f})")

            # Visualize
            plot_arithmetic_operations(class_centroids, vec_result, classes)

    return class_centroids

def plot_arithmetic_operations(class_centroids: Dict[str, np.ndarray],
                              result_vector: np.ndarray,
                              classes: List[str]):
    """
    Visualize arithmetic operations in 2D PCA space.
    """
    # Prepare data
    vectors = list(class_centroids.values()) + [result_vector]
    labels = list(class_centroids.keys()) + ['Result']

    # Apply PCA
    pca = PCA(n_components=2)
    vectors_2d = pca.fit_transform(vectors)

    # Plot
    plt.figure(figsize=(10, 8))

    # Plot class centroids
    for i, (label, vec_2d) in enumerate(zip(labels[:-1], vectors_2d[:-1])):
        plt.scatter(vec_2d[0], vec_2d[1], s=200, label=label, alpha=0.8)
        plt.annotate(label, (vec_2d[0], vec_2d[1]),
                    fontsize=12, ha='center', va='center')

    # Plot result
    result_2d = vectors_2d[-1]
    plt.scatter(result_2d[0], result_2d[1], s=300, marker='*',
               label='Result', color='red', alpha=0.8)
    plt.annotate('Result', (result_2d[0], result_2d[1]),
                fontsize=12, ha='center', va='center', color='red')

    # Draw operation arrows
    plt.quiver(vectors_2d[0][0], vectors_2d[0][1],
              vectors_2d[1][0] - vectors_2d[0][0],
              vectors_2d[1][1] - vectors_2d[0][1],
              angles='xy', scale_units='xy', scale=1,
              color='gray', alpha=0.5, width=0.005)

    plt.title('Arithmetic Operations on Embeddings', fontsize=14)
    plt.xlabel("PC1", fontsize=12)
    plt.ylabel("PC2", fontsize=12)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()

# ============================================
# 6. MAIN EXPERIMENT PIPELINE
# ============================================

def run_experiment(dataset_path: str,
                   dataset_name: str,
                   time_window: int = 5,
                   spatial_dim: int = 64,
                   temporal_dim: int = 64,
                   combine_method: str = 'add',
                   n_repeats: int = 5):
    """
    Complete experiment pipeline for one dataset.
    Now handles DBLP, EPINION, and CIAO datasets.
    """
    print(f"\n{'='*80}")
    print(f"EXPERIMENT: {dataset_name.upper()}")
    print(f"{'='*80}")
    
    # 1. Load data
    graphs = load_graphml_files(dataset_path, dataset_name)
    
    if not graphs:
        print(f"No graphs loaded from {dataset_path}")
        return None
    
    print(f"Loaded {len(graphs)} graph snapshots")
    print(f"Nodes per snapshot: {[len(G.nodes()) for G in graphs]}")
    
    # 2. Generate labels based on dataset type
    dataset_lower = dataset_name.lower()
    
    if 'dblp' in dataset_lower:
        # DBLP dataset
        labels = {}
        for i, G in enumerate(graphs):
            for node in G.nodes():
                node_str = str(node)
                label_key = f"{node_str}_t{i}"
                # Use degree-based labeling for demonstration
                # In real DBLP, you'd use conference/venue information
                if G.degree(node) > np.median(list(dict(G.degree()).values())):
                    labels[label_key] = "Expert Researcher"
                else:
                    labels[label_key] = "Interdisciplinary Researcher"
        print(f"Generated DBLP labels: {Counter(labels.values())}")
    
    elif 'epinion' in dataset_lower or 'ciao' in dataset_lower:
        # Epinion/CIAO datasets
        labels = preprocess_review_dataset(graphs, dataset_name)
        print(f"Generated {dataset_name} labels: {Counter(labels.values())}")
    
    else:
        # Unknown dataset - create generic labels
        print(f"Unknown dataset {dataset_name}, creating generic labels...")
        labels = {}
        for i, G in enumerate(graphs):
            for node in G.nodes():
                node_str = str(node)
                label_key = f"{node_str}_t{i}"
                labels[label_key] = random.choice(["Class_A", "Class_B"])
    
    # 3. Generate embeddings using FAST method
    print("\nGenerating trajectory embeddings...")
    embeddings = generate_trajectory_embeddings_fast(
        graphs,
        time_window=time_window,
        spatial_dim=spatial_dim,
        temporal_dim=temporal_dim,
        combine_method=combine_method,
        temporal_method='simple'  # Use 'simple' for speed, change to 'fast' or 'full' for better accuracy
    )
    
    # 4. Verify label-embedding alignment
    common_keys = set(embeddings.keys()) & set(labels.keys())
    print(f"\nLabel-Embedding alignment: {len(common_keys)} common keys")
    
    if len(common_keys) == 0:
        print("ERROR: No overlap between embeddings and labels!")
        print("Sample embedding keys:", list(embeddings.keys())[:5])
        print("Sample label keys:", list(labels.keys())[:5])
        return None
    
    # Filter to common keys only
    filtered_embeddings = {k: embeddings[k] for k in common_keys}
    filtered_labels = {k: labels[k] for k in common_keys}
    
    # 5. Evaluate classification
    results = evaluate_trajectory_classification(
        filtered_embeddings,
        filtered_labels,
        n_repeats=n_repeats
    )
    
    # 6. Visualize embeddings
    visualize_embeddings(
        filtered_embeddings,
        filtered_labels,
        title=f"{dataset_name} - Embedding Visualization"
    )
    
    # 7. Change point detection
    change_points = perform_change_point_detection(filtered_embeddings, filtered_labels)
    
    # 8. Arithmetic operations analysis
    centroids = arithmetic_operations_analysis(filtered_embeddings, filtered_labels)
    
    # Store results
    experiment_results = {
        'dataset': dataset_name,
        'time_window': time_window,
        'spatial_dim': spatial_dim,
        'temporal_dim': temporal_dim,
        'combine_method': combine_method,
        'num_graphs': len(graphs),
        'num_embeddings': len(filtered_embeddings),
        'classification_results': results,
        'change_points': change_points,
        'class_centroids': centroids
    }
    
    return experiment_results
# def run_experiment(dataset_path: str,
#                    dataset_name: str,
#                    time_window: int = 5,
#                    spatial_dim: int = 64,
#                    temporal_dim: int = 64,
#                    combine_method: str = 'add',
#                    n_repeats: int = 5):
#     """
#     Complete experiment pipeline for one dataset.
#     """
#     print(f"\n{'='*80}")
#     print(f"EXPERIMENT: {dataset_name.upper()}")
#     print(f"{'='*80}")

#     # 1. Load data
#     graphs = load_graphml_files(dataset_path, dataset_name)

#     if not graphs:
#         print(f"No graphs loaded from {dataset_path}")
#         return None

#     # 2. Generate labels (adapt based on dataset)
#     if 'dblp' in dataset_name.lower():
#         graphs, labels = preprocess_dblp_data(graphs, time_window)
#     else:
#         # For Epinion/CIAO, create mock labels for demonstration
#         # In practice, you should load actual labels
#         labels = {}
#         for i, G in enumerate(graphs):
#             for node in G.nodes():
#                 node_id = f"{node}_t{i}"
#                 labels[node_id] = random.choice(["Class_A", "Class_B"])

#     # 3. Generate embeddings
#     embeddings = generate_trajectory_embeddings_fast(  # CHANGED TO _fast
#         graphs,
#         time_window=time_window,
#         spatial_dim=spatial_dim,
#         temporal_dim=temporal_dim,
#         combine_method=combine_method,
#         temporal_method='simple'  # Use 'simple' for fastest results
#     )

#     # 4. Evaluate classification
#     results = evaluate_trajectory_classification(
#         embeddings,
#         labels,
#         n_repeats=n_repeats
#     )

#     # 5. Visualize embeddings
#     visualize_embeddings(
#         embeddings,
#         labels,
#         title=f"{dataset_name} - Embedding Visualization"
#     )

#     # 6. Change point detection
#     change_points = perform_change_point_detection(embeddings, labels)

#     # 7. Arithmetic operations analysis
#     centroids = arithmetic_operations_analysis(embeddings, labels)

#     # Store results
#     experiment_results = {
#         'dataset': dataset_name,
#         'time_window': time_window,
#         'spatial_dim': spatial_dim,
#         'temporal_dim': temporal_dim,
#         'combine_method': combine_method,
#         'num_graphs': len(graphs),
#         'num_embeddings': len(embeddings),
#         'classification_results': results,
#         'change_points': change_points,
#         'class_centroids': centroids
#     }

#     return experiment_results

def compare_with_baselines(experiment_results: Dict,
                          baseline_accuracies: Dict[str, List[float]]):
    """
    Compare your results with STWalk baseline accuracies.
    """
    print(f"\n{'='*60}")
    print("COMPARISON WITH BASELINES")
    print(f"{'='*60}")

    your_accuracy = experiment_results['classification_results']['mean_accuracy']
    your_std = experiment_results['classification_results']['std_accuracy']

    print(f"\nYour Model Performance:")
    print(f"  Accuracy: {your_accuracy:.4f} ± {your_std:.4f}")

    print(f"\nBaseline Performance (from STWalk paper):")
    for method, accuracies in baseline_accuracies.items():
        if accuracies:
            mean_acc = np.mean(accuracies)
            std_acc = np.std(accuracies) if len(accuracies) > 1 else 0.0
            print(f"  {method}: {mean_acc:.4f} ± {std_acc:.4f}")

            # Calculate improvement
            improvement = your_accuracy - mean_acc
            if improvement > 0:
                print(f"    → Your model is {improvement*100:.2f}% better")
            else:
                print(f"    → Baseline is {abs(improvement)*100:.2f}% better")

# ============================================
# 7. COLAB-SPECIFIC SETUP AND RUN
# ============================================

def setup_colab():
    """Setup for Google Colab environment."""
    from google.colab import drive
    drive.mount('/content/drive')

    # Create directory structure
    os.makedirs('/content/data', exist_ok=True)
    os.makedirs('/content/results', exist_ok=True)
    os.makedirs('/content/embeddings', exist_ok=True)

    print("Colab setup complete!")
    print("Please upload your .graphml files to /content/data/")

def save_results(experiment_results: Dict, filename: str):
    """Save experiment results to file."""
    import pickle

    filepath = f'/content/results/{filename}.pkl'
    with open(filepath, 'wb') as f:
        pickle.dump(experiment_results, f)

    print(f"Results saved to {filepath}")

def load_results(filename: str):
    """Load experiment results from file."""
    import pickle

    filepath = f'/content/results/{filename}.pkl'
    with open(filepath, 'rb') as f:
        return pickle.load(f)

# ============================================
# 8. MAIN EXECUTION
# ============================================

def main():
    """
    Main execution function for Colab.
    Now handles DBLP, EPINION, and CIAO datasets.
    """
    # Setup Colab
    from google.colab import drive
    drive.mount('/content/drive')
    
    # Create directory structure
    os.makedirs('/content/data', exist_ok=True)
    os.makedirs('/content/results', exist_ok=True)
    os.makedirs('/content/embeddings', exist_ok=True)
    
    # Define your dataset paths (UPDATE THESE TO YOUR ACTUAL PATHS)
    # datasets = {
    #     'DBLP': '/content/drive/MyDrive/your_datasets/dblp/',      # Update this path
    #     'EPINION': '/content/drive/MyDrive/your_datasets/epinion/', # Update this path
    #     'CIAO': '/content/drive/MyDrive/your_datasets/ciao/'        # Update this path
    # }

    datasets = {
        'DBLP': '/content/data/dblp/',  # Update with your path
        'EPINION': '/content/data/epinion/',  # Update with your path
        'CIAO': '/content/data/ciao/'  # Update with your path
    }
    
    # Define baseline accuracies from STWalk paper (Table 2)
    baseline_accuracies = {
        'Node PageRank': [0.7042, 0.6194, 0.7453],
        'Avg DeepWalk': [0.7261, 0.7021, 0.7153],
        'LSTM-AE': [0.7389, 0.7331, 0.7432],
        'STWalk1': [0.7766, 0.7043, 0.8372],
        'STWalk2': [0.7874, 0.7753, 0.7825]
    }
    
    all_results = {}
    
    # Configuration for each dataset (different settings per dataset)
    dataset_configs = {
        'DBLP': [
            {'spatial_dim': 64, 'temporal_dim': 64, 'time_window': 5},
            {'spatial_dim': 64, 'temporal_dim': 64, 'time_window': 10},
            {'spatial_dim': 128, 'temporal_dim': 128, 'time_window': 10},
        ],
        'EPINION': [
            {'spatial_dim': 64, 'temporal_dim': 64, 'time_window': 5},
            {'spatial_dim': 64, 'temporal_dim': 64, 'time_window': 10},
            {'spatial_dim': 128, 'temporal_dim': 128, 'time_window': 10},
        ],
        'CIAO': [
            {'spatial_dim': 64, 'temporal_dim': 64, 'time_window': 5},
            {'spatial_dim': 64, 'temporal_dim': 64, 'time_window': 10},
            {'spatial_dim': 128, 'temporal_dim': 128, 'time_window': 10},
        ]
    }
    
    # Run experiments for each dataset that exists
    for dataset_name, dataset_path in datasets.items():
        if os.path.exists(dataset_path):
            print(f"\n{'#'*80}")
            print(f"STARTING EXPERIMENT FOR {dataset_name}")
            print(f"{'#'*80}")
            
            # Check if directory has .graphml files
            graphml_files = [f for f in os.listdir(dataset_path) if f.endswith('.graphml')]
            if not graphml_files:
                print(f"WARNING: No .graphml files found in {dataset_path}")
                continue
            
            print(f"Found {len(graphml_files)} graph files")
            
            dataset_results = {}
            configs = dataset_configs[dataset_name]
            
            for i, config in enumerate(configs):
                print(f"\n{'='*60}")
                print(f"Configuration {i+1}/{len(configs)}:")
                print(f"  Spatial dim: {config['spatial_dim']}")
                print(f"  Temporal dim: {config['temporal_dim']}")
                print(f"  Time window: {config['time_window']}")
                print(f"{'='*60}")
                
                try:
                    results = run_experiment(
                        dataset_path=dataset_path,
                        dataset_name=dataset_name,
                        time_window=config['time_window'],
                        spatial_dim=config['spatial_dim'],
                        temporal_dim=config['temporal_dim'],
                        combine_method='add',
                        n_repeats=3  # Use 3 for quick testing, 5 for final results
                    )
                    
                    if results:
                        dataset_results[f"config_{i}"] = results
                        
                        # Compare with baselines
                        compare_with_baselines(results, baseline_accuracies)
                        
                        # Save intermediate results
                        save_results(results, f"{dataset_name}_config_{i}")
                        
                except Exception as e:
                    print(f"Error in configuration {i}: {e}")
                    import traceback
                    traceback.print_exc()
                    continue
            
            all_results[dataset_name] = dataset_results
    
    # Generate summary report
    print(f"\n{'='*80}")
    print("EXPERIMENT SUMMARY")
    print(f"{'='*80}")
    
    summary_table = []
    for dataset_name, config_results in all_results.items():
        print(f"\n{dataset_name}:")
        for config_name, results in config_results.items():
            acc = results['classification_results']['mean_accuracy']
            std = results['classification_results']['std_accuracy']
            print(f"  {config_name}: Accuracy = {acc:.4f} ± {std:.4f}")
            summary_table.append({
                'Dataset': dataset_name,
                'Configuration': config_name,
                'Accuracy': f"{acc:.4f} ± {std:.4f}"
            })
    
    # Create summary DataFrame
    if summary_table:
        df_summary = pd.DataFrame(summary_table)
        print("\nSummary Table:")
        print(df_summary.to_string(index=False))
        
        # Save summary
        df_summary.to_csv('/content/results/summary.csv', index=False)
    
    # Save all results
    save_results(all_results, 'all_experiments_final')
    
    print("\n" + "="*80)
    print("EXPERIMENTS COMPLETE!")
    print("="*80)
# def main():
#     """
#     Main execution function for Colab.
#     Modify this based on your actual dataset paths.
#     """
#     # Setup Colab
#     setup_colab()

#     # Define your dataset paths
#     datasets = {
#         'DBLP': '/content/data/dblp/',  # Update with your path
#         # 'EPINION': '/content/data/epinion/',  # Update with your path
#         # 'CIAO': '/content/data/ciao/'  # Update with your path
#     }

#     # Define baseline accuracies from STWalk paper (Table 2)
#     # These are example values - replace with actual values from the paper
#     baseline_accuracies = {
#         'Node PageRank': [0.7042, 0.6194, 0.7453],  # Example for 64-dim, window 5
#         'Avg DeepWalk': [0.7261, 0.7021, 0.7153],
#         'LSTM-AE': [0.7389, 0.7331, 0.7432],
#         'STWalk1': [0.7766, 0.7043, 0.8372],
#         'STWalk2': [0.7874, 0.7753, 0.7825]
#     }

#     all_results = {}

#     # Run experiments for each dataset
#     for dataset_name, dataset_path in datasets.items():
#         if os.path.exists(dataset_path):
#             print(f"\n{'#'*80}")
#             print(f"STARTING EXPERIMENT FOR {dataset_name}")
#             print(f"{'#'*80}")

#             # Test different configurations
#             configs = [
#                 {'spatial_dim': 64, 'temporal_dim': 64, 'time_window': 5},
#                 {'spatial_dim': 64, 'temporal_dim': 64, 'time_window': 10},
#                 {'spatial_dim': 128, 'temporal_dim': 128, 'time_window': 10},
#             ]

#             dataset_results = {}

#             for i, config in enumerate(configs):
#                 print(f"\nConfiguration {i+1}/{len(configs)}:")
#                 print(f"  Spatial dim: {config['spatial_dim']}")
#                 print(f"  Temporal dim: {config['temporal_dim']}")
#                 print(f"  Time window: {config['time_window']}")

#                 results = run_experiment(
#                     dataset_path=dataset_path,
#                     dataset_name=dataset_name,
#                     time_window=config['time_window'],
#                     spatial_dim=config['spatial_dim'],
#                     temporal_dim=config['temporal_dim'],
#                     combine_method='add',
#                     n_repeats=3  # Use 5 for final results
#                 )

#                 if results:
#                     dataset_results[f"config_{i}"] = results

#                     # Compare with baselines
#                     compare_with_baselines(results, baseline_accuracies)

#                     # Save intermediate results
#                     save_results(results, f"{dataset_name}_config_{i}")

#             all_results[dataset_name] = dataset_results

#     # Generate summary report
#     print(f"\n{'='*80}")
#     print("EXPERIMENT SUMMARY")
#     print(f"{'='*80}")

#     for dataset_name, config_results in all_results.items():
#         print(f"\n{dataset_name}:")
#         for config_name, results in config_results.items():
#             acc = results['classification_results']['mean_accuracy']
#             std = results['classification_results']['std_accuracy']
#             print(f"  {config_name}: Accuracy = {acc:.4f} ± {std:.4f}")

#     # Save all results
#     save_results(all_results, 'all_experiments_final')

#     print("\n" + "="*80)
#     print("EXPERIMENTS COMPLETE!")
#     print("="*80)

# # ============================================
# # 9. QUICK TEST WITH SAMPLE DATA
# # ============================================

# def quick_test():
#     """
#     Quick test with a small sample to verify the pipeline works.
#     """
#     print("Running quick test with sample data...")

#     # Create a simple test graph
#     G1 = nx.erdos_renyi_graph(20, 0.3, seed=SEED)
#     G2 = nx.erdos_renyi_graph(25, 0.3, seed=SEED+1)
#     G3 = nx.erdos_renyi_graph(30, 0.3, seed=SEED+2)

#     graphs = [G1, G2, G3]

#     # Create mock labels
#     labels = {}
#     for i, G in enumerate(graphs):
#         for node in G.nodes():
#             node_id = f"{node}_t{i}"
#             labels[node_id] = "Class_A" if node % 2 == 0 else "Class_B"

#     # Generate embeddings
#     print("\nGenerating embeddings...")
#     embeddings = generate_trajectory_embeddings(
#         graphs,
#         time_window=2,
#         spatial_dim=32,
#         temporal_dim=32,
#         combine_method='add'
#     )

#     # Evaluate
#     print("\nEvaluating...")
#     results = evaluate_trajectory_classification(
#         embeddings,
#         labels,
#         n_repeats=2
#     )

#     print(f"\nQuick test completed!")
#     print(f"Accuracy: {results['mean_accuracy']:.4f}")

#     return results
# ============================================
# UPDATE YOUR QUICK TEST FUNCTION
# ============================================

def quick_test_fast():
    print("Running FAST quick test...")

    # Create a simple test graph
    G1 = nx.erdos_renyi_graph(20, 0.3, seed=SEED)
    G2 = nx.erdos_renyi_graph(25, 0.3, seed=SEED+1)
    G3 = nx.erdos_renyi_graph(30, 0.3, seed=SEED+2)

    graphs = [G1, G2, G3]

    # Generate embeddings
    embeddings = generate_trajectory_embeddings_fast(
        graphs,
        time_window=2,
        spatial_dim=32,
        temporal_dim=32,
        combine_method='add',
        temporal_method='simple'
    )

    # Create labels with SAME format as embeddings
    labels = {}
    for i, G in enumerate(graphs):
        for node in G.nodes():
            node_str = str(node)
            # Create label key matching embedding key format
            label_key = f"{node_str}_t{i}"
            labels[label_key] = "Class_A" if node % 2 == 0 else "Class_B"

    # Debug: Check if keys match
    print(f"\nDebug: Embedding keys: {list(embeddings.keys())[:5]}")
    print(f"Debug: Label keys: {list(labels.keys())[:5]}")

    # Check overlap
    overlapping = set(embeddings.keys()) & set(labels.keys())
    print(f"Debug: {len(overlapping)} overlapping keys")

    # Evaluate
    print("\nEvaluating...")
    results = evaluate_trajectory_classification(embeddings, labels, n_repeats=2)

    print(f"\nQuick test completed!")
    print(f"Accuracy: {results['mean_accuracy']:.4f}")

    return results

# ============================================
# RUN THE PIPELINE
# ============================================

if __name__ == "__main__":
    # First check if we want to run quick test or full experiment
    import sys
    
    print("="*80)
    print("DEEP HUB + CTDNE TEMPORAL GRAPH EMBEDDING")
    print("="*80)
    
    # Ask user what to run
    # print("\nOptions:")
    # print("1. Run quick test (synthetic data)")
    # print("2. Run full experiment (real datasets)")
    
    # choice = input("\nEnter choice (1 or 2): ").strip()
    
    # if choice == '1':
    #     print("\nStarting quick test...")
        # quick_test_fast()
    # elif choice == '2':
    print("\nStarting full experiment...")
        # Check dataset paths before running
    # drive_path = input("\nEnter path to datasets in Google Drive (e.g., MyDrive/datasets/): ").strip()
        
        # Update dataset paths
    # base_path = f"/content/drive/MyDrive/{drive_path}"
    base_path = f"/content/data"
        
        # Check each dataset
    datasets_to_run = []
    for dataset in ['dblp', 'epinion', 'ciao']:
        dataset_path = os.path.join(base_path, dataset)
        if check_dataset_structure(dataset_path, dataset.upper()):
            datasets_to_run.append(dataset.upper())
        
    if datasets_to_run:
        print(f"\nDatasets to process: {datasets_to_run}")
        main()  # This will use the updated paths in the main function
    else:
        print("\nNo valid datasets found! Please check your paths.")
    # else:
    #     print("Invalid choice. Exiting.")
# if __name__ == "__main__":
#     # Uncomment based on what you want to run

#     # Option 1: Quick test (recommended first)
#     print("Starting quick test...")
#     # quick_test_results = quick_test_fast()

#     # Option 2: Full experiment (requires data upload)
#     main()