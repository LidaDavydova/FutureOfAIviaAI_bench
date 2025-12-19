## Proposed Method

### Method Overview

I propose to implement **Light Graph Convolutional Network** for link prediction. LightGCN is a simplified GNN architecture originally introduced for recommendation systems, but it naturally extends to general graph link prediction tasks.

Key characteristics of the method:

* **No feature transformation or nonlinearities**: LightGCN removes intermediate weight matrices and activation functions used in standard GCNs.
* **Pure neighborhood aggregation**: Node embeddings are propagated via repeated multiplication with a normalized adjacency matrix.
* **Layer-wise embedding averaging**: Final node embeddings are computed as the mean of embeddings from all propagation layers (including layer 0).
* **BPR loss for link prediction**: Bayesian Personalized Ranking loss is used with negative sampling to optimize pairwise edge ranking.

In this implementation:

* The graph is represented as a **symmetric, degree-normalized sparse adjacency matrix**.
* Propagation uses `torch.sparse.mm`, ensuring memory efficiency for large graphs.
* Embeddings are computed once per epoch and reused across batches.
* Evaluation is performed using **AUC-ROC** on positive and negative edge pairs.

---

## Why This Method Was Chosen

1. **Not currently implemented in the repository**
   Existing methods focus on more classical GNNs or heuristic baselines. LightGCN introduces a structurally distinct approach based purely on linear message passing.

2. **Strong empirical performance with minimal complexity**
   LightGCN has demonstrated competitive or superior results compared to deeper GCN variants while being significantly simpler.

3. **Excellent fit for large, sparse graphs**
   The dataset contains tens of thousands of nodes and hundreds of thousands of edges. LightGCN:

   * Avoids feature transformations
   * Scales well using sparse matrix operations
   * Reduces memory and computational overhead

---

## Expected Benefits

* **Scalability**
  Sparse adjacency matrices and simple propagation allow efficient training on large graphs.

* **Stable optimization**
  Removing nonlinearities and deep transformations reduces gradient instability and overfitting.

* **Interpretability**
  Each layer corresponds directly to k-hop neighborhood aggregation, making results easier to analyze.

* **Strong link prediction performance**
  BPR loss directly optimizes ranking quality, which aligns well with AUC-based evaluation.

* **Low implementation risk**
  The method relies on standard PyTorch operations without requiring custom CUDA kernels or external GNN libraries.

---

## Potential Challenges and Limitations

* **Limited expressive power**
  Without nonlinearities or node features, LightGCN may underperform on graphs where edge formation depends on complex structural patterns.

* **Negative sampling cost**
  Sampling negatives while avoiding existing neighbors can become a bottleneck for high-degree nodes.

* **Recomputing embeddings each batch**
  Although embeddings are computed once per epoch in practice, they remain part of the computation graph, which may increase memory usage.

* **No temporal modeling by default**
  While the dataset is temporal, LightGCN does not inherently model time. Temporal effects must be handled externally (e.g., edge filtering or decay).
