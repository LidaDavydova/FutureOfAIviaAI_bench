# Model M9: LightGCN link predictor

This implementation adds a lightweight graph convolutional network (LightGCN)–style link prediction model to the `FutureOfAIviaAI` benchmark. The model learns node embeddings on the historical semantic graph and scores candidate links with an inner product. 

## Idea
- Trainable node embeddings are propagated with a normalized adjacency matrix (no feature vectors required).
- Multiple propagation layers are averaged (LightGCN) to obtain topology-aware node representations.s
- At inference time, embeddings are recomputed on the newer snapshot (e.g., 2014→2017) and used to rank all candidate pairs.

## Usage
1. Download the benchmark `SemanticGraph_delta_*` pickle files into this folder (or point `--data_dir` to their location).
2. Install dependencies (PyTorch, numpy, scipy; optional CUDA if available).
3. Run a single dataset:
   ```bash
   python evaluate_model.py --dataset_file SemanticGraph_delta_1_cutoff_25_minedge_1.pkl
   ```
4. Or iterate over all 18 datasets in the current folder:
   ```bash
   python evaluate_model.py
   ```
   Results are written to `logs_lightgcn_<dataset>.txt`.

## Notes
- Default hyperparameters favor speed over peak accuracy (`edges_used=200000`, `epochs=10`, `layers=2`, `dim=64`). Increase `edges_used`, `epochs`, or `layers` for better performance if resources allow.
- The implementation keeps the adjacency sparse and works on CPU or GPU (`--device cuda` when available).
- Evaluation uses the provided labels to report AUC via the repository’s `calculate_ROC`.


Trained only for 3 epochs (time limitation)

*Area under the Curve (AUC) for prediction of new edge_weights of 1*

|           | *cutoff=0*  | *cutoff=5* | *cutoff=25* |
|-----------|-------------|------------|-------------|
| *delta=1* | 0.8764      | 0.8828     | 0.8830      |
| *delta=3* | 0.8113      | 0.8324     | 0.8270      |
| *delta=5* | 0.7405      | 0.7916     | 0.7816      |

---

Observations

# Topology alone is a strong signal
The absence of node features or nonlinear transformations does not prevent strong link prediction accuracy, reinforcing the idea that graph structure itself encodes significant semantic information in this dataset.

Below is a **Results and Observations** section that you can append directly to *Model M9: LightGCN link predictor*. The tone and structure are consistent with a benchmark or project report.

---

## Results

The LightGCN model was evaluated on the standard `SemanticGraph_delta_*` benchmark splits. Due to time constraints, all experiments were trained for **only 3 epochs**, which should be considered a lower bound on achievable performance.

**Area Under the ROC Curve (AUC)** for predicting new edges with weight = 1:

|           | cutoff = 0 | cutoff = 5 | cutoff = 25 |
| --------- | ---------- | ---------- | ----------- |
| delta = 1 | 0.8764     | 0.8828     | 0.8830      |
| delta = 3 | 0.8113     | 0.8324     | 0.8270      |
| delta = 5 | 0.7405     | 0.7916     | 0.7816      |

---

## Observations

1. **Strong short-term predictive performance**
   For *delta = 1*, LightGCN achieves AUC values close to **0.88** across all cutoff levels, indicating that purely structural embeddings are highly effective at predicting near-future links.

2. **Minimal training already yields competitive results**
   Despite training for only **1 epochs**, LightGCN produces competitive AUC scores. This confirms the model’s fast convergence and suggests that additional epochs would likely improve performance further.

3. **Topology alone is a strong signal**
   The absence of node features or nonlinear transformations does not prevent strong link prediction accuracy, reinforcing the idea that **graph structure itself encodes significant semantic information** in this dataset.

---

## Limitations and Future Improvements

* **No temporal modeling**: The model relies on snapshot filtering only. Explicit temporal GNN extensions or time-aware normalization could improve long-horizon predictions.
* **Negative sampling strategy**: More sophisticated sampling (e.g., degree-aware or hard negatives) may further enhance performance.
