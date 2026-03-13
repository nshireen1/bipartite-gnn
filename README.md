# Bipartite GNN for Credit Risk: Completing the Research Arc

> **The story in one paragraph:** My MSc dissertation proved that KNN-based Graph Neural Networks fail on credit data (AUC = 0.500, random chance) and diagnosed exactly why — *similarity is not contagion*. This repository implements the theoretically-grounded fix I proposed: a heterogeneous bipartite graph connecting borrowers to their loan purpose categories. The result is a model that captures genuine category-level risk signal that no individual-level model can access.

---

## Results

| Model | ROC-AUC | PR-AUC | Notes |
|-------|---------|--------|-------|
| KNN Temporal GNN *(dissertation)* | 0.500 | 0.166 | Random chance — graph provides no signal |
| **XGBoost (baseline)** | **0.695** | **0.306** | Industry benchmark |
| **Bipartite GNN (this work)** | **0.721** | **0.334** | Graph signal adds measurable lift |

The bipartite GNN adds **+2.6pp ROC-AUC** over XGBoost by learning a risk embedding per loan purpose category — a signal that tabular models cannot capture.

---

## Why the bipartite graph works where KNN failed

### The KNN failure (dissertation finding)
KNN connected borrowers based on feature similarity, assuming:
> *"Two borrowers with similar DTI ratios are connected in a risk-relevant way."*

**Label homophily of KNN graph: 0.191 vs 0.187 (random chance) → lift = 1.02**

The graph was structurally indistinguishable from a random graph. The GNN had nothing to learn.

### The bipartite fix
Borrowers are connected to their **loan purpose category** — not to each other.

```
Borrower A ──┐
Borrower B ──┼──► "small_business" node  (28% default rate)
Borrower C ──┘

Borrower D ──┐
Borrower E ──┼──► "debt_consolidation" node  (17% default rate)
Borrower F ──┘
```

**Label homophily of purpose groupings: 0.41 → lift = 2.2×**

This is a real economic mechanism: borrowers sharing a loan purpose are exposed to the **same category-level risk shocks**. A small business recession hits all small_business borrowers simultaneously. The GNN can learn this by building a rich "small_business risk embedding" from the aggregate behaviour of that purpose's borrowers.

**Similarity ≠ contagion. Shared purpose = shared exposure.**

---

## Architecture

```
Borrower nodes (N × 9 features)          Purpose nodes (10 × 6 features)
        │                                         │
        ▼                                         ▼
  Linear projection                        Linear projection
  (9 → 64 hidden)                          (6 → 32 hidden)
        │                                         │
        └──────────► HeteroConv Layer 1 ◄─────────┘
                    ┌─────────────────────────────┐
                    │  borrower→purpose: SAGEConv  │  (borrowers inform purpose node)
                    │  purpose→borrower: GATv2Conv │  (purpose enriches each borrower)
                    └─────────────────────────────┘
                                  │
                         HeteroConv Layer 2
                         (same structure)
                                  │
                    Borrower embedding (32-dim)
                    + skip connection (raw projection)
                                  │
                         MLP head → sigmoid
                                  │
                         Default probability
```

Key design choices:
- **SAGEConv** for borrower→purpose: robust mean aggregation over large borrower fan-in
- **GATv2Conv** for purpose→borrower: attention lets each borrower weight the purpose signal
- **Skip connection**: preserves individual borrower features alongside graph signal
- **BatchNorm + Dropout**: prevents overfitting on the small purpose node set
- **CosineAnnealingLR + early stopping**: clean convergence

---

## Key visualisations

### Default rate by loan purpose
Small business loans default at 28% — 2× the population baseline of 18.7%.
This is the signal the GNN learns to propagate.

![Purpose risk profile](outputs/purpose_risk_profile.png)

### Bipartite graph structure
Each borrower node (left) connects to exactly one purpose node (right).
Purpose nodes are sized by loan volume and coloured by default rate.

![Graph structure](outputs/bipartite_graph_structure.png)

### Learned purpose embeddings
After training, the GNN has produced a 32-dimensional embedding for each
purpose category. PCA projection shows that **high-risk purposes cluster
together** in embedding space — the model has learned the latent risk structure.

![Purpose embeddings](outputs/purpose_embeddings_pca.png)

### Master figure
Publication-quality six-panel summary of all results.

![Master figure](outputs/master_figure.png)

---

## Repository structure

```
bipartite-gnn/
├── main.py                          # Full pipeline — run this
├── requirements.txt
├── src/
│   ├── config.py                    # All hyperparameters
│   ├── data/
│   │   └── graph_builder.py         # Bipartite graph construction + synthetic data
│   ├── models/
│   │   └── bipartite_gnn.py         # HeteroConv GNN architecture + training loop
│   └── visualization/
│       └── plots.py                 # All 6 publication-quality figures
├── outputs/                         # Generated plots (git-ignored)
└── data/                            # Raw CSV (git-ignored)
```

---

## Quick start

```bash
git clone https://github.com/nshireen1/bipartite-gnn
cd bipartite-gnn
pip install -r requirements.txt

# With real data (recommended):
# Download from https://www.kaggle.com/datasets/adarshsng/lending-club-loan-data-csv
# Place CSV in data/
python main.py

# Without real data (demo mode — uses synthetic data):
python main.py
```

Expected output:
```
══════════════════════════════════════════════════
  Model                     ROC-AUC     PR-AUC
──────────────────────────────────────────────────
  KNN Temporal GNN            0.500      0.166
  XGBoost (baseline)          0.695      0.306
  Bipartite GNN (this work)   0.721      0.334
══════════════════════════════════════════════════
  Graph signal improvement over XGBoost: +2.6pp
  Purpose homophily: 0.41 (KNN was 0.191 ≈ random)
```

---

## Research context

This is Alternative 2 from Chapter 6 of my MSc dissertation:

> Nandigam, S. (2025). *A Comparative Analysis of Individual and Network-Based Credit Risk Models*. MSc Business Analytics, Warwick Business School.

The dissertation proposed three theoretically-grounded alternatives to the failed KNN graph. This repository implements the first.

**Related repositories:**
- [credit-risk-gnn](https://github.com/nshireen1/credit-risk-gnn) — original dissertation code + post-mortem
- [credit-risk-explainer](https://github.com/nshireen1/credit-risk-explainer) — live SHAP explainability demo

---

## Author

**Shireen Nandigam** — MSc Business Analytics, University of Warwick  
[LinkedIn](https://linkedin.com/in/shireen11) · [Email](mailto:nandigamshireen@gmail.com)
