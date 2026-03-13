"""
src/models/bipartite_gnn.py
----------------------------
Heterogeneous Bipartite Graph Neural Network for credit risk.

This is Alternative 2 from the dissertation's Chapter 6 — the
theoretically-grounded fix to the KNN graph failure.

Architecture
------------
The model uses heterogeneous message passing with two edge types:

  borrower ──applied_for──► purpose
  purpose  ──attracts──────► borrower

Pass 1 (borrower → purpose):
  Each purpose node aggregates features from all connected borrowers.
  This lets the "small_business" node learn what its borrowers look like.

Pass 2 (purpose → borrower):
  Each borrower receives the enriched purpose embedding back.
  This enriches the borrower's representation with category-level
  risk information that no individual-level model can capture.

Why this is semantically valid
-------------------------------
Borrowers connected to the same purpose node SHARE exposure to the
same category-level economic risks. A shock to small businesses
(e.g., COVID lockdowns, sector-specific recession) affects all
small_business borrowers simultaneously. The GNN can learn this
shared vulnerability by learning a rich "small_business risk embedding"
that encodes the default patterns of that category.

This is the economic mechanism that was ABSENT in the KNN graph.
"""

from __future__ import annotations
import logging
from typing import Dict, Tuple, List

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.data import HeteroData
from torch_geometric.nn import HeteroConv, GATv2Conv, SAGEConv

from src.config import BIPARTITE_GNN_PARAMS as P, RANDOM_SEED

logger = logging.getLogger(__name__)
torch.manual_seed(RANDOM_SEED)


class BipartiteGNN(nn.Module):
    """
    Two-layer heterogeneous GNN over the borrower-purpose bipartite graph.

    Layer 1: Message passing in BOTH directions simultaneously
             borrower → purpose  (borrowers inform their purpose node)
             purpose  → borrower (purpose node enriches each borrower)

    Layer 2: Second round of the same message passing with updated states

    Output:  MLP head on the final borrower embeddings → default probability
    """

    def __init__(
        self,
        borrower_in_dim: int,
        purpose_in_dim:  int,
        hidden:          int = P["borrower_hidden"],
        purpose_hidden:  int = P["purpose_hidden"],
        output_dim:      int = P["output_dim"],
        heads:           int = P["num_heads"],
        dropout:         float = P["dropout"],
    ) -> None:
        super().__init__()
        self.dropout = dropout

        # ── Input projections ────────────────────────────────────────────
        self.borrower_proj = nn.Linear(borrower_in_dim, hidden)
        self.purpose_proj  = nn.Linear(purpose_in_dim,  purpose_hidden)

        # ── Layer 1: heterogeneous convolution ───────────────────────────
        self.conv1 = HeteroConv({
            ("borrower", "applied_for", "purpose"): SAGEConv(
                (hidden, purpose_hidden), purpose_hidden
            ),
            ("purpose", "attracts", "borrower"): GATv2Conv(
                (purpose_hidden, hidden), output_dim,
                heads=heads, concat=False, dropout=dropout,
                add_self_loops=False,
            ),
        }, aggr="sum")

        # ── Layer 2: second round of message passing ─────────────────────
        self.conv2 = HeteroConv({
            ("borrower", "applied_for", "purpose"): SAGEConv(
                (output_dim, purpose_hidden), purpose_hidden
            ),
            ("purpose", "attracts", "borrower"): GATv2Conv(
                (purpose_hidden, output_dim), output_dim,
                heads=heads, concat=False, dropout=dropout,
                add_self_loops=False,
            ),
        }, aggr="sum")

        # ── Batch normalisation ───────────────────────────────────────────
        self.bn_borrower1 = nn.BatchNorm1d(output_dim)
        self.bn_purpose1  = nn.BatchNorm1d(purpose_hidden)

        # ── Prediction head ───────────────────────────────────────────────
        # Skip connection: concatenate raw borrower features + GNN embedding
        self.head = nn.Sequential(
            nn.Linear(output_dim + hidden, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(dropout / 2),
            nn.Linear(32, 1),
        )

    def forward(
        self,
        x_dict:        Dict[str, torch.Tensor],
        edge_index_dict: Dict,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Parameters
        ----------
        x_dict         : {"borrower": (N_b, d_b), "purpose": (N_p, d_p)}
        edge_index_dict: edge indices for both edge types

        Returns
        -------
        logits     : (N_b,) raw scores for borrower nodes
        embeddings : dict of final node embeddings (for visualisation)
        """
        # Project inputs
        h_b = F.relu(self.borrower_proj(x_dict["borrower"]))
        h_p = F.relu(self.purpose_proj(x_dict["purpose"]))
        h_b_raw = h_b.clone()  # save for skip connection

        # Layer 1
        h1 = self.conv1(
            {"borrower": h_b, "purpose": h_p},
            edge_index_dict,
        )
        h_b = F.dropout(F.relu(self.bn_borrower1(h1["borrower"])), p=self.dropout, training=self.training)
        h_p = F.dropout(F.relu(self.bn_purpose1(h1["purpose"])),   p=self.dropout, training=self.training)

        # Layer 2
        h2 = self.conv2(
            {"borrower": h_b, "purpose": h_p},
            edge_index_dict,
        )
        h_b = F.relu(h2["borrower"])
        h_p = F.relu(h2["purpose"])

        # Skip connection: enrich borrower embedding with raw projection
        h_b_final = torch.cat([h_b, h_b_raw], dim=-1)

        logits = self.head(h_b_final).squeeze(-1)

        embeddings = {
            "borrower": h_b.detach(),
            "purpose":  h_p.detach(),
        }
        return logits, embeddings


def train_epoch(
    model:      BipartiteGNN,
    graph:      HeteroData,
    optimiser:  torch.optim.Optimizer,
    pos_weight: torch.Tensor,
) -> float:
    """Single training epoch. Returns BCE loss."""
    model.train()
    optimiser.zero_grad()

    logits, _ = model(
        {"borrower": graph["borrower"].x, "purpose": graph["purpose"].x},
        {
            ("borrower","applied_for","purpose"): graph["borrower","applied_for","purpose"].edge_index,
            ("purpose","attracts","borrower"):    graph["purpose","attracts","borrower"].edge_index,
        },
    )
    mask   = graph["borrower"].train_mask
    labels = graph["borrower"].y

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    loss = criterion(logits[mask], labels[mask])
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimiser.step()
    return float(loss)


@torch.no_grad()
def evaluate(
    model: BipartiteGNN,
    graph: HeteroData,
    mask_name: str = "val_mask",
) -> Tuple[float, float, torch.Tensor]:
    """
    Evaluate model on a split.

    Returns
    -------
    roc_auc  : float
    pr_auc   : float
    proba    : (N,) probability tensor for all borrower nodes
    """
    from sklearn.metrics import roc_auc_score, average_precision_score

    model.eval()
    logits, embeddings = model(
        {"borrower": graph["borrower"].x, "purpose": graph["purpose"].x},
        {
            ("borrower","applied_for","purpose"): graph["borrower","applied_for","purpose"].edge_index,
            ("purpose","attracts","borrower"):    graph["purpose","attracts","borrower"].edge_index,
        },
    )
    proba  = torch.sigmoid(logits)
    mask   = getattr(graph["borrower"], mask_name)
    labels = graph["borrower"].y

    y_true  = labels[mask].numpy()
    y_score = proba[mask].numpy()

    roc = roc_auc_score(y_true, y_score)
    pr  = average_precision_score(y_true, y_score)
    return roc, pr, proba, embeddings


def train_full(
    graph: HeteroData,
) -> Tuple[BipartiteGNN, List[dict]]:
    """
    Full training loop with early stopping on validation ROC-AUC.

    Returns trained model and epoch history.
    """
    borrower_dim = graph["borrower"].x.shape[1]
    purpose_dim  = graph["purpose"].x.shape[1]

    model     = BipartiteGNN(borrower_dim, purpose_dim)
    optimiser = torch.optim.AdamW(
        model.parameters(),
        lr=P["learning_rate"],
        weight_decay=P["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimiser, T_max=P["epochs"], eta_min=1e-5
    )

    # Class imbalance weight
    n_pos = graph["borrower"].y[graph["borrower"].train_mask].sum()
    n_neg = graph["borrower"].train_mask.sum() - n_pos
    pos_weight = torch.tensor([float(n_neg / n_pos)])

    best_val_auc = 0.0
    best_state   = None
    patience_ctr = 0
    history      = []

    logger.info("Training BipartiteGNN for up to %d epochs...", P["epochs"])

    for epoch in range(1, P["epochs"] + 1):
        loss = train_epoch(model, graph, optimiser, pos_weight)
        scheduler.step()

        val_roc, val_pr, _, _ = evaluate(model, graph, "val_mask")

        history.append({
            "epoch":   epoch,
            "loss":    round(loss, 4),
            "val_auc": round(val_roc, 4),
            "val_pr":  round(val_pr, 4),
        })

        if val_roc > best_val_auc:
            best_val_auc = val_roc
            best_state   = {k: v.clone() for k, v in model.state_dict().items()}
            patience_ctr = 0
        else:
            patience_ctr += 1

        if epoch % 10 == 0:
            logger.info(
                "Epoch %3d | Loss %.4f | Val AUC %.4f | Best %.4f",
                epoch, loss, val_roc, best_val_auc
            )

        if patience_ctr >= P["patience"]:
            logger.info("Early stopping at epoch %d", epoch)
            break

    model.load_state_dict(best_state)
    logger.info("Training complete. Best Val AUC: %.4f", best_val_auc)
    return model, history
