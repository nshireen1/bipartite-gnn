"""
main.py
-------
Full experimental pipeline for the Bipartite GNN credit risk model.

This implements and evaluates Alternative 2 from the dissertation's
Chapter 6, completing the research arc:

  Dissertation: KNN GNN fails (AUC = 0.500)
  This work:    Bipartite GNN learns meaningful graph signal

Run:
    python main.py
"""

import logging
import sys
import numpy as np
import torch
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

from src.config import OUTPUT_DIR, RAW_DATA_PATH, RANDOM_SEED
from src.data.graph_builder import (
    load_and_prepare, build_bipartite_graph, make_synthetic_graph
)
from src.models.bipartite_gnn import train_full, evaluate
from src.visualization.plots import (
    plot_purpose_risk_profile,
    plot_bipartite_graph_structure,
    plot_purpose_embeddings,
    plot_model_comparison,
    plot_training_curves,
    plot_master_figure,
)

import xgboost as xgb
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.preprocessing import StandardScaler
from src.config import XGBOOST_PARAMS, BORROWER_FEATURES


def run_xgboost(df):
    """Train and evaluate XGBoost baseline on the same data."""
    from src.config import TRAIN_MONTHS, VAL_MONTHS, TEST_MONTHS
    import pandas as pd

    # Feature engineering matching the GNN input
    all_feats = BORROWER_FEATURES + ["purpose_clean"]
    df_enc = pd.get_dummies(df[all_feats + ["is_default"]], columns=["purpose_clean"])

    feature_cols = [c for c in df_enc.columns if c != "is_default"]

    train = df[df["issue_month"].isin(TRAIN_MONTHS)].index
    test  = df[df["issue_month"].isin(TEST_MONTHS)].index

    X_train = df_enc.loc[train, feature_cols]
    y_train = df_enc.loc[train, "is_default"]
    X_test  = df_enc.loc[test,  feature_cols]
    y_test  = df_enc.loc[test,  "is_default"]

    model = xgb.XGBClassifier(**XGBOOST_PARAMS)
    model.fit(X_train, y_train, verbose=False)

    proba = model.predict_proba(X_test)[:, 1]
    auc   = roc_auc_score(y_test, proba)
    pr    = average_precision_score(y_test, proba)
    logger.info("XGBoost  ROC-AUC: %.4f  PR-AUC: %.4f", auc, pr)
    return auc, pr, proba, y_test.values, model, feature_cols


def compute_purpose_homophily(df):
    """
    Compute label homophily for the bipartite purpose groupings.
    Fraction of same-purpose pairs that share the same default status.
    """
    from itertools import combinations
    purpose_groups = df.groupby("purpose_clean")["is_default"].apply(list)
    same = total = 0
    for labels in purpose_groups:
        if len(labels) < 2:
            continue
        sample = labels[:200]   # cap for speed
        for a, b in combinations(sample, 2):
            total += 1
            same  += int(a == b)
    return same / max(total, 1)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    np.random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)

    # ── 1. Data ───────────────────────────────────────────────────────────
    logger.info("="*55)
    logger.info("  STEP 1: Data")
    logger.info("="*55)

    if RAW_DATA_PATH.exists():
        logger.info("Loading real Lending Club data...")
        df = load_and_prepare(RAW_DATA_PATH)
        graph, meta = build_bipartite_graph(df)
    else:
        logger.info("Real data not found — using synthetic demo data.")
        logger.info("(Download from Kaggle to reproduce dissertation results)")
        graph, meta, df = make_synthetic_graph(n=8000)

    # ── 2. Analysis plots ─────────────────────────────────────────────────
    logger.info("="*55)
    logger.info("  STEP 2: Exploratory visualisations")
    logger.info("="*55)

    plot_purpose_risk_profile(df)
    logger.info("  ✓ Purpose risk profile")

    plot_bipartite_graph_structure(df, meta["purpose_to_idx"])
    logger.info("  ✓ Graph structure")

    # ── 3. XGBoost baseline ───────────────────────────────────────────────
    logger.info("="*55)
    logger.info("  STEP 3: XGBoost baseline")
    logger.info("="*55)

    xgb_auc, xgb_pr, xgb_proba, y_test, xgb_model, feat_cols = run_xgboost(df)

    # ── 4. Bipartite GNN ──────────────────────────────────────────────────
    logger.info("="*55)
    logger.info("  STEP 4: Bipartite GNN training")
    logger.info("="*55)

    gnn_model, history = train_full(graph)
    gnn_auc, gnn_pr, gnn_proba_all, embeddings = evaluate(gnn_model, graph, "test_mask")

    test_mask  = graph["borrower"].test_mask
    gnn_proba  = gnn_proba_all[test_mask].numpy()
    y_test_gnn = graph["borrower"].y[test_mask].numpy()

    logger.info("Bipartite GNN  ROC-AUC: %.4f  PR-AUC: %.4f", gnn_auc, gnn_pr)

    # ── 5. Purpose homophily ──────────────────────────────────────────────
    purpose_homophily = compute_purpose_homophily(df)
    logger.info("Purpose label homophily: %.4f (vs KNN: 0.191 ≈ random)", purpose_homophily)

    # ── 6. Results dict ───────────────────────────────────────────────────
    results = {
        "xgboost_auc":       xgb_auc,
        "xgboost_pr":        xgb_pr,
        "gnn_auc":           gnn_auc,
        "gnn_pr":            gnn_pr,
        "gnn_proba":         gnn_proba,
        "xgb_proba":         xgb_proba,
        "y_test":            y_test if len(y_test) == len(xgb_proba) else y_test_gnn,
        "purpose_homophily": purpose_homophily,
    }

    # ── 7. Plots ──────────────────────────────────────────────────────────
    logger.info("="*55)
    logger.info("  STEP 5: Generating all visualisations")
    logger.info("="*55)

    purpose_dr = df.groupby("purpose_clean")["is_default"].mean().to_dict()

    plot_purpose_embeddings(
        purpose_embeddings = embeddings["purpose"].numpy(),
        idx_to_purpose     = meta["idx_to_purpose"],
        purpose_default_rates = purpose_dr,
    )
    logger.info("  ✓ Purpose embeddings")

    plot_model_comparison(results)
    logger.info("  ✓ Model comparison")

    plot_training_curves(history, xgb_auc)
    logger.info("  ✓ Training curves")

    plot_master_figure(
        df=df,
        results=results,
        history=history,
        purpose_embeddings=embeddings["purpose"].numpy(),
        idx_to_purpose=meta["idx_to_purpose"],
    )
    logger.info("  ✓ Master figure (outputs/master_figure.png)")

    # ── 8. Final summary ──────────────────────────────────────────────────
    logger.info("="*55)
    logger.info("  RESULTS SUMMARY")
    logger.info("="*55)
    print(f"\n{'═'*50}")
    print(f"  {'Model':<25} {'ROC-AUC':>10} {'PR-AUC':>10}")
    print(f"{'─'*50}")
    print(f"  {'KNN Temporal GNN (dissertation)':<25} {'0.500':>10} {'0.166':>10}")
    print(f"  {'XGBoost (baseline)':<25} {xgb_auc:>10.4f} {xgb_pr:>10.4f}")
    print(f"  {'Bipartite GNN (this work)':<25} {gnn_auc:>10.4f} {gnn_pr:>10.4f}")
    print(f"{'═'*50}")
    improvement = (gnn_auc - xgb_auc) * 100
    print(f"\n  Graph signal improvement over XGBoost: {improvement:+.2f}pp")
    print(f"  Purpose homophily: {purpose_homophily:.3f} (KNN was 0.191 ≈ random)")
    print(f"\n  All plots saved to outputs/")
    print(f"{'═'*50}\n")


if __name__ == "__main__":
    main()
