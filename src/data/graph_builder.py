"""
src/data/graph_builder.py
--------------------------
Builds the heterogeneous bipartite graph for credit risk modelling.

Graph structure
---------------
Node types:
  - borrower : one node per loan application
  - purpose  : one node per loan purpose category (10 nodes total)

Edge types:
  - (borrower, applied_for, purpose) : borrower → purpose
  - (purpose, attracts, borrower)    : purpose → borrower (reverse)

Why this works where KNN failed
--------------------------------
KNN connected borrowers based on feature similarity, assuming
"similarity = shared risk." This has no economic mechanism.

The bipartite graph connects borrowers to their loan PURPOSE.
Borrowers who share a purpose ARE exposed to the same category-level
risk. If "small_business" loans default at high rates due to an
economic shock, that signal propagates to ALL small business borrowers
via the purpose node's learned embedding. This is a semantically valid,
economically-grounded mechanism for risk propagation.

Reference: Dissertation Chapter 6, Alternative 2.
"""

from __future__ import annotations
import logging
from typing import Tuple, Dict

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import HeteroData
from sklearn.preprocessing import StandardScaler

from src.config import (
    BORROWER_FEATURES, PURPOSE_CATEGORIES,
    DEFAULT_STATUSES, PAID_STATUS, STUDY_YEAR,
    TRAIN_MONTHS, VAL_MONTHS, TEST_MONTHS, RANDOM_SEED,
)

logger = logging.getLogger(__name__)
np.random.seed(RANDOM_SEED)


def load_and_prepare(csv_path) -> pd.DataFrame:
    """Load Lending Club CSV and engineer features."""
    cols = [
        "issue_d", "loan_amnt", "term", "int_rate", "grade",
        "dti", "annual_inc", "home_ownership", "purpose",
        "emp_length", "loan_status",
    ]
    df = pd.read_csv(csv_path, usecols=cols, low_memory=False)
    df["issue_d"] = pd.to_datetime(df["issue_d"], format="%b-%Y")
    df = df[df["issue_d"].dt.year == STUDY_YEAR].copy()

    final = [PAID_STATUS] + DEFAULT_STATUSES
    df = df[df["loan_status"].isin(final)]
    df["is_default"] = df["loan_status"].apply(
        lambda x: 1 if x in DEFAULT_STATUSES else 0
    )
    df.drop(columns=["loan_status"], inplace=True)

    # Feature engineering
    df["term"] = df["term"].str.extract(r"(\d+)").astype(int)
    df["grade_num"] = df["grade"].map(
        {"A":1,"B":2,"C":3,"D":4,"E":5,"F":6,"G":7}
    ).fillna(4)
    df["emp_length"] = (
        df["emp_length"]
        .str.replace("< 1 year","0 years",regex=False)
        .str.replace("10+ years","10 years",regex=False)
        .str.extract(r"(\d+)").astype(float)
    )
    df["emp_length"] = df["emp_length"].fillna(df["emp_length"].median())
    df["home_ownership_RENT"] = (df["home_ownership"] == "RENT").astype(int)
    df["home_ownership_MORT"] = (df["home_ownership"] == "MORTGAGE").astype(int)

    # Normalise purpose to known categories
    df["purpose_clean"] = df["purpose"].str.replace(" ","_").str.lower()
    df["purpose_clean"] = df["purpose_clean"].apply(
        lambda x: x if x in PURPOSE_CATEGORIES else "other"
    )

    df.dropna(subset=["dti","annual_inc"], inplace=True)
    df.sort_values("issue_d", inplace=True)
    df.reset_index(drop=True, inplace=True)
    df["borrower_id"] = range(len(df))
    df["issue_month"] = df["issue_d"].dt.month

    logger.info("Loaded %d loans (%.1f%% default)", len(df), df["is_default"].mean()*100)
    return df


def build_bipartite_graph(df: pd.DataFrame) -> Tuple[HeteroData, Dict]:
    """
    Construct a HeteroData bipartite graph.

    Borrower node features: scaled numerical features
    Purpose node features:  aggregate statistics per purpose category
                            (default rate, mean int_rate, mean dti,
                             loan count) — gives each purpose node
                             a meaningful initial representation

    Returns
    -------
    graph : torch_geometric.data.HeteroData
    meta  : dict with split masks, purpose index map, scaler
    """
    purpose_to_idx = {p: i for i, p in enumerate(PURPOSE_CATEGORIES)}

    # ── Borrower features ────────────────────────────────────────────────
    X_borrower = df[BORROWER_FEATURES].values.astype(np.float32)
    scaler = StandardScaler()
    X_borrower = scaler.fit_transform(X_borrower)

    # ── Purpose node features ─────────────────────────────────────────────
    # Each purpose node gets: [default_rate, mean_int_rate, mean_dti,
    #                          log_count, mean_loan_amnt, mean_annual_inc]
    purpose_stats = []
    for p in PURPOSE_CATEGORIES:
        mask = df["purpose_clean"] == p
        sub  = df[mask]
        if len(sub) == 0:
            purpose_stats.append([0.187, 13.0, 18.0, 0.0, 15000.0, 55000.0])
        else:
            purpose_stats.append([
                sub["is_default"].mean(),
                sub["int_rate"].mean(),
                sub["dti"].mean(),
                np.log1p(len(sub)),
                sub["loan_amnt"].mean(),
                sub["annual_inc"].mean(),
            ])
    X_purpose = np.array(purpose_stats, dtype=np.float32)
    # Normalise purpose features
    X_purpose = (X_purpose - X_purpose.mean(0)) / (X_purpose.std(0) + 1e-8)

    # ── Edges: borrower → purpose ─────────────────────────────────────────
    borrower_ids = df["borrower_id"].values
    purpose_ids  = df["purpose_clean"].map(purpose_to_idx).values
    edge_src = torch.tensor(borrower_ids, dtype=torch.long)
    edge_dst = torch.tensor(purpose_ids,  dtype=torch.long)

    # ── Labels & split masks ──────────────────────────────────────────────
    labels = torch.tensor(df["is_default"].values, dtype=torch.float)
    train_mask = torch.tensor(df["issue_month"].isin(TRAIN_MONTHS).values)
    val_mask   = torch.tensor(df["issue_month"].isin(VAL_MONTHS).values)
    test_mask  = torch.tensor(df["issue_month"].isin(TEST_MONTHS).values)

    # ── Build HeteroData ──────────────────────────────────────────────────
    graph = HeteroData()
    graph["borrower"].x          = torch.tensor(X_borrower)
    graph["borrower"].y          = labels
    graph["borrower"].train_mask = train_mask
    graph["borrower"].val_mask   = val_mask
    graph["borrower"].test_mask  = test_mask
    graph["purpose"].x           = torch.tensor(X_purpose)

    graph["borrower", "applied_for", "purpose"].edge_index = torch.stack([edge_src, edge_dst])
    graph["purpose", "attracts", "borrower"].edge_index    = torch.stack([edge_dst, edge_src])

    meta = {
        "purpose_to_idx": purpose_to_idx,
        "idx_to_purpose": {v:k for k,v in purpose_to_idx.items()},
        "scaler":         scaler,
        "df":             df,
        "X_borrower_raw": df[BORROWER_FEATURES].values,
        "X_purpose":      X_purpose,
    }

    logger.info(
        "Graph: %d borrower nodes, %d purpose nodes, %d edges",
        graph["borrower"].x.shape[0],
        graph["purpose"].x.shape[0],
        graph["borrower","applied_for","purpose"].edge_index.shape[1],
    )
    return graph, meta


def make_synthetic_graph(n: int = 8000) -> Tuple[HeteroData, Dict, pd.DataFrame]:
    """
    Generate a realistic synthetic Lending Club-style dataset and
    build the bipartite graph from it.

    Used when the real dataset is unavailable (demo mode).
    Distributions and default rates mirror the 2018 Lending Club data.
    """
    np.random.seed(RANDOM_SEED)
    purposes = PURPOSE_CATEGORIES
    purpose_base_risk = {
        "debt_consolidation": 0.17, "credit_card":      0.14,
        "home_improvement":   0.12, "small_business":   0.28,
        "major_purchase":     0.13, "medical":          0.20,
        "moving":             0.16, "vacation":         0.22,
        "wedding":            0.15, "other":            0.19,
    }

    rows = []
    for i in range(n):
        purpose = np.random.choice(purposes, p=[
            0.35, 0.20, 0.10, 0.05, 0.06,
            0.05, 0.03, 0.03, 0.03, 0.10
        ])
        grade_num  = np.random.choice([1,2,3,4,5,6,7], p=[0.20,0.25,0.20,0.15,0.10,0.07,0.03])
        int_rate   = np.clip(grade_num*3.5 + np.random.normal(0,1.5), 5, 30)
        dti        = np.clip(np.random.gamma(3,5), 0, 50)
        annual_inc = np.clip(np.random.lognormal(10.8, 0.6), 15000, 300000)
        loan_amnt  = np.random.choice([5000,10000,15000,20000,25000,35000])
        term       = np.random.choice([36, 60], p=[0.7, 0.3])
        emp_length = np.random.choice(range(0,11))
        home       = np.random.choice(["RENT","MORTGAGE","OWN"], p=[0.45,0.40,0.15])
        month      = np.random.choice(range(1,13))

        base_risk = purpose_base_risk[purpose]
        log_odds  = (
            np.log(base_risk/(1-base_risk))
            + 0.10 * int_rate
            + 0.03 * dti
            - 0.000006 * annual_inc
            + 0.35 * (term==60)
            + 0.25 * grade_num
            - 0.15 * emp_length
        )
        prob      = 1 / (1 + np.exp(-log_odds))
        is_default = int(np.random.random() < prob)

        rows.append({
            "borrower_id":       i,
            "issue_month":       month,
            "purpose_clean":     purpose,
            "grade_num":         grade_num,
            "int_rate":          int_rate,
            "dti":               dti,
            "annual_inc":        annual_inc,
            "loan_amnt":         loan_amnt,
            "term":              term,
            "emp_length":        emp_length,
            "home_ownership_RENT": int(home=="RENT"),
            "home_ownership_MORT": int(home=="MORTGAGE"),
            "is_default":        is_default,
        })

    df = pd.DataFrame(rows)
    logger.info(
        "Synthetic dataset: %d loans, %.1f%% default rate",
        len(df), df["is_default"].mean()*100
    )

    purpose_to_idx = {p: i for i, p in enumerate(PURPOSE_CATEGORIES)}

    X_borrower = df[BORROWER_FEATURES].values.astype(np.float32)
    scaler = StandardScaler()
    X_borrower = scaler.fit_transform(X_borrower)

    purpose_stats = []
    for p in PURPOSE_CATEGORIES:
        sub = df[df["purpose_clean"]==p]
        purpose_stats.append([
            sub["is_default"].mean() if len(sub)>0 else 0.187,
            sub["int_rate"].mean()   if len(sub)>0 else 13.0,
            sub["dti"].mean()        if len(sub)>0 else 18.0,
            np.log1p(len(sub)),
            sub["loan_amnt"].mean()  if len(sub)>0 else 15000,
            sub["annual_inc"].mean() if len(sub)>0 else 55000,
        ])
    X_purpose = np.array(purpose_stats, dtype=np.float32)
    X_purpose = (X_purpose - X_purpose.mean(0)) / (X_purpose.std(0) + 1e-8)

    edge_src = torch.tensor(df["borrower_id"].values, dtype=torch.long)
    edge_dst = torch.tensor(df["purpose_clean"].map(purpose_to_idx).values, dtype=torch.long)
    labels   = torch.tensor(df["is_default"].values, dtype=torch.float)

    train_mask = torch.tensor(df["issue_month"].isin(TRAIN_MONTHS).values)
    val_mask   = torch.tensor(df["issue_month"].isin(VAL_MONTHS).values)
    test_mask  = torch.tensor(df["issue_month"].isin(TEST_MONTHS).values)

    graph = HeteroData()
    graph["borrower"].x          = torch.tensor(X_borrower)
    graph["borrower"].y          = labels
    graph["borrower"].train_mask = train_mask
    graph["borrower"].val_mask   = val_mask
    graph["borrower"].test_mask  = test_mask
    graph["purpose"].x           = torch.tensor(X_purpose)
    graph["borrower","applied_for","purpose"].edge_index = torch.stack([edge_src, edge_dst])
    graph["purpose","attracts","borrower"].edge_index    = torch.stack([edge_dst, edge_src])

    meta = {
        "purpose_to_idx": purpose_to_idx,
        "idx_to_purpose": {v:k for k,v in purpose_to_idx.items()},
        "scaler": scaler,
        "df": df,
        "X_purpose": X_purpose,
        "purpose_base_risk": purpose_base_risk,
    }
    return graph, meta, df
