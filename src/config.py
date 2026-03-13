"""
config.py — Central configuration for the Bipartite GNN experiment.

This implements Alternative 2 from the dissertation's Chapter 6:
"Heterogeneous Bipartite Graphs for Uncovering Latent Risk Clusters"
"""

from pathlib import Path

ROOT_DIR   = Path(__file__).resolve().parent.parent
DATA_DIR   = ROOT_DIR / "data"
OUTPUT_DIR = ROOT_DIR / "outputs"

RAW_DATA_PATH = DATA_DIR / "accepted_2007_to_2018Q4.csv"

STUDY_YEAR = 2018
DEFAULT_STATUSES = ["Charged Off", "Default", "Late (31-120 days)"]
PAID_STATUS      = "Fully Paid"

BORROWER_FEATURES = [
    "loan_amnt", "term", "int_rate", "dti",
    "annual_inc", "emp_length", "grade_num",
    "home_ownership_RENT", "home_ownership_MORT",
]

PURPOSE_CATEGORIES = [
    "debt_consolidation", "credit_card", "home_improvement",
    "small_business", "major_purchase", "medical",
    "moving", "vacation", "wedding", "other",
]

TRAIN_MONTHS = list(range(1, 7))
VAL_MONTHS   = list(range(7, 10))
TEST_MONTHS  = list(range(10, 13))
RANDOM_SEED  = 42

XGBOOST_PARAMS = {
    "objective":        "binary:logistic",
    "eval_metric":      "auc",
    "n_estimators":     200,
    "max_depth":        5,
    "learning_rate":    0.1,
    "subsample":        0.8,
    "colsample_bytree": 0.8,
    "seed":             RANDOM_SEED,
}

BIPARTITE_GNN_PARAMS = {
    "borrower_hidden":  64,
    "purpose_hidden":   32,
    "output_dim":       32,
    "num_heads":        4,
    "dropout":          0.3,
    "learning_rate":    0.001,
    "epochs":           100,
    "patience":         15,      # early stopping
    "weight_decay":     1e-4,
}
