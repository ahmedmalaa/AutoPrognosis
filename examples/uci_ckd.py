"""Clinical UCI CKD classifications example
"""

import argparse
import hashlib
import io
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
from autoprognosis import AutoPrognosisClassifier
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import train_test_split

UCI           = "https://archive.ics.uci.edu/static/public/336/data.csv"
SHA256        = "0eeea8d17f5ad8792d854999d6ddf1602ec4e116616f6ccdfdaef0ba8109e694"
DEFAULT_CACHE = Path(".cache/uci/chronic_kidney_disease.csv")
PRIOR         = Path(__file__).resolve().parents[1] / "alg/autoprognosis/priors/scaled.json"

COLUMNS = {
    "age": "age",
    "bp": "blood_pressure",
    "sg": "specific_gravity",
    "al": "albumin",
    "su": "sugar",
    "rbc": "red_blood_cells",
    "pc": "pus_cells",
    "pcc": "pus_cell_clumps",
    "ba": "bacteria",
    "bgr": "random_blood_glucose",
    "bu": "blood_urea",
    "sc": "serum_creatinine",
    "sod": "sodium",
    "pot": "potassium",
    "hemo": "hemoglobin",
    "pcv": "packed_cell_volume",
    "wbcc": "white_cell_count",
    "rbcc": "red_cell_count",
    "htn": "hypertension",
    "dm": "diabetes",
    "cad": "coronary_artery_disease",
    "appet": "appetite",
    "pe": "pedal_edema",
    "ane": "anemia",
}


def load_ckd(cache=DEFAULT_CACHE):
    """Read the pinned CSV and normalize labels without estimating any statistics."""
    cache = Path(cache)
    if cache.exists():
        raw = cache.read_bytes()
    else:
        with urlopen(UCI, timeout=60) as response:
            raw = response.read()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("Unexpected UCI 336 CSV. Verify the source and file version.")
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(raw)
    frame = pd.read_csv(io.BytesIO(raw))
    for name in frame.select_dtypes(include=["object", "string"]):
        frame[name] = frame[name].str.strip()
    y = frame.pop("class").map({"ckd": 1, "notckd": 0})
    if set(frame) != set(COLUMNS) or len(frame) != 400 or y.isna().any():
        raise ValueError("Unexpected features or labels in UCI 336")
    return frame.rename(columns=COLUMNS), y.astype(int)


def split_rows(y):
    """Positional indices, 60% training, 20% rule discovery, 20% final testing."""
    rows = np.arange(len(y))
    train, rest = train_test_split(rows, test_size=0.4, stratify=y, random_state=18)
    explain, test = train_test_split(
        rest, test_size=0.5, stratify=np.asarray(y)[rest], random_state=18
    )
    return train, explain, test


def make_search(prior=PRIOR):
    return AutoPrognosisClassifier(
        prior=prior,
        metric="neg_log_loss",
        cv=3,
        random_state=18,
        n_initial=4,
        n_iter=4,
        batch_size=3,
        ensemble=True,
        ensemble_size=5,
        imputers=("median", "mean", "most_frequent"),
        preprocessors=("none", "pca", "feature_agglomeration", "linear_svm", "select_rates"),
        predictors=(
            "random_forest",
            "logistic",
            "extra_trees",
            "lightgbm",
            "xgboost",
            "knn",
            "lda",
            "gaussian_nb",
            "ridge",
            "linear_svm",
            "decision_tree",
        ),
        calibrators=("none", "sigmoid", "isotonic"),
    )


def evaluate(cache=DEFAULT_CACHE):
    X, y = load_ckd(cache)
    train, explain, test = split_rows(y)
    model = make_search().fit(X.iloc[train], y.iloc[train])
    rules = model.explain(
        X.iloc[explain],
        class_label=1,
        cuts=(0.25, 0.75),
        strata=("low", "middle", "high"),
        min_support=0.10,
        max_length=2,
        top_k=3,
    )
    X_test = X.iloc[test]
    probability = model.predict_proba(X_test)
    p = probability[:, list(model.classes_).index(1)]
    bands = np.asarray(rules.strata)[np.digitize(p, rules.cuts)]
    surrogate = rules.predict(X_test)
    matched = rules.matching(X_test)
    first = next((i for i, hits in enumerate(matched) if hits), None)
    return {
        "dataset": "UCI 336",
        "sha256": SHA256,
        "training_rows": len(train),
        "explanation_rows": len(explain),
        "test_rows": len(test),
        "sources": len(model.source_weights_),
        "tested_pipelines": len(model.history_),
        "failed_pipelines": len(model.failures_),
        "best_config": model.best_config_.to_dict(),
        "ensemble": [
            {"pipeline": model.configs_[i].to_dict(), "weight": float(weight)}
            for i, weight in zip(model.ensemble_indices_, model.weights_, strict=True)
        ],
        "test_roc_auc": float(roc_auc_score(y.iloc[test], p)),
        "test_log_loss": float(log_loss(y.iloc[test], probability, labels=model.classes_)),
        "rules": rules.table().to_dict("records"),
        "rule_fit_fidelity": rules.fidelity_,
        "test_agreements": int((surrogate == bands).sum()),
        "test_fidelity": float((surrogate == bands).mean()),
        "test_rows_covered": sum(bool(hits) for hits in matched),
        "first_covered_example": None
        if first is None
        else {
            "test_position": first,
            "probability": float(p[first]),
            "model_band": str(bands[first]),
            "rule_band": str(surrogate[first]),
            "matches": [str(r) for r in matched[first]],
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--output", type=Path, help="Optional summary JSON")
    args = parser.parse_args()
    result = json.dumps(evaluate(args.cache), indent=2, allow_nan=False)
    print(result)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(result + "\n")
