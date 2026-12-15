"""Examole for how to train and test AP"""


import pandas as pd
from autoprognosis import AutoPrognosisClassifier
from sklearn.datasets import make_classification
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

# \\//\\//\\//\\//...TODO: display BO traces.....\\//\\//\\//\\//\\//\\//\\//\\//

X, y = make_classification(n_samples=500, n_features=8, random_state=7)
X = pd.DataFrame(X, columns=[f"x{i}" for i in range(8)])
X["group"] = X.pop("x7").gt(0).map({True: "A", False: "B"})
X.loc[::11, "x2"] = None
train, test, y_train, y_test = train_test_split(X, y, stratify=y, random_state=8)

model = AutoPrognosisClassifier(
    prior="benchmark",
    cv=3,
    n_iter=3,
    random_state=18,
    predictors=("logistic", "random_forest", "extra_trees", "ridge", "knn"),
    imputers=("mean", "median"),
    preprocessors=("none", "pca"),
)
model.fit(train, y_train)
probabilities = model.predict_proba(test)
print("Test ROC AUC", roc_auc_score(y_test, probabilities[:, 1]))
print("Best configuration", model.best_config_.to_dict())
print("Ensemble", list(zip(model.ensemble_indices_, model.weights_)))
rules = model.explain(train, cuts=(0.35, 0.7), strata=("low", "middle", "high"))
print(rules.table().to_string(index=False))
print("Rules matching the first test row", [str(r) for r in rules.matching(test[:1])[0]])
