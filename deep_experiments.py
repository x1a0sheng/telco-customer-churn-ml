# -*- coding: utf-8 -*-
"""深度实验：重复/嵌套验证、不平衡处理、代价敏感决策、特征消融。

只读取原始数据；不修改旧脚本、旧结果或旧报告。
运行示例：
    F:\\Anaconda\\python.exe deep_experiments.py --stage reproduce
    F:\\Anaconda\\python.exe deep_experiments.py --stage stability
    F:\\Anaconda\\python.exe deep_experiments.py --stage nested
    F:\\Anaconda\\python.exe deep_experiments.py --stage imbalance
    F:\\Anaconda\\python.exe deep_experiments.py --stage features
    F:\\Anaconda\\python.exe deep_experiments.py --stage interpret
"""
from __future__ import annotations

import argparse
import json
import os
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import wilcoxon
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold, cross_validate, cross_val_predict, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
REV = HERE.parent
DATA = REV / "data" / "Telco-Customer-Churn.csv"
OUT = REV / "03_实验结果"
RAW = OUT / "逐折明细"
PRED = OUT / "预测与阈值"
for p in [OUT, RAW, PRED]:
    p.mkdir(parents=True, exist_ok=True)

RS = 42
N_SPLITS = 5
N_REPEATS = 5
N_JOBS = int(os.environ.get("DEEP_N_JOBS", "12"))

ADDONS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]
AUTO_PAY = ["Bank transfer (automatic)", "Credit card (automatic)"]
NUM_BASE = ["tenure", "MonthlyCharges", "TotalCharges"]
MODEL_LABEL = {
    "LogisticRegression": "Logistic regression",
    "DecisionTree": "Decision tree",
    "RandomForest": "Random forest",
    "GBDT": "GBDT",
    "SVM-RBF": "SVM (RBF)",
    "MLP": "MLP",
}


def load_base():
    df = pd.read_csv(DATA)
    n_blank = int(df["TotalCharges"].isna().sum())
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    n_blank = int(df["TotalCharges"].isna().sum())
    df["TotalCharges"] = df["TotalCharges"].fillna(df["tenure"] * df["MonthlyCharges"])
    df["SeniorCitizen"] = df["SeniorCitizen"].astype(str)
    y = (df["Churn"] == "Yes").astype(int).to_numpy()
    X = df.drop(columns=["Churn", "customerID"]).copy()
    return X, y, n_blank


def add_features(X, spec):
    Z = X.copy()
    if spec in ("service_count", "all3"):
        Z["service_count"] = (Z[ADDONS] == "Yes").sum(axis=1).astype(int)
    if spec in ("autopay", "all3"):
        Z["autopay"] = Z["PaymentMethod"].isin(AUTO_PAY).astype(int)
    if spec in ("tenure_band", "all3"):
        Z["tenure_band"] = pd.cut(
            Z["tenure"], bins=[-1, 12, 24, 48, np.inf], labels=["0-12", "13-24", "25-48", "49+"]
        ).astype(str)
    return Z


def make_preprocessor(X):
    num_cols = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    cat_cols = [c for c in X.columns if c not in num_cols]
    return ColumnTransformer(
        [
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ]
    )


class WeightedGBDT(ClassifierMixin, BaseEstimator):
    """GBDT with optional class-balanced sample weights."""

    def __init__(
        self,
        n_estimators=100,
        learning_rate=0.1,
        max_depth=3,
        random_state=42,
        class_weight=None,
    ):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.random_state = random_state
        self.class_weight = class_weight

    def fit(self, X, y, sample_weight=None):
        y = np.asarray(y).astype(int)
        if sample_weight is None and self.class_weight == "balanced":
            counts = np.bincount(y)
            weights = len(y) / (len(counts) * counts)
            sample_weight = weights[y]
        self.estimator_ = GradientBoostingClassifier(
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            max_depth=self.max_depth,
            random_state=self.random_state,
        )
        self.estimator_.fit(X, y, sample_weight=sample_weight)
        self.classes_ = self.estimator_.classes_
        return self

    def predict(self, X):
        return self.estimator_.predict(X)

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)

    def decision_function(self, X):
        return self.estimator_.decision_function(X)


def make_estimator(name, treatment="base"):
    if name == "LogisticRegression":
        kw = dict(max_iter=2000, random_state=RS)
        if treatment == "class_weight":
            kw["class_weight"] = "balanced"
        return LogisticRegression(**kw)
    if name == "DecisionTree":
        return DecisionTreeClassifier(random_state=RS)
    if name == "RandomForest":
        return RandomForestClassifier(random_state=RS, n_jobs=1)
    if name == "GBDT":
        if treatment == "class_weight":
            return WeightedGBDT(random_state=RS, class_weight="balanced")
        return GradientBoostingClassifier(random_state=RS)
    if name == "SVM-RBF":
        return SVC(probability=True, random_state=RS)
    if name == "MLP":
        return MLPClassifier(max_iter=300, early_stopping=True, random_state=RS)
    raise ValueError(name)


GRIDS = {
    "LogisticRegression": {"model__C": [0.01, 0.1, 1, 10]},
    "DecisionTree": {"model__max_depth": [3, 5, 7, None], "model__min_samples_leaf": [1, 5, 10]},
    "RandomForest": {"model__n_estimators": [200, 400], "model__max_depth": [None, 10]},
    "GBDT": {
        "model__n_estimators": [100, 200],
        "model__learning_rate": [0.05, 0.1],
        "model__max_depth": [3],
    },
    "SVM-RBF": {"model__C": [1, 10, 100], "model__gamma": ["scale", "auto"]},
    "MLP": {"model__hidden_layer_sizes": [(32,), (64,), (32, 32)], "model__alpha": [1e-4, 1e-3]},
}

BEST_FIXED = {
    "LogisticRegression": {"model__C": 10},
    "DecisionTree": {"model__max_depth": 7, "model__min_samples_leaf": 1},
    "RandomForest": {"model__n_estimators": 200, "model__max_depth": 10},
    "GBDT": {"model__n_estimators": 100, "model__learning_rate": 0.1, "model__max_depth": 3},
    "SVM-RBF": {"model__C": 10, "model__gamma": "auto"},
    "MLP": {"model__hidden_layer_sizes": (32, 32), "model__alpha": 1e-3},
}
ALL_MODELS = list(GRIDS)
FINALISTS = ["LogisticRegression", "MLP", "GBDT", "RandomForest"]


def make_pipeline(X, name, treatment="base"):
    steps = [("prep", make_preprocessor(X))]
    if treatment == "smote":
        steps.append(("smote", SMOTE(random_state=RS, sampling_strategy=1.0)))
    steps.append(("model", make_estimator(name, treatment)))
    return ImbPipeline(steps)


def metric_row(y_true, prob, pred=None):
    if pred is None:
        pred = (prob >= 0.5).astype(int)
    return {
        "f1": f1_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "accuracy": accuracy_score(y_true, pred),
        "pr_auc": average_precision_score(y_true, prob),
        "roc_auc": roc_auc_score(y_true, prob),
        "brier": brier_score_loss(y_true, prob),
        "log_loss": log_loss(y_true, np.clip(prob, 1e-7, 1 - 1e-7)),
    }


def outer_splits(X, y):
    return list(
        RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=RS).split(X, y)
    )


def choose_cost_threshold(y, prob, k):
    """Minimise FP + k*FN over thresholds; returns a threshold that includes tied scores."""
    y = np.asarray(y).astype(int)
    prob = np.asarray(prob)
    P = int(y.sum())
    order = np.argsort(-prob, kind="mergesort")
    ps = prob[order]
    ys = y[order]
    tp = np.cumsum(ys)
    m = np.arange(1, len(y) + 1)
    fp = m - tp
    fn = P - tp
    costs = fp + k * fn
    valid = np.r_[ps[:-1] != ps[1:], True]
    costs = np.where(valid, costs, np.inf)
    idx = int(np.argmin(costs))
    return float(ps[idx])


def cost_policy_records(y, prob, thresholds):
    out = []
    P = int(np.sum(y)); N = len(y)
    for k, t in thresholds.items():
        k = int(k)
        pred = (prob >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        out.append(
            dict(
                cost_ratio=int(k), threshold=float(t), tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp),
                contacts=int(tp + fp), cost=float(fp + k * fn),
            )
        )
    for pol in ["none", "all", "default"]:
        if pol == "none":
            tp = fp = 0; fn = P; tn = N - P
        elif pol == "all":
            tp = P; fp = N - P; fn = 0; tn = 0
        else:
            pred = (prob >= 0.5).astype(int)
            tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        for k in thresholds:
            k = int(k)
            out.append(
                dict(cost_ratio=int(k), policy=pol, tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp),
                     contacts=int(tp + fp), cost=float(fp + k * fn))
            )
    return out


def run_grid_task(name, treatment, outer_idx, feature_spec, X, y, keep_pred=False):
    splits = outer_splits(X, y)
    tr, te = splits[outer_idx]
    repeat, fold = divmod(outer_idx, N_SPLITS)
    Xtr, Xte = X.iloc[tr].copy(), X.iloc[te].copy()
    ytr, yte = y[tr], y[te]
    pipe = make_pipeline(X, name, treatment)
    inner = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RS + 1 + outer_idx)
    t0 = time.time()
    gs = GridSearchCV(
        pipe,
        GRIDS[name],
        cv=inner,
        scoring={"f1": "f1", "pr_auc": "average_precision", "roc_auc": "roc_auc"},
        refit="f1",
        n_jobs=1,
    )
    gs.fit(Xtr, ytr)
    est = gs.best_estimator_
    prob = est.predict_proba(Xte)[:, 1]
    pred = est.predict(Xte)
    rec = {
        "model": name, "model_label": MODEL_LABEL[name], "treatment": treatment,
        "feature_set": feature_spec, "repeat": repeat, "fold": fold,
        "n_train": len(tr), "n_test": len(te), "best_params": repr(gs.best_params_),
        "fit_seconds": time.time() - t0,
    }
    rec.update(metric_row(yte, prob, pred))
    result = {"record": rec}
    if keep_pred:
        result["pred"] = pd.DataFrame(
            {"model": name, "treatment": treatment, "feature_set": feature_spec,
             "repeat": repeat, "fold": fold, "row_id": te, "y_true": yte, "prob": prob}
        )
    # Cost thresholds are tuned ONLY on inner out-of-fold predictions of the outer training set.
    if treatment == "base" and feature_spec == "base" and name in ("LogisticRegression", "GBDT"):
        oof = cross_val_predict(clone(est), Xtr, ytr, cv=inner, method="predict_proba", n_jobs=1)[:, 1]
        thresholds = {str(k): choose_cost_threshold(ytr, oof, k) for k in [2, 5, 10, 20]}
        pol = cost_policy_records(yte, prob, thresholds)
        for p in pol:
            p.update(model=name, repeat=repeat, fold=fold)
        result["cost"] = pol
    return result


def stage_reproduce():
    X, y, n_blank = load_base()
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RS)
    rows = []
    old = pd.read_csv(OUT / "参考_旧测试指标.csv").set_index("model")
    for name in ALL_MODELS:
        if name == "GBDT":
            continue  # written below under the old label
    old_name = {"LogisticRegression": "LogisticRegression", "DecisionTree": "DecisionTree",
                "RandomForest": "RandomForest", "SVM-RBF": "SVM-RBF", "MLP": "MLP"}
    for name in ["LogisticRegression", "DecisionTree", "RandomForest", "SVM-RBF", "MLP"]:
        pipe = make_pipeline(X, name)
        pipe.set_params(**BEST_FIXED[name])
        pipe.fit(Xtr, ytr)
        prob = pipe.predict_proba(Xte)[:, 1]
        pred = pipe.predict(Xte)
        rows.append(dict(model=old_name[name], new_accuracy=accuracy_score(yte, pred),
                         new_precision=precision_score(yte, pred), new_recall=recall_score(yte, pred),
                         new_f1=f1_score(yte, pred), new_roc_auc=roc_auc_score(yte, prob)))
    pipe = make_pipeline(X, "GBDT")
    pipe.set_params(**BEST_FIXED["GBDT"])
    pipe.fit(Xtr, ytr)
    prob = pipe.predict_proba(Xte)[:, 1]; pred = pipe.predict(Xte)
    rows.append(dict(model="GBDT(sklearn)", new_accuracy=accuracy_score(yte, pred),
                     new_precision=precision_score(yte, pred), new_recall=recall_score(yte, pred),
                     new_f1=f1_score(yte, pred), new_roc_auc=roc_auc_score(yte, prob)))
    res = pd.DataFrame(rows).set_index("model").join(old[["accuracy", "precision", "recall", "f1", "roc_auc"]])
    res.to_csv(OUT / "表格" / "S0_旧测试集复现.csv", encoding="utf-8-sig")
    print(res.round(4).to_string())


def stage_stability():
    X, y, _ = load_base()
    cv = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=RS)
    rows = []
    for name in ALL_MODELS:
        pipe = make_pipeline(X, name)
        pipe.set_params(**BEST_FIXED[name])
        res = cross_validate(pipe, X, y, cv=cv, scoring=("f1", "average_precision", "roc_auc"),
                             n_jobs=N_JOBS, return_train_score=False)
        split_id = list(cv.split(X, y))
        for i, (_, te) in enumerate(split_id):
            rows.append(dict(model=name, model_label=MODEL_LABEL[name], repeat=i // N_SPLITS,
                             fold=i % N_SPLITS, n_test=len(te), f1=res["test_f1"][i],
                             pr_auc=res["test_average_precision"][i], roc_auc=res["test_roc_auc"][i],
                             fit_seconds=res["fit_time"][i]))
        print(name, np.round([res[k].mean() for k in ["test_f1", "test_average_precision", "test_roc_auc"]], 4))
    pd.DataFrame(rows).to_csv(OUT / "逐折明细" / "S1_固定超参重复CV.csv", index=False, encoding="utf-8-sig")


def stage_nested():
    X, y, _ = load_base()
    all_rows, all_preds, all_cost = [], [], []
    for name in FINALISTS:
        ts = time.time()
        results = Parallel(n_jobs=N_JOBS)(
            delayed(run_grid_task)(name, "base", i, "base", X, y, True) for i in range(N_SPLITS * N_REPEATS)
        )
        for r in results:
            all_rows.append(r["record"]); all_preds.append(r["pred"])
            all_cost.extend(r.get("cost", []))
        print(name, "done", round(time.time() - ts, 1), "s")
        pd.DataFrame(all_rows).to_csv(OUT / "逐折明细" / "S2_嵌套CV.csv", index=False, encoding="utf-8-sig")
        pd.concat(all_preds).to_csv(PRED / "S2_嵌套CV_折外预测.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame(all_cost).to_csv(PRED / "S2_内层选阈值与外层代价.csv", index=False, encoding="utf-8-sig")


def stage_imbalance():
    X, y, _ = load_base()
    rows, preds = [], []
    for name in ["LogisticRegression", "GBDT"]:
        for treatment in ["class_weight", "smote"]:
            ts = time.time()
            results = Parallel(n_jobs=N_JOBS)(
                delayed(run_grid_task)(name, treatment, i, "base", X, y, True)
                for i in range(N_SPLITS * N_REPEATS)
            )
            rows += [r["record"] for r in results]
            preds += [r["pred"] for r in results]
            print(name, treatment, "done", round(time.time() - ts, 1), "s")
            pd.DataFrame(rows).to_csv(OUT / "逐折明细" / "S3_不平衡处理.csv", index=False, encoding="utf-8-sig")
            pd.concat(preds).to_csv(PRED / "S3_不平衡处理_折外预测.csv", index=False, encoding="utf-8-sig")


def stage_features():
    X, y, _ = load_base()
    specs = {"service_count": add_features(X, "service_count"),
             "autopay": add_features(X, "autopay"),
             "tenure_band": add_features(X, "tenure_band"),
             "all3": add_features(X, "all3")}
    rows = []
    for name in ["LogisticRegression", "GBDT"]:
        for spec, Xs in specs.items():
            ts = time.time()
            results = Parallel(n_jobs=N_JOBS)(
                delayed(run_grid_task)(name, "base", i, spec, Xs, y, False)
                for i in range(N_SPLITS * N_REPEATS)
            )
            rows += [r["record"] for r in results]
            print(name, spec, "done", round(time.time() - ts, 1), "s")
            pd.DataFrame(rows).to_csv(OUT / "逐折明细" / "S4_特征工程.csv", index=False, encoding="utf-8-sig")
    # 共线性设定只对逻辑回归做嵌套验证；不做性能层面的树模型扩展。
    for spec, cols in {"no_total": [c for c in X.columns if c != "TotalCharges"],
                       "no_monthly": [c for c in X.columns if c != "MonthlyCharges"]}.items():
        ts = time.time()
        Xs = X[cols]
        results = Parallel(n_jobs=N_JOBS)(
            delayed(run_grid_task)("LogisticRegression", "base", i, spec, Xs, y, False)
            for i in range(N_SPLITS * N_REPEATS)
        )
        rows += [r["record"] for r in results]
        print("LR", spec, "done", round(time.time() - ts, 1), "s")
        pd.DataFrame(rows).to_csv(OUT / "逐折明细" / "S4_特征工程.csv", index=False, encoding="utf-8-sig")


def stage_interpret():
    import statsmodels.api as sm
    from statsmodels.stats.outliers_influence import variance_inflation_factor

    X, y, _ = load_base()
    # VIF on the three raw numeric features.
    vif_rows = []
    xnum = X[NUM_BASE].astype(float)
    for i, c in enumerate(xnum.columns):
        vif_rows.append(dict(feature=c, vif=variance_inflation_factor(sm.add_constant(xnum).values, i + 1)))
    pd.DataFrame(vif_rows).to_csv(OUT / "表格" / "S5_数值特征VIF.csv", index=False, encoding="utf-8-sig")
    # Standardized coefficients under three specifications (same C=10, LR only).
    # Compare the original 80% training fit with a full-data refit: coefficient signs
    # should not depend on which 20% happens to be left out if collinearity were benign.
    specs = {"full": X, "no_total": X.drop(columns=["TotalCharges"]), "no_monthly": X.drop(columns=["MonthlyCharges"])}
    tr_idx, _, ytr, _ = train_test_split(np.arange(len(X)), y, test_size=0.2, stratify=y, random_state=RS)
    coef_rows = []
    for sample, idx, yy in [("all", np.arange(len(X)), y), ("old_train", tr_idx, ytr)]:
        for spec, Xall in specs.items():
            Xs = Xall.iloc[idx]
            pipe = make_pipeline(Xs, "LogisticRegression")
            pipe.set_params(model__C=10)
            pipe.fit(Xs, yy)
            names = pipe.named_steps["prep"].get_feature_names_out()
            coefs = pipe.named_steps["model"].coef_[0]
            for n, c in zip(names, coefs):
                coef_rows.append(dict(sample=sample, spec=spec, feature=n, coef=c))
    pd.DataFrame(coef_rows).to_csv(OUT / "表格" / "S6_标准化系数_三种设定.csv", index=False, encoding="utf-8-sig")
    # Group permutation importance on held-out validation folds for LR C=10.
    groups = {
        "Demographics": ["gender", "SeniorCitizen", "Partner", "Dependents"],
        "Tenure": ["tenure"],
        "Contract": ["Contract"],
        "Internet service": ["InternetService"],
        "Add-on services": ADDONS,
        "Billing & payment": ["PaperlessBilling", "PaymentMethod"],
        "Monthly charges": ["MonthlyCharges"],
        "Total charges": ["TotalCharges"],
        "Phone services": ["PhoneService", "MultipleLines"],
    }
    rows = []
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RS)
    for fold, (tr, te) in enumerate(cv.split(X, y)):
        pipe = make_pipeline(X, "LogisticRegression")
        pipe.set_params(model__C=10)
        pipe.fit(X.iloc[tr], y[tr])
        Xv, yv = X.iloc[te].copy(), y[te]
        base = f1_score(yv, pipe.predict(Xv))
        rng = np.random.RandomState(RS + fold)
        for g, cols in groups.items():
            for r in range(10):
                Z = Xv.copy()
                perm = rng.permutation(len(Z))
                for c in cols:
                    Z[c] = Z[c].to_numpy()[perm]
                rows.append(dict(model="LogisticRegression", fold=fold, group=g, repeat=r,
                                 f1_drop=base - f1_score(yv, pipe.predict(Z))))
    pd.DataFrame(rows).to_csv(OUT / "逐折明细" / "S5_分组置换重要性.csv", index=False, encoding="utf-8-sig")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=["reproduce", "stability", "nested", "imbalance", "features", "interpret"])
    a = ap.parse_args()
    t0 = time.time()
    globals()["stage_" + a.stage]()
    print("stage", a.stage, "finished", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
