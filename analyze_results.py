# -*- coding: utf-8 -*-
"""把逐折结果整理为报告表格；不训练模型。"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t as tdist

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "03_实验结果"
RAW = OUT / "逐折明细"
PRED = OUT / "预测与阈值"
TAB = OUT / "表格"
TAB.mkdir(parents=True, exist_ok=True)

MODEL_ZH = {
    "Logistic regression": "逻辑回归", "GBDT": "GBDT", "MLP": "MLP",
    "Random forest": "随机森林", "SVM (RBF)": "SVM（RBF）", "Decision tree": "决策树",
}


def corrected_ci(diff):
    """Nadeau & Bengio style corrected resampled t interval, descriptive 95% CI."""
    d = np.asarray(diff, dtype=float)
    n = len(d)
    if n < 2 or d.std(ddof=1) == 0:
        return np.mean(d), np.mean(d), np.mean(d)
    # Each outer fold holds out ~20% and trains on ~80%.
    scale = np.sqrt((1.0 / n + 0.2 / 0.8) * d.var(ddof=1))
    half = tdist.ppf(0.975, n - 1) * scale
    return d.mean(), d.mean() - half, d.mean() + half


def summary(df, by):
    df = df.copy()
    for c in ["f1", "pr_auc", "roc_auc", "precision", "recall", "brier", "log_loss"]:
        if c not in df.columns:
            df[c] = np.nan
    return df.groupby(by).agg(
        n=("f1", "size"),
        f1_mean=("f1", "mean"), f1_sd=("f1", "std"),
        pr_auc_mean=("pr_auc", "mean"), pr_auc_sd=("pr_auc", "std"),
        roc_auc_mean=("roc_auc", "mean"), roc_auc_sd=("roc_auc", "std"),
        precision_mean=("precision", "mean"), recall_mean=("recall", "mean"),
        brier_mean=("brier", "mean"), log_loss_mean=("log_loss", "mean"),
    ).reset_index()


def paired_delta(df, base_name, cols=("f1", "pr_auc", "roc_auc")):
    rows = []
    models = [m for m in df["model_label"].unique() if m != base_name]
    for other in models:
        for metric in cols:
            a = df[df.model_label == base_name].sort_values(["repeat", "fold"])[metric].to_numpy()
            b = df[df.model_label == other].sort_values(["repeat", "fold"])[metric].to_numpy()
            if len(a) != len(b):
                continue
            d = a - b
            mean, lo, hi = corrected_ci(d)
            rows.append(dict(comparison=f"{base_name} - {other}", metric=metric, mean_diff=mean,
                             ci95_low=lo, ci95_high=hi,
                             n_folds=len(d), improved_folds=int(np.sum(d > 0))))
    return pd.DataFrame(rows)


def main():
    # S1 fixed-hyperparameter repeated CV.
    s1 = pd.read_csv(RAW / "S1_固定超参重复CV.csv")
    s1["rank"] = s1.groupby(["repeat", "fold"])["f1"].rank(ascending=False, method="min")
    t1 = summary(s1, "model_label")
    rank = s1.groupby("model_label")["rank"].agg(mean_rank="mean", median_rank="median").reset_index()
    t1 = t1.merge(rank, on="model_label").sort_values("f1_mean", ascending=False)
    t1.to_csv(TAB / "T1_重复CV_六模型.csv", index=False, encoding="utf-8-sig")

    # S2 nested CV.
    s2 = pd.read_csv(RAW / "S2_嵌套CV.csv")
    t2 = summary(s2, ["model", "model_label"]).sort_values("f1_mean", ascending=False)
    t2.to_csv(TAB / "T2_嵌套CV_四模型.csv", index=False, encoding="utf-8-sig")
    paired_delta(s2, "Logistic regression").to_csv(
        TAB / "T2b_嵌套CV_与逻辑回归的配对差值.csv", index=False, encoding="utf-8-sig")

    # S3 imbalance: attach baseline from nested folds.
    s3 = pd.read_csv(RAW / "S3_不平衡处理.csv")
    base = s2[s2.model.isin(["LogisticRegression", "GBDT"])].copy()
    base["treatment"] = "base"
    comb = pd.concat([base, s3], ignore_index=True)
    t3 = summary(comb, ["model_label", "treatment"]).sort_values(["model_label", "treatment"])
    t3.to_csv(TAB / "T3_不平衡处理_汇总.csv", index=False, encoding="utf-8-sig")
    delta_rows = []
    for name in ["LogisticRegression", "GBDT"]:
        for tr in ["class_weight", "smote"]:
            for metric in ["f1", "pr_auc", "roc_auc", "brier"]:
                a = base[base.model == name].sort_values(["repeat", "fold"])[metric].to_numpy()
                b = s3[(s3.model == name) & (s3.treatment == tr)].sort_values(["repeat", "fold"])[metric].to_numpy()
                mean, lo, hi = corrected_ci(b - a)
                delta_rows.append(dict(model=name, treatment=tr, metric=metric, mean_diff=mean,
                                       ci95_low=lo, ci95_high=hi))
    pd.DataFrame(delta_rows).to_csv(TAB / "T3b_不平衡处理_相对基线差值.csv", index=False, encoding="utf-8-sig")

    # S2 cost-policy table.
    cost = pd.read_csv(PRED / "S2_内层选阈值与外层代价.csv")
    nt = s2[["model", "repeat", "fold", "n_test"]]
    cost = cost.merge(nt, on=["model", "repeat", "fold"], how="left")
    is_opt = cost["policy"].isna()
    cost.loc[is_opt, "policy"] = "oof_cost"
    cost.to_csv(RAW / "S2_代价分析_合并明细.csv", index=False, encoding="utf-8-sig")
    rows = []
    for (m, k, pol), g in cost.groupby(["model", "cost_ratio", "policy"]):
        rows.append(dict(model=m, cost_ratio=int(k), policy=pol, n_folds=len(g),
                         cost_per_customer=g.cost.sum() / g.n_test.sum(),
                         cost_per_100=g.cost.sum() / g.n_test.sum() * 100,
                         contact_rate=g.contacts.sum() / g.n_test.sum(),
                         recall=g.tp.sum() / max(1, (g.tp + g.fn).sum()),
                         precision=g.tp.sum() / max(1, (g.tp + g.fp).sum())))
    t4 = pd.DataFrame(rows)
    t4.to_csv(TAB / "T4_代价策略汇总.csv", index=False, encoding="utf-8-sig")
    th = cost[is_opt].groupby(["model", "cost_ratio"]).threshold.agg(
        n="size", mean="mean", sd="std", minimum="min", median="median", maximum="max").reset_index()
    th.to_csv(TAB / "T4b_内层选择阈值.csv", index=False, encoding="utf-8-sig")
    piv = cost[cost.policy.isin(["default", "oof_cost"])].pivot_table(
        index=["model", "repeat", "fold", "cost_ratio"], columns="policy", values="cost").reset_index()
    piv["saving_vs_default"] = 1 - piv["oof_cost"] / piv["default"].replace(0, np.nan)
    sv = piv.groupby(["model", "cost_ratio"]).saving_vs_default.agg(["mean", "std"]).reset_index()
    sv.to_csv(TAB / "T4c_相对默认阈值节省.csv", index=False, encoding="utf-8-sig")

    # Capacity-constrained contact: top q% of risk ranking.
    preds = pd.read_csv(PRED / "S2_嵌套CV_折外预测.csv")
    cap = []
    for (m, rep, fold), g in preds.groupby(["model", "repeat", "fold"]):
        y = g.y_true.to_numpy(); p = g.prob.to_numpy(); n = len(g); P = int(y.sum())
        for q in [0.1, 0.2, 0.3]:
            k = int(np.ceil(q * n))
            idx = np.argsort(-p, kind="mergesort")[:k]
            tp = int(y[idx].sum())
            recall = tp / P; precision = tp / k
            cap.append(dict(model=m, repeat=rep, fold=fold, capacity=q, k=k, tp=tp,
                            recall=recall, precision=precision, lift=precision / (P / n)))
    capdf = pd.DataFrame(cap)
    capdf.to_csv(RAW / "S3_固定容量_逐折.csv", index=False, encoding="utf-8-sig")
    t5 = capdf.groupby(["model", "capacity"]).agg(
        n=("recall", "size"), recall_mean=("recall", "mean"), recall_sd=("recall", "std"),
        precision_mean=("precision", "mean"), precision_sd=("precision", "std"),
        lift_mean=("lift", "mean"), lift_sd=("lift", "std")).reset_index()
    t5.to_csv(TAB / "T5_固定容量名单.csv", index=False, encoding="utf-8-sig")

    # Normalised cost at the default 0.5 threshold for the imbalance variants,
    # to compare them with the cost-optimised baseline thresholds in T4.
    bp = preds[preds.model.isin(["LogisticRegression", "GBDT"]) & (preds.repeat == 0)].copy()
    # use all repeats, not just repeat 0, so the comparison has the same design as T3/T4
    bp = preds[preds.model.isin(["LogisticRegression", "GBDT"])].copy()
    bp["treatment"] = "base"
    ex = pd.read_csv(PRED / "S3_不平衡处理_折外预测.csv")
    allp = pd.concat([bp, ex], ignore_index=True)
    cost_rows = []
    for (m, tr, rep, fold), g in allp.groupby(["model", "treatment", "repeat", "fold"]):
        y = g.y_true.to_numpy(); pred = (g.prob.to_numpy() >= .5).astype(int)
        tp = int(((y == 1) & (pred == 1)).sum()); fp = int(((y == 0) & (pred == 1)).sum())
        fn = int(((y == 1) & (pred == 0)).sum()); nn = len(g)
        r = dict(model=m, treatment=tr, repeat=rep, fold=fold, n=nn, tp=tp, fp=fp, fn=fn,
                 contacts=int(pred.sum()))
        for k in [2, 5, 10, 20]:
            r[f"cost_k{k}"] = (fp + k * fn) / nn
        cost_rows.append(r)
    pd.DataFrame(cost_rows).to_csv(RAW / "S3_不平衡策略默认阈值代价.csv", index=False, encoding="utf-8-sig")
    # Aggregate directly, avoiding an ambiguous mean of ratios.
    cc = pd.DataFrame(cost_rows)
    agg = []
    for (m, tr), g in cc.groupby(["model", "treatment"]):
        row = dict(model=m, treatment=tr, contact_rate=g.contacts.sum() / g.n.sum(),
                   recall=g.tp.sum() / (g.tp.sum() + g.fn.sum()),
                   precision=g.tp.sum() / max(1, g.tp.sum() + g.fp.sum()))
        for k in [2, 5, 10, 20]:
            row[f"cost_k{k}"] = g[f"cost_k{k}"].mean()
        agg.append(row)
    pd.DataFrame(agg).to_csv(TAB / "T3c_不平衡策略默认阈值代价.csv", index=False, encoding="utf-8-sig")

    # S4 feature ablation.
    s4 = pd.read_csv(RAW / "S4_特征工程.csv")
    fbase = s2[s2.model.isin(["LogisticRegression", "GBDT"])].copy()
    fbase["feature_set"] = "base"
    fcomb = pd.concat([fbase, s4], ignore_index=True)
    label = {"base": "Base", "service_count": "+Service count", "autopay": "+Auto-pay",
             "tenure_band": "+Tenure band", "all3": "+All three",
             "no_total": "Base - TotalCharges", "no_monthly": "Base - MonthlyCharges"}
    fcomb["feature_label"] = fcomb["feature_set"].map(label)
    t6 = summary(fcomb, ["model", "feature_set", "feature_label"]).sort_values(["model", "feature_set"])
    t6.to_csv(TAB / "T6_特征消融_汇总.csv", index=False, encoding="utf-8-sig")
    fd = []
    for name in ["LogisticRegression", "GBDT"]:
        a = fcomb[(fcomb.model == name) & (fcomb.feature_set == "base")].sort_values(["repeat", "fold"])
        specs = [s for s in fcomb[fcomb.model == name].feature_set.unique() if s != "base"]
        for spec in specs:
            b = fcomb[(fcomb.model == name) & (fcomb.feature_set == spec)].sort_values(["repeat", "fold"])
            if len(a) != len(b) or not np.array_equal(a[["repeat", "fold"]].values, b[["repeat", "fold"]].values):
                continue
            for metric in ["f1", "pr_auc", "roc_auc"]:
                mean, lo, hi = corrected_ci(b[metric].to_numpy() - a[metric].to_numpy())
                fd.append(dict(model=name, feature_set=spec, metric=metric, mean_diff=mean,
                               ci95_low=lo, ci95_high=hi))
    pd.DataFrame(fd).to_csv(TAB / "T6b_特征消融_相对基线差值.csv", index=False, encoding="utf-8-sig")

    # Coefficients / VIF / group permutation importance.
    coeff = pd.read_csv(TAB / "S6_标准化系数_三种设定.csv")
    key = coeff[coeff.feature.str.startswith("num__")].copy()
    key["feature"] = key.feature.str.replace("num__", "", regex=False)
    key[key["sample"] == "all"].pivot(index="feature", columns="spec", values="coef").reset_index().to_csv(
        TAB / "T7_关键数值系数_三种设定.csv", index=False, encoding="utf-8-sig")
    key.pivot(index="feature", columns=["sample", "spec"], values="coef").to_csv(
        TAB / "T7d_数值系数_样本敏感性.csv", encoding="utf-8-sig")
    # Also export the strongest categorical signs under the full model.
    coeff[(coeff["sample"] == "all") & (coeff.spec == "full")].sort_values("coef", ascending=False).to_csv(
        TAB / "T7b_全模型系数.csv", index=False, encoding="utf-8-sig")
    vif = pd.read_csv(TAB / "S5_数值特征VIF.csv")
    vif.to_csv(TAB / "T7c_VIF.csv", index=False, encoding="utf-8-sig")
    pi = pd.read_csv(RAW / "S5_分组置换重要性.csv")
    psum = pi.groupby("group").agg(mean=("f1_drop", "mean"), sd=("f1_drop", "std"),
                                   fold_mean_sd=("f1_drop", lambda s: 0.0)).reset_index()
    # Variation of the five fold means, more relevant than the 10 permutation repeats within a fold.
    foldmeans = pi.groupby(["group", "fold"]).f1_drop.mean().reset_index()
    fs = foldmeans.groupby("group").f1_drop.agg(sd_across_folds="std", min_fold="min", max_fold="max").reset_index()
    psum = psum.drop(columns="fold_mean_sd").merge(fs, on="group").sort_values("mean", ascending=False)
    psum.to_csv(TAB / "T8_分组置换重要性.csv", index=False, encoding="utf-8-sig")

    # Subgroup error audit on repeat 0 (each row is validated exactly once).
    from sklearn.metrics import precision_score, recall_score
    df = pd.read_csv(HERE.parent / "data" / "Telco-Customer-Churn.csv")
    groups_df = pd.DataFrame(index=df.index)
    groups_df["Contract"] = df["Contract"]
    groups_df["Tenure band"] = pd.cut(df["tenure"], bins=[-1, 12, 24, 48, np.inf],
                                      labels=["0-12", "13-24", "25-48", "49+"]).astype(str)
    groups_df["Senior citizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})
    audit = []
    for m in ["LogisticRegression", "GBDT"]:
        pm = preds[(preds.model == m) & (preds.repeat == 0)].set_index("row_id")
        for dim in ["Contract", "Tenure band", "Senior citizen"]:
            for val, g in groups_df.groupby(dim):
                ids = g.index
                yt = pm.loc[ids, "y_true"].to_numpy()
                yp = (pm.loc[ids, "prob"].to_numpy() >= .5).astype(int)
                n = len(ids); pos = int(yt.sum()); tp = int(((yt == 1) & (yp == 1)).sum())
                fn = int(((yt == 1) & (yp == 0)).sum()); fp = int(((yt == 0) & (yp == 1)).sum())
                if pos == 0:
                    r, lo, hi = np.nan, np.nan, np.nan
                else:
                    r = tp / pos
                    z = 1.959963984540054
                    den = 1 + z * z / pos
                    cen = (r + z * z / (2 * pos)) / den
                    half = z * np.sqrt(r * (1 - r) / pos + z * z / (4 * pos * pos)) / den
                    lo, hi = cen - half, cen + half
                audit.append(dict(model=m, dimension=dim, group=val, n=n, positives=pos,
                                  tp=tp, fn=fn, fp=fp, predicted_positive=int(tp + fp),
                                  recall=r, recall_ci95_low=lo, recall_ci95_high=hi,
                                  precision=tp / (tp + fp) if (tp + fp) else np.nan))
    pd.DataFrame(audit).to_csv(TAB / "T9_分组误差审计.csv", index=False, encoding="utf-8-sig")
    print("Tables written to", TAB)


if __name__ == "__main__":
    main()
