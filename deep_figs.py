# -*- coding: utf-8 -*-
"""Generate report figures solely from saved result tables."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "03_实验结果"
TAB = OUT / "表格"
FIG = OUT / "图"
RAW = OUT / "逐折明细"
PRED = OUT / "预测与阈值"
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({
    "font.size": 9.5, "axes.titlesize": 10.5, "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8,
    "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans",
    "pdf.fonttype": 42, "ps.fonttype": 42,
})
BLUE, RED, GREEN, GRAY, ORANGE = "#3B6FB6", "#C44E52", "#55A868", "#8C8C8C", "#D58B2C"
MODEL_LABEL = {"Logistic regression": "Logistic regression", "GBDT": "GBDT",
               "MLP": "MLP", "Random forest": "Random forest"}


def savefig(fig, name):
    fig.savefig(FIG / (name + ".pdf"), bbox_inches="tight")
    fig.savefig(FIG / (name + ".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("saved", name)


def d0_eda():
    df = pd.read_csv(HERE.parent / "data" / "Telco-Customer-Churn.csv")
    df["Churn01"] = (df.Churn == "Yes").astype(int)
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 5.2))
    ax = axes[0, 0]
    rates = df.groupby("Contract").Churn01.mean().reindex(["Month-to-month", "One year", "Two year"])
    bars = ax.bar(["Month-to-month", "One year", "Two year"], rates * 100, color=RED, alpha=.82)
    for b, v in zip(bars, rates * 100):
        ax.text(b.get_x() + b.get_width()/2, v + 1.0, f"{v:.1f}%", ha="center", fontsize=8)
    ax.axhline(df.Churn01.mean()*100, ls="--", c=GRAY, lw=.9)
    ax.set_ylim(0, 50); ax.set_ylabel("Churn rate (%)")
    ax.tick_params(axis="x", labelrotation=12)
    ax.set_title("(a) Contract type")
    ax = axes[0, 1]
    rates = df.groupby("InternetService").Churn01.mean().reindex(["Fiber optic", "DSL", "No"])
    bars = ax.bar(["Fiber optic", "DSL", "No internet"], rates * 100, color=ORANGE, alpha=.85)
    for b, v in zip(bars, rates * 100):
        ax.text(b.get_x() + b.get_width()/2, v + 1.0, f"{v:.1f}%", ha="center", fontsize=8)
    ax.axhline(df.Churn01.mean()*100, ls="--", c=GRAY, lw=.9)
    ax.set_ylim(0, 50); ax.set_title("(b) Internet service")
    ax = axes[1, 0]
    for val, lab, c in [("No", "Stayed", BLUE), ("Yes", "Churned", RED)]:
        ax.hist(df[df.Churn == val].tenure, bins=30, density=True, alpha=.55, color=c, label=lab)
    ax.set_xlabel("Tenure (months)"); ax.set_ylabel("Density")
    ax.legend(frameon=False); ax.set_title("(c) Tenure by outcome")
    ax = axes[1, 1]
    order = ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]
    rates = df.groupby("PaymentMethod").Churn01.mean().reindex(order)
    bars = ax.bar(["Electronic\ncheck", "Mailed\ncheck", "Bank transfer\n(auto)", "Credit card\n(auto)"],
                  rates * 100, color=GREEN, alpha=.85)
    for b, v in zip(bars, rates * 100):
        ax.text(b.get_x() + b.get_width()/2, v + 1.0, f"{v:.1f}%", ha="center", fontsize=8)
    ax.tick_params(axis="x", labelsize=7.6)
    ax.axhline(df.Churn01.mean()*100, ls="--", c=GRAY, lw=.9)
    ax.set_ylim(0, 55); ax.set_title("(d) Payment method")
    fig.tight_layout()
    savefig(fig, "D0_EDA")


def d1_robustness():
    s2 = pd.read_csv(RAW / "S2_嵌套CV.csv")
    order = ["Logistic regression", "GBDT", "MLP", "Random forest"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.05), gridspec_kw={"width_ratios": [1.05, 1.0]})
    ax = axes[0]
    data = [s2[s2.model_label == m].f1 for m in order]
    bp = ax.boxplot(data, widths=.48, patch_artist=True, showfliers=False,
                    medianprops=dict(color="black", lw=1.2))
    for patch, color in zip(bp["boxes"], [BLUE, GREEN, ORANGE, GRAY]):
        patch.set_facecolor(color); patch.set_alpha(.35); patch.set_edgecolor(color)
    rng = np.random.RandomState(7)
    for i, (vals, color) in enumerate(zip(data, [BLUE, GREEN, ORANGE, GRAY]), start=1):
        x = i + rng.uniform(-.12, .12, len(vals))
        ax.scatter(x, vals, s=10, color=color, alpha=.8, zorder=3)
        ax.hlines(vals.mean(), i - .25, i + .25, color="black", lw=1.8, ls="--")
    ax.set_xticks(range(1, 5), ["LR", "GBDT", "MLP", "RF"])
    ax.set_ylabel("Outer-fold F1")
    ax.set_title("(a) Nested CV: outer-fold F1")
    ax.grid(axis="y", alpha=.2)
    ax = axes[1]
    delta = pd.read_csv(TAB / "T2b_嵌套CV_与逻辑回归的配对差值.csv")
    keep = delta[delta.metric.isin(["f1", "pr_auc"]) & delta.comparison.str.contains(" - ")].copy()
    keep["other"] = keep.comparison.str.split(" - ").str[-1]
    metrics = [("f1", "F1", BLUE), ("pr_auc", "PR-AUC", RED)]
    ys = []
    for j, other in enumerate(order[1:]):
        for k, (metric, label, color) in enumerate(metrics):
            row = keep[(keep.other == other) & (keep.metric == metric)].iloc[0]
            y = j * 2.3 + (0.35 if k == 1 else 0)
            ax.errorbar(row.mean_diff, y, xerr=[[row.mean_diff - row.ci95_low], [row.ci95_high - row.mean_diff]],
                        fmt="o", color=color, ecolor=color, capsize=2.5, ms=4, lw=1.2,
                        label=label if j == 0 else None)
            ys.append((y, other))
    ax.axvline(0, color="black", lw=.8, ls="--")
    ax.set_yticks([j * 2.3 + .17 for j in range(len(order) - 1)], ["GBDT", "MLP", "RF"])
    ax.set_xlabel("Mean paired difference (LR − model)")
    ax.set_title("(b) Paired differences with 95% interval")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(axis="x", alpha=.2)
    fig.tight_layout()
    savefig(fig, "D1_robustness")


def _oof():
    base = pd.read_csv(PRED / "S2_嵌套CV_折外预测.csv")
    base = base[base.model.isin(["LogisticRegression", "GBDT"]) & (base.repeat == 0)].copy()
    base["treatment"] = "base"
    extra = pd.read_csv(PRED / "S3_不平衡处理_折外预测.csv")
    extra = extra[extra.repeat == 0].copy()
    return pd.concat([base, extra], ignore_index=True)


def d2_calibration():
    d = _oof()
    treat = [("base", "Original", BLUE), ("class_weight", "Class weight", ORANGE),
             ("smote", "SMOTE", RED)]
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 3.0), sharey=True)
    for ax, name in zip(axes, ["LogisticRegression", "GBDT"]):
        for key, lab, color in treat:
            g = d[(d.model == name) & (d.treatment == key)]
            p_true, p_pred = calibration_curve(g.y_true, g.prob, n_bins=10, strategy="quantile")
            ax.plot(p_pred, p_true, marker="o", ms=3.5, lw=1.4, label=lab, color=color)
        ax.plot([0, 1], [0, 1], ls="--", c=GRAY, lw=.8, label="Perfect")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_xlabel("Mean predicted churn probability")
        ax.set_title("(a) LR" if name == "LogisticRegression" else "(b) GBDT")
        ax.grid(alpha=.15)
    axes[0].set_ylabel("Observed churn rate")
    handles, labels = axes[0].get_legend_handles_labels()
    axes[1].legend(handles, labels, frameon=False, loc="upper left")
    fig.tight_layout()
    savefig(fig, "D2_calibration")


def d3_decisions():
    sv = pd.read_csv(TAB / "T4c_相对默认阈值节省.csv")
    t5 = pd.read_csv(TAB / "T5_固定容量名单.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.05))
    ax = axes[0]
    width = .34
    ks = [2, 5, 10, 20]
    for i, (name, lab, color) in enumerate([("LogisticRegression", "LR", BLUE), ("GBDT", "GBDT", GREEN)]):
        g = sv[sv.model == name].sort_values("cost_ratio")
        ax.bar(np.arange(len(ks)) + (i - .5) * width, g["mean"] * 100, width,
               color=color, alpha=.85, label=lab)
    ax.set_xticks(range(len(ks)), [str(k) for k in ks])
    ax.set_xlabel("Cost ratio k = cost(FN) / cost(FP)")
    ax.set_ylabel("Cost reduction vs threshold 0.5 (%)")
    ax.set_title("(a) OOF-selected cost-sensitive threshold")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=.2)
    ax = axes[1]
    for name, lab, color, offset in [("LogisticRegression", "LR", BLUE, -.12), ("GBDT", "GBDT", GREEN, .12)]:
        g = t5[t5.model == name].sort_values("capacity")
        ax.errorbar(np.arange(len(g)) + offset, g.recall_mean, yerr=g.recall_sd,
                    marker="o", capsize=2.5, ms=4, lw=1.4, color=color, label=lab)
    ax.plot(np.arange(3), [.1, .2, .3], ls="--", c=GRAY, lw=.8, label="Random")
    ax.set_xticks(range(3), ["10%", "20%", "30%"])
    ax.set_xlabel("Highest-risk fraction contacted")
    ax.set_ylabel("Share of churners captured")
    ax.set_title("(b) Fixed-capacity contact list")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="y", alpha=.2)
    fig.tight_layout()
    savefig(fig, "D3_decisions")


def d4_feature_ablation():
    t = pd.read_csv(TAB / "T6b_特征消融_相对基线差值.csv")
    label = {"service_count": "+Service count", "autopay": "+Auto-pay",
             "tenure_band": "+Tenure band", "all3": "+All three",
             "no_total": "Drop TotalCharges", "no_monthly": "Drop MonthlyCharges"}
    fig, axes = plt.subplots(1, 2, figsize=(7.3, 3.15), sharey=False)
    for ax, name, title in zip(axes, ["LogisticRegression", "GBDT"], ["(a) Logistic regression", "(b) GBDT"]):
        g = t[(t.model == name) & (t.metric == "f1")].copy()
        order = [s for s in ["service_count", "autopay", "tenure_band", "all3", "no_total", "no_monthly"] if s in set(g.feature_set)]
        g = g.set_index("feature_set").loc[order].reset_index()
        colors = [BLUE if s not in ("no_total", "no_monthly") else RED for s in g.feature_set]
        for i, row in g.iterrows():
            ax.errorbar(row.mean_diff, i, xerr=[[row.mean_diff - row.ci95_low], [row.ci95_high - row.mean_diff]],
                        fmt="o", color=colors[i], capsize=2.2, ms=4, lw=1.2)
        ax.axvline(0, color="black", lw=.8, ls="--")
        ax.set_yticks(range(len(g)), [label[s] for s in g.feature_set])
        ax.set_xlabel("Δ F1 vs base (95% interval)")
        ax.set_title(title)
        ax.grid(axis="x", alpha=.2)
    fig.tight_layout()
    savefig(fig, "D4_feature_ablation")


def d5_coefficients():
    coef = pd.read_csv(TAB / "S6_标准化系数_三种设定.csv")
    coef = coef[coef.feature.str.startswith("num__")].copy()
    coef["feature"] = coef.feature.str.replace("num__", "", regex=False)
    fig, ax = plt.subplots(figsize=(6.9, 3.0))
    order = ["tenure", "MonthlyCharges", "TotalCharges"]
    specs = [("old_train", "full", "Old train, all", GRAY),
             ("all", "full", "Full data, all", BLUE),
             ("all", "no_total", "Full data, drop Total", GREEN),
             ("all", "no_monthly", "Full data, drop Monthly", RED)]
    width = .19
    for i, (sample, spec, lab, color) in enumerate(specs):
        vals = []
        for feat in order:
            r = coef[(coef["sample"] == sample) & (coef.spec == spec) & (coef.feature == feat)]
            vals.append(float(r.coef.iloc[0]) if len(r) else np.nan)
        ax.bar(np.arange(3) + (i - 1.5) * width, vals, width, label=lab, color=color)
    ax.axhline(0, lw=.8, c="black")
    ax.set_xticks(range(3), ["Tenure", "Monthly charges", "Total charges"])
    ax.set_ylabel("Standardized LR coefficient")
    ax.set_title("Charge coefficients are sensitive to sample and variable set")
    ax.legend(frameon=False, fontsize=7.2, ncol=2)
    ax.grid(axis="y", alpha=.2)
    fig.tight_layout()
    savefig(fig, "D5_collinearity")


def d6_group_importance():
    g = pd.read_csv(TAB / "T8_分组置换重要性.csv").sort_values("mean")
    fig, ax = plt.subplots(figsize=(5.8, 3.4))
    ax.barh(g.group, g["mean"], xerr=g.sd_across_folds, color=GREEN, alpha=.85, capsize=2)
    ax.set_xlabel("Mean F1 drop after permuting the whole group")
    ax.set_title("Grouped permutation importance (5 validation folds)")
    ax.grid(axis="x", alpha=.15)
    fig.tight_layout()
    savefig(fig, "D6_group_importance")


if __name__ == "__main__":
    d0_eda()
    d1_robustness()
    d2_calibration()
    d3_decisions()
    d4_feature_ablation()
    d5_coefficients()
    d6_group_importance()
