# -*- coding: utf-8 -*-
"""Assemble the Chinese supplementary material from the saved CSV tables."""
from pathlib import Path
import pandas as pd
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

HERE = Path(__file__).resolve().parent
REV = HERE.parent
TAB = REV / "03_实验结果" / "表格"
OUT = REV / "01_报告" / "深度实验补充材料_机器学习客户流失预测.docx"


def set_cn(run, name="宋体", size=10.5, bold=False):
    run.font.name = "Times New Roman"
    run._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), name)
    run.font.size = Pt(size)
    run.bold = bold


def shade(cell, hexcolor="EAF0F7"):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), hexcolor)
    tcPr.append(shd)


def h(text, level=1):
    p = doc.add_heading("", level=level)
    p.paragraph_format.space_before = Pt(10 if level == 1 else 7)
    p.paragraph_format.space_after = Pt(4)
    r = p.add_run(text)
    set_cn(r, "黑体", 14 if level == 1 else 11.5, True)
    r.font.color.rgb = RGBColor(0, 0, 0)


def para(text, bold_prefix=None):
    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = Cm(0.74)
    p.paragraph_format.line_spacing = 1.3
    p.paragraph_format.space_after = Pt(3)
    if bold_prefix:
        r = p.add_run(bold_prefix)
        set_cn(r, bold=True)
    r = p.add_run(text)
    set_cn(r)
    return p


def add_table(df, caption, widths=None):
    rep = {"Logistic regression": "逻辑回归", "LogisticRegression": "逻辑回归",
           "Random forest": "随机森林", "RandomForest": "随机森林",
           "Decision tree": "决策树", "DecisionTree": "决策树", "SVM (RBF)": "SVM（RBF）",
           "SVM-RBF": "SVM（RBF）", "GBDT(sklearn)": "GBDT"}
    df = df.copy()
    for col in df.columns:
        if col in ("模型", "model", "model_label"):
            df[col] = df[col].astype(str).replace(rep)
        if col == "comparison":
            df[col] = df[col].astype(str).str.replace("Logistic regression", "逻辑回归", regex=False)
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_before = Pt(5)
    cap.paragraph_format.space_after = Pt(2)
    r = cap.add_run(caption)
    set_cn(r, "宋体", 9, True)
    t = doc.add_table(rows=1, cols=len(df.columns))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.style = "Table Grid"
    for j, c in enumerate(df.columns):
        cell = t.rows[0].cells[j]
        cell.text = ""
        rr = cell.paragraphs[0].add_run(str(c))
        set_cn(rr, "宋体", 8, True)
        cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        shade(cell)
    trPr = t.rows[0]._tr.get_or_add_trPr()
    th = OxmlElement("w:tblHeader")
    th.set(qn("w:val"), "true")
    trPr.append(th)
    for _, row in df.iterrows():
        cells = t.add_row().cells
        for j, v in enumerate(row):
            cells[j].text = ""
            rr = cells[j].paragraphs[0].add_run(str(v))
            set_cn(rr, "宋体", 8)
            cells[j].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        tr = cells[0]._tc.getparent().get_or_add_trPr()
        cs = OxmlElement("w:cantSplit")
        tr.append(cs)
    if widths:
        for row in t.rows:
            for j, w in enumerate(widths):
                row.cells[j].width = Cm(w)
    doc.add_paragraph().paragraph_format.space_after = Pt(0)


def load(name):
    return pd.read_csv(TAB / name)


doc = Document()
sec = doc.sections[0]
sec.top_margin = Cm(2.0)
sec.bottom_margin = Cm(1.8)
sec.left_margin = Cm(1.9)
sec.right_margin = Cm(1.7)
style = doc.styles["Normal"]
style.font.name = "Times New Roman"
style.font.size = Pt(10.5)
style.element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("深度实验补充材料")
set_cn(r, "黑体", 20, True)
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("《基于机器学习的电信客户流失预测》配套材料")
set_cn(r, "宋体", 12)

para("本材料给出修订版报告正文所引用的全部汇总表，便于核对数值；逐折原始记录、全模型系数和折外预测另以 CSV 形式保存。所有新实验均保留原报告与旧结果，不直接覆盖。除特别说明外，表中的“25”指5折分层交叉验证重复5次形成的25个外层折；区间为Nadeau–Bengio式修正重采样95%区间，用于描述跨折不确定性，不宜当作强显著性检验。")
para("数据为IBM Telco客户流失公开数据（7043行，26.54%流失）；预处理、One-Hot编码、标准化、SMOTE和调参均只在相应训练折内拟合。原测试集上的六模型指标由新管线精确复现到四位小数（表S0）。因为原测试结果已经参与后续分析，新结论的主要依据是全数据交叉验证，而不是把这同一测试集再次称为“完全独立”验证。")

h("S1　原始测试集复现核验")
s0 = pd.read_csv(TAB / "S0_旧测试集复现.csv").rename(columns={"model": "模型"})
for c in ["new_accuracy", "new_precision", "new_recall", "new_f1", "new_roc_auc", "accuracy", "precision", "recall", "f1", "roc_auc"]:
    s0[c] = s0[c].astype(float).map(lambda x: f"{x:.4f}")
add_table(s0[["模型", "accuracy", "new_accuracy", "f1", "new_f1", "roc_auc", "new_roc_auc"]].rename(columns={
    "accuracy": "旧准确率", "new_accuracy": "新准确率", "f1": "旧F1", "new_f1": "新F1", "roc_auc": "旧AUC", "new_roc_auc": "新AUC"}),
    "表S0  旧报告测试指标与新管线复现结果（n=1409）", [3.4, 1.55, 1.55, 1.4, 1.4, 1.4, 1.4])
para("六模型的准确率、精确率、召回率、F1和AUC均逐项一致。这同时确认了原结果可复现，以及新代码在原始划分上没有改变比较口径。")

h("S2　稳健性：固定超参数重复CV与完整嵌套CV")
t1 = load("T1_重复CV_六模型.csv")
def mean_sd(mean, sd, digits=3):
    return f"{mean:.{digits}f}±{sd:.{digits}f}"
t1["Fixed F1"] = [mean_sd(a, b) for a, b in zip(t1.f1_mean, t1.f1_sd)]
t1["PR-AUC"] = [mean_sd(a, b) for a, b in zip(t1.pr_auc_mean, t1.pr_auc_sd)]
t1["ROC-AUC"] = [mean_sd(a, b) for a, b in zip(t1.roc_auc_mean, t1.roc_auc_sd)]
add_table(t1[["model_label", "Fixed F1", "PR-AUC", "ROC-AUC", "mean_rank"]].rename(columns={
    "model_label": "模型", "mean_rank": "平均F1排名"}), "表S1  固定原超参数、5折×5次重复CV（25外层折）", [3.6, 3.4, 3.4, 3.4, 2.4])
para("这一层只反映数据划分的稳定性：超参数沿用原实验的最优值，未在外层折中重新选择，因此不能视作无偏泛化估计。逻辑回归F1点估计最高，GBDT的PR-AUC/AUC略高；决策树和SVM在两项排序指标上落后。")

t2 = load("T2_嵌套CV_四模型.csv")
add_table(t2[["model_label", "f1_mean", "f1_sd", "pr_auc_mean", "roc_auc_mean", "precision_mean", "recall_mean", "brier_mean"]].round(4).rename(columns={
    "model_label": "模型", "f1_mean": "F1", "f1_sd": "F1标准差", "pr_auc_mean": "PR-AUC", "roc_auc_mean": "ROC-AUC",
    "precision_mean": "精确率", "recall_mean": "召回率", "brier_mean": "Brier"}), "表S2  完整嵌套CV：四个入围模型（25外层折）", [3.4, 1.5, 1.7, 1.7, 1.7, 1.6, 1.6, 1.5])
para("嵌套验证中每个外层训练折内重新做5折网格搜索，选参与预处理不接触外层验证部分。与固定超参数结果对照可见，逻辑回归F1仍为0.6012，GBDT为0.5880；GBDT的PR-AUC为0.6635，逻辑回归为0.6556。")

t2b = load("T2b_嵌套CV_与逻辑回归的配对差值.csv")
t2b["平均差（95%区间）"] = [f"{a:+.4f} [{b:+.4f}, {c:+.4f}]" for a, b, c in zip(t2b.mean_diff, t2b.ci95_low, t2b.ci95_high)]
add_table(t2b[["comparison", "metric", "平均差（95%区间）", "improved_folds"]].rename(columns={
    "comparison": "配对（逻辑回归减）", "metric": "指标", "improved_folds": "逻辑回归更高的折数"}),
    "表S3  配对差值：只有相对随机森林的F1区间不跨0", [7.0, 2.2, 6.2, 2.4])

h("S3　类别不平衡处理：性能、校准与代价")
t3 = load("T3_不平衡处理_汇总.csv")
trmap = {"base": "原始", "class_weight": "类别加权", "smote": "SMOTE"}
t3["处理"] = t3.treatment.map(trmap)
add_table(t3[["model_label", "处理", "f1_mean", "precision_mean", "recall_mean", "pr_auc_mean", "roc_auc_mean", "brier_mean", "log_loss_mean"]].round(4).rename(columns={
    "model_label": "模型", "f1_mean": "F1", "precision_mean": "精确率", "recall_mean": "召回率", "pr_auc_mean": "PR-AUC",
    "roc_auc_mean": "ROC-AUC", "brier_mean": "Brier", "log_loss_mean": "对数损失"}), "表S4  三种训练处理的25折均值", [2.9, 2.0, 1.4, 1.4, 1.4, 1.5, 1.5, 1.4, 1.6])

t3b = load("T3b_不平衡处理_相对基线差值.csv")
t3b["处理"] = t3b.treatment.map(trmap)
t3b["差值（95%区间）"] = [f"{a:+.4f} [{b:+.4f}, {c:+.4f}]" for a, b, c in zip(t3b.mean_diff, t3b.ci95_low, t3b.ci95_high)]
add_table(t3b[["model", "处理", "metric", "差值（95%区间）"]].rename(columns={"model": "模型", "metric": "指标"}),
          "表S5  不平衡处理相对原始训练的配对差值", [4.0, 2.3, 1.8, 7.8])
para("F1提高的区间均不跨0；但PR-AUC与ROC-AUC的区间均覆盖0，说明排序能力未获提升。Brier分数增加为正且区间不跨0，说明概率校准变差。处理提高了召回，却把预测为流失的比例大致提高一倍，精确率随之下降。")
t3c = load("T3c_不平衡策略默认阈值代价.csv")
t3c["处理"] = t3c.treatment.map(trmap)
add_table(t3c[["model", "处理", "contact_rate", "recall", "precision", "cost_k5", "cost_k10"]].round(3).rename(columns={
    "model": "模型", "contact_rate": "联系比例", "recall": "召回率", "precision": "精确率", "cost_k5": "代价k=5", "cost_k10": "代价k=10"}),
    "表S6  默认阈值0.5下的联系比例与归一化错误代价", [3.6, 2.1, 1.8, 1.7, 1.7, 2.0, 2.0])
para("以k=5为例，逻辑回归原始模型平均代价0.668，类别加权或SMOTE为0.464；仅用训练折内层折外概率选阈值的基线模型为0.424（表S7）。可见加权带来的收益大部分可以由更透明的阈值移动实现，且不会破坏原始概率的校准。")

h("S4　代价敏感阈值与固定容量名单")
t4b = load("T4b_内层选择阈值.csv").copy()
t4b["mean±sd"] = [f"{a:.3f}±{b:.3f}" for a, b in zip(t4b["mean"], t4b.sd)]
add_table(t4b[["model", "cost_ratio", "mean±sd", "minimum", "median", "maximum"]].round(3).rename(columns={
    "model": "模型", "cost_ratio": "代价比k", "minimum": "最小", "median": "中位", "maximum": "最大"}),
    "表S7a  每折仅由训练折内层折外概率选择的阈值", [3.8, 1.6, 3.0, 1.6, 1.6, 1.6])
t4 = load("T4_代价策略汇总.csv")
t4s = t4[t4.policy.isin(["default", "oof_cost", "none", "all"])].copy()
pmap = {"default": "阈值0.5", "oof_cost": "内层选阈值", "none": "不联系", "all": "联系全部"}
t4s["策略"] = t4s.policy.map(pmap)
add_table(t4s[["model", "cost_ratio", "策略", "contact_rate", "recall", "precision", "cost_per_customer"]].round(3).rename(columns={
    "model": "模型", "cost_ratio": "k", "contact_rate": "联系比例", "recall": "召回率", "precision": "精确率", "cost_per_customer": "每客户错误代价"}),
    "表S7b  归一化错误代价：FP+k·FN（仅计两类错误）", [3.1, 0.8, 2.1, 1.6, 1.5, 1.6, 2.7])
t4c = load("T4c_相对默认阈值节省.csv")
t4c["平均降幅"] = (t4c["mean"] * 100).round(1).astype(str) + "%"
add_table(t4c[["model", "cost_ratio", "平均降幅", "std"]].round(3).rename(columns={"model": "模型", "cost_ratio": "k", "std": "折间标准差"}),
          "表S8  相对默认阈值0.5的代价降幅", [4.6, 1.4, 3.0, 2.5])
t5 = load("T5_固定容量名单.csv")
add_table(t5[["model", "capacity", "recall_mean", "precision_mean", "lift_mean"]].round(3).rename(columns={
    "model": "模型", "capacity": "风险最高比例", "recall_mean": "召回率", "precision_mean": "名单精确率", "lift_mean": "相对随机提升倍数"}),
    "表S9  固定容量高风险名单（25折均值）", [4.6, 2.5, 2.2, 2.4, 3.8])
para("固定容量名单分析不依赖阈值：按预测概率排序，只联系q比例客户。两模型在q=10%、20%、30%的召回率均接近，GBDT的排序指标优势没有带来实质的名单收益。代价表只计FP与FN错误，不将正确联系成本或留存收益计入，因此仅作假设情景。")

h("S5　特征消融、共线性与分组重要性")
t6 = load("T6_特征消融_汇总.csv")
lab = {"base": "基线", "service_count": "+服务数", "autopay": "+自动付款", "tenure_band": "+时长分档", "all3": "+三项全加", "no_total": "-总费用", "no_monthly": "-月费"}
t6["特征集"] = t6.feature_set.map(lab)
add_table(t6[["model", "特征集", "f1_mean", "pr_auc_mean", "roc_auc_mean", "brier_mean"]].round(4).rename(columns={
    "model": "模型", "f1_mean": "F1", "pr_auc_mean": "PR-AUC", "roc_auc_mean": "ROC-AUC", "brier_mean": "Brier"}),
    "表S10  特征工程与删变量消融（25折均值）", [3.1, 2.3, 1.4, 1.6, 1.7, 1.5])
t6b = load("T6b_特征消融_相对基线差值.csv")
t6b["特征集"] = t6b.feature_set.map(lab)
t6b["差值（95%区间）"] = [f"{a:+.4f} [{b:+.4f}, {c:+.4f}]" for a, b, c in zip(t6b.mean_diff, t6b.ci95_low, t6b.ci95_high)]
add_table(t6b[t6b.metric.isin(["f1", "pr_auc"])][["model", "特征集", "metric", "差值（95%区间）"]].rename(columns={
    "model": "模型", "metric": "指标"}), "表S11  特征消融相对基线的配对差值", [3.0, 2.8, 1.4, 8.5])
para("三项新特征均未给两种模型带来稳定一致的F1或PR-AUC增益，多数区间跨0。在网时长分档使逻辑回归F1下降而PR-AUC略升，这种指标依赖的分化在GBDT上不复现。因此最终保留原特征集，不追加冗余变量。")

vor = pd.read_csv(TAB / "T7c_VIF.csv")
vor["vif"] = vor["vif"].round(2)
add_table(vor.rename(columns={"feature": "数值特征", "vif": "VIF"}), "表S12  数值特征方差膨胀因子", [8, 6])
co = pd.read_csv(TAB / "S6_标准化系数_三种设定.csv")
co = co[co.feature.str.startswith("num__")].copy()
co["变量"] = co.feature.str.replace("num__", "", regex=False)
co["样本"] = co["sample"].map({"all": "全部数据", "old_train": "原训练集"})
co["设定"] = co["spec"].map({"full": "三个全入", "no_total": "去总费用", "no_monthly": "去月费"})
pv = co.pivot_table(index=["变量", "样本", "设定"], values="coef", aggfunc="first").reset_index()
pv["系数"] = pv.coef.round(3)
add_table(pv[["变量", "样本", "设定", "系数"]], "表S13  标准化逻辑回归数值系数（C=10，仅作描述）", [3.3, 2.7, 3.1, 2.1])
para("在网时长、月费、总费用VIF分别为5.84、3.22、9.51。原训练集全设定中月费系数为−2.007、总费用为+0.585；全数据重拟合变为+0.162与+0.734，符号翻转。全数据去掉总费用后月费为+0.301，但在原训练划分上删除总费用仍得−1.858。因此月费负系数不能作为稳定结论，删单个共线变量也不能保证修复。")

imp = load("T8_分组置换重要性.csv")
add_table(imp[["group", "mean", "sd_across_folds", "min_fold", "max_fold"]].round(4).rename(columns={
    "group": "特征组", "mean": "平均F1下降", "sd_across_folds": "折间标准差", "min_fold": "最小折", "max_fold": "最大折"}),
    "表S14  分组置换重要性：五个验证折×每组10次", [4.2, 2.2, 2.6, 1.8, 1.8])
para("在网时长的F1下降最大且最稳定；合同类型和全部附加服务组次之；互联网服务的中位排名受分组和折间变异影响较大。置换是模型依赖的度量，不等于因果效应。")

h("S6　按合同类型的分组误差审计")
audit = pd.read_csv(TAB / "T9_分组误差审计.csv")
audit = audit[audit.dimension == "Contract"].copy()
audit["模型"] = audit.model.map({"LogisticRegression": "逻辑回归", "GBDT": "GBDT"})
audit["召回率（95%区间）"] = [f"{a:.3f} [{b:.3f}, {c:.3f}]" for a, b, c in zip(audit.recall, audit.recall_ci95_low, audit.recall_ci95_high)]
add_table(audit[["模型", "group", "positives", "tp", "fn", "fp", "召回率（95%区间）"]].rename(columns={
    "group": "合同类型", "positives": "流失人数", "tp": "TP", "fn": "FN", "fp": "FP"}),
    "表S15  阈值0.5下按合同类型的流失召回（重复1的折外预测）", [2.5, 3.2, 1.7, 1.2, 1.2, 1.2, 4.2])
para("逻辑回归对月付客户召回率为62.6%，对一年期仅1/166（0.6%），对两年期0/48；GBDT呈现相同模式。两年期流失样本量小，Wilson区间很宽，因此应把它作为后续验证的警示而非确定性公平性结论。统一阈值对少数低风险的长期合同流失者几乎不敏感。")

h("S7　文件与复现索引")
para("逐折结果位于“03_实验结果/逐折明细”，包括固定重复CV、嵌套CV、不平衡处理、特征消融、分组置换和固定容量明细；原始折外概率和每折选定阈值位于“预测与阈值”；全部汇总表位于“表格”。配套代码deep_experiments.py按reproduce、stability、nested、imbalance、features、interpret分阶段运行；analyze_results.py只读取结果生成表，deep_figs.py只读取结果制图，避免图表各自训练造成数字漂移。")
para("关键文件对应：T1/T2/T2b→报告图2、表3；T3/T3b/T3c→表4、图3；T4/T4b/T4c/T5→图4、表5；T6/T6b→图5；S6/系数/VIF→图6；T8→图7；T9→表6。")

doc.save(OUT)
print("written", OUT, OUT.stat().st_size)
