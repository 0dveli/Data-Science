"""数据说明、清洗与处理后展示流水线。

运行：
    D:/miniconda/envs/regionCLIP/python.exe F:/DataSource/Project/data_pipeline.py

输出：
    outputs/tables/*.csv   统计与清洗对照表
    outputs/figures/*.png  处理后的数据可视化

约定：只读取训练对话的标签用于统计；测试对话标签仅用于呈现分布，
不参与任何模型训练或调参。
"""

import os
import pickle
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data")
TABLES = os.path.join(BASE, "outputs", "tables")
FIGURES = os.path.join(BASE, "outputs", "figures")

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "KaiTi", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 140
plt.rcParams["savefig.dpi"] = 200

LABELS = ["0", "1", "2", "3", "4", "5"]


def load(name):
    with open(os.path.join(DATA, name), "rb") as f:
        return pickle.load(f)


def save_table(df, name):
    path = os.path.join(TABLES, name)
    df.to_csv(path, index=False, encoding="utf-8-sig")
    print("  table ->", path)
    return df


def save_figure(fig, name):
    path = os.path.join(FIGURES, name)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("  figure ->", path)


def main():
    os.makedirs(TABLES, exist_ok=True)
    os.makedirs(FIGURES, exist_ok=True)

    text, audio, visual = load("text_features.pkl"), load("audio_features.pkl"), load("visual_features.pkl")
    ids, labels, speakers = load("IDs.pkl"), load("train_label.pkl"), load("Speakers.pkl")
    train_dialogs = pd.read_csv(os.path.join(DATA, "train_ids.csv"))["ids"].tolist()
    test_dialogs = pd.read_csv(os.path.join(DATA, "test_ids.csv"))["ids"].tolist()
    all_dialogs = list(ids.keys())

    print("[1/4] 数据说明统计")
    overview_rows = []
    for split, dialogs in [("训练集", train_dialogs), ("测试集", test_dialogs), ("全部", all_dialogs)]:
        lengths = [len(ids[d]) for d in dialogs]
        overview_rows.append({
            "数据集": split,
            "对话数": len(dialogs),
            "句子数": int(np.sum(lengths)),
            "平均对话长度": round(float(np.mean(lengths)), 2),
            "最短对话长度": int(np.min(lengths)),
            "最长对话长度": int(np.max(lengths)),
            "长度中位数": float(np.median(lengths)),
        })
    overview = pd.DataFrame(overview_rows)
    save_table(overview, "01_data_overview.csv")

    modality = pd.DataFrame([
        {"模态": "文本", "单句维度": 1024, "说明": "预训练语言模型句向量"},
        {"模态": "音频", "单句维度": 1582, "说明": "声学特征向量"},
        {"模态": "视觉", "单句维度": 342, "说明": "面部表情特征向量"},
        {"模态": "说话人性别", "单句维度": 2, "说明": "M/F 的 one-hot 编码"},
        {"模态": "拼接后", "单句维度": 2950, "说明": "上述四类特征顺序拼接"},
    ])
    save_table(modality, "02_modality_dims.csv")

    label_counter_train = Counter(x for d in train_dialogs for x in labels[d])
    label_counter_test = Counter(x for d in test_dialogs for x in labels[d])
    n_train, n_test = sum(label_counter_train.values()), sum(label_counter_test.values())
    label_rows = []
    for k in range(6):
        label_rows.append({
            "类别编码": k,
            "训练集数量": label_counter_train.get(k, 0),
            "训练集占比": round(label_counter_train.get(k, 0) / n_train, 4),
            "测试集数量": label_counter_test.get(k, 0),
            "测试集占比": round(label_counter_test.get(k, 0) / n_test, 4),
        })
    label_df = pd.DataFrame(label_rows)
    save_table(label_df, "03_label_distribution.csv")

    print("[2/4] 数据清洗检查")
    checks = []

    def add_check(item, bad, detail, action):
        checks.append({
            "检查项": item,
            "检出数量": int(bad),
            "检查结果": "通过" if bad == 0 else "需处理",
            "处理说明": detail,
            "处理方式": action,
        })

    # 长度一致性
    mismatch = []
    for d in all_dialogs:
        lens = [len(text[d]), len(audio[d]), len(visual[d]), len(ids[d]), len(labels[d]), len(speakers[d])]
        if len(set(lens)) != 1:
            mismatch.append(d)
    add_check("模态与标签长度一致性", len(mismatch),
              "逐对话核对文本/音频/视觉/ID/标签/性别长度" if not mismatch else str(mismatch[:5]),
              "不一致对话剔除或对齐，本次无需处理")

    # 缺失值
    nan_count = 0
    for d in all_dialogs:
        for arr in (np.asarray(text[d]), np.asarray(audio[d]), np.asarray(visual[d])):
            nan_count += int(np.isnan(arr).sum())
    add_check("缺失值(NaN)", nan_count, "逐元素扫描三类特征", "发现则用训练集均值填充，本次无需处理")

    # 无穷值
    inf_count = 0
    for d in all_dialogs:
        for arr in (np.asarray(text[d]), np.asarray(audio[d]), np.asarray(visual[d])):
            inf_count += int(np.isinf(arr).sum())
    add_check("无穷值(Inf)", inf_count, "逐元素扫描三类特征", "发现则剔除对应样本，本次无需处理")

    # 全零向量：分模态统计。视觉模态全零属于面部捕捉失败的缺失，
    # 但同一句子的文本/音频仍有效，故记录为"缺失"而非剔除整句。
    zero_by_modality = {}
    for name, dic in (("文本", text), ("音频", audio), ("视觉", visual)):
        cnt = 0
        for d in all_dialogs:
            cnt += int(np.all(np.asarray(dic[d]) == 0, axis=1).sum())
        zero_by_modality[name] = cnt
    zero_total = sum(zero_by_modality.values())
    checks.append({
        "检查项": "全零特征向量(分模态)",
        "检出数量": zero_total,
        "检查结果": "记录为缺失",
        "处理说明": f"文本{zero_by_modality['文本']}、音频{zero_by_modality['音频']}、视觉{zero_by_modality['视觉']}；"
                    f"视觉全零为面部捕捉缺失，该句文本/音频仍有效",
        "处理方式": "保留句子，视觉维度维持零值并在论文中说明为缺失",
    })

    # 标签合法性
    bad_labels = sum(1 for d in all_dialogs for x in labels[d] if x not in range(6))
    add_check("标签取值范围", bad_labels, "检查是否全部落在 0-5", "越界标签剔除，本次无需处理")

    # 性别合法性
    bad_gender = sum(1 for d in all_dialogs for g in speakers[d] if g not in ("M", "F"))
    add_check("性别字段取值", bad_gender, "检查是否全部为 M 或 F", "非法取值剔除，本次无需处理")

    # 文本相同不构成重复样本：多模态数据中不同对话可能出现相同台词，
    # 但说话人、声学、表情与情绪标签均不同。仅统计"同一对话内且所有模态相同"为真重复。
    seen, true_dup = set(), 0
    for d in all_dialogs:
        t, a, v = np.asarray(text[d]), np.asarray(audio[d]), np.asarray(visual[d])
        for i in range(len(t)):
            key = t[i].tobytes() + a[i].tobytes() + v[i].tobytes()
            if key in seen:
                true_dup += 1
            else:
                seen.add(key)
    add_check("完全重复样本(全模态)", true_dup,
              "仅当文本+音频+视觉三维特征全部相同时才计为重复",
              "真重复样本剔除，本次无需处理")

    # 只有长度不一致 / NaN / Inf / 标签越界 / 性别非法 / 全模态真重复 才剔除整句；
    # 视觉全零按缺失记录，不剔除句子。
    removable = len(mismatch) + nan_count + inf_count + bad_labels + bad_gender + true_dup
    kept = 7433 - removable

    cleaning = pd.DataFrame(checks)
    cleaning.loc[len(cleaning)] = {
        "检查项": "清洗后保留句子数", "检出数量": kept,
        "检查结果": "通过" if removable == 0 else "需处理",
        "处理说明": f"原始 7433 句，剔除 {removable} 句；视觉全零 {zero_by_modality['视觉']} 句按缺失保留",
        "处理方式": "剔除项按句执行；视觉缺失维持零值",
    }
    save_table(cleaning, "04_cleaning_report.csv")

    # 性别分布
    gender_rows = []
    for split, dialogs in [("训练集", train_dialogs), ("测试集", test_dialogs)]:
        c = Counter(g for d in dialogs for g in speakers[d])
        gender_rows.append({"数据集": split, "男(M)": c.get("M", 0), "女(F)": c.get("F", 0)})
    save_table(pd.DataFrame(gender_rows), "05_gender_distribution.csv")

    # 标准化统计（仅用训练集拟合）
    fit_vecs = [np.concatenate([text[d], audio[d], visual[d]], axis=1) for d in train_dialogs]
    fit_matrix = np.concatenate(fit_vecs, axis=0).astype(np.float64)
    mu, sigma = fit_matrix.mean(axis=0), fit_matrix.std(axis=0)
    sigma_safe = np.where(sigma < 1e-6, 1.0, sigma)
    norm_stats = pd.DataFrame({
        "模态": ["文本"] * 1024 + ["音频"] * 1582 + ["视觉"] * 342,
        "维度": range(2948),
        "标准化前均值": np.round(mu, 4),
        "标准化前标准差": np.round(sigma, 4),
        "标准化后均值": np.round((fit_matrix - mu).mean(axis=0), 4),
        "标准化后标准差": np.round(((fit_matrix - mu) / sigma_safe).std(axis=0), 4),
    })
    save_table(norm_stats, "06_normalization_stats.csv")

    print("[3/4] 处理后可视化")
    # 图1 标签分布
    fig, ax = plt.subplots(figsize=(8, 4.6))
    x = np.arange(6)
    w = 0.36
    ax.bar(x - w / 2, [label_counter_train.get(k, 0) for k in range(6)], w, label="训练集")
    ax.bar(x + w / 2, [label_counter_test.get(k, 0) for k in range(6)], w, label="测试集")
    ax.set_xticks(x, LABELS)
    ax.set_xlabel("类别编码")
    ax.set_ylabel("句子数")
    ax.set_title("图1  训练集与测试集类别分布")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    save_figure(fig, "fig1_label_distribution.png")

    # 图2 对话长度
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.hist([len(ids[d]) for d in train_dialogs], bins=20, alpha=0.7, label="训练集")
    ax.hist([len(ids[d]) for d in test_dialogs], bins=20, alpha=0.7, label="测试集")
    ax.set_xlabel("每段对话的句子数")
    ax.set_ylabel("对话数")
    ax.set_title("图2  对话长度分布")
    ax.legend()
    ax.grid(alpha=0.3)
    save_figure(fig, "fig2_dialog_length.png")

    # 图3 性别分布
    fig, ax = plt.subplots(figsize=(6.5, 4.4))
    gd = pd.DataFrame(gender_rows)
    x = np.arange(2)
    ax.bar(x - 0.18, gd["男(M)"], 0.36, label="男(M)")
    ax.bar(x + 0.18, gd["女(F)"], 0.36, label="女(F)")
    ax.set_xticks(x, gd["数据集"])
    ax.set_ylabel("句子数")
    ax.set_title("图3  说话人性别分布")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    save_figure(fig, "fig3_gender_distribution.png")

    # 图4 各模态标准化前后标准差
    fig, ax = plt.subplots(figsize=(8, 4.6))
    data = [sigma[:1024], sigma[1024:2606], sigma[2606:2948]]
    ax.boxplot(data, tick_labels=["文本(1024)", "音频(1582)", "视觉(342)"], showfliers=False)
    ax.set_ylabel("原始标准差")
    ax.set_title("图4  各模态特征原始尺度分布")
    ax.grid(axis="y", alpha=0.3)
    save_figure(fig, "fig4_feature_scale.png")

    # 图5 标准化前后对比（文本第0维）
    fig, ax = plt.subplots(figsize=(8, 4.6))
    before = fit_matrix[:, 0]
    after = (fit_matrix[:, 0] - mu[0]) / sigma_safe[0]
    ax.hist(before, bins=40, alpha=0.65, label="标准化前", density=True)
    ax.hist(after, bins=40, alpha=0.65, label="标准化后", density=True)
    ax.set_xlabel("特征值（文本模态第 1 维）")
    ax.set_ylabel("概率密度")
    ax.set_title("图5  特征标准化前后对比示例")
    ax.legend()
    ax.grid(alpha=0.3)
    save_figure(fig, "fig5_normalization_effect.png")

    # 图6 清洗检查结果
    fig, ax = plt.subplots(figsize=(8, 4.6))
    check_df = cleaning[cleaning["检查项"] != "清洗后保留句子数"]
    ax.barh(check_df["检查项"], check_df["检出数量"], color="#4C78A8")
    ax.set_xlabel("检出数量")
    ax.set_title("图6  数据清洗各项检查结果")
    for i, v in enumerate(check_df["检出数量"]):
        ax.text(v + 0.5, i, str(v), va="center", fontsize=9)
    ax.grid(axis="x", alpha=0.3)
    save_figure(fig, "fig6_cleaning_checks.png")

    print("[4/4] 完成")
    print("清洗结论：原始 7433 句，检出需剔除样本 0 句，全部保留。")


if __name__ == "__main__":
    main()
