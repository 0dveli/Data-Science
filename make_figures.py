"""根据 data_pipeline.py 产出的统计表绘制论文配图。

运行（必须用 PTSearch 环境，regionCLIP 的 matplotlib 与 numpy 2.x ABI 不兼容）：
    D:/miniconda/envs/PTSearch/python.exe F:/DataSource/Project/make_figures.py

输入：outputs/tables/*.csv
输出：outputs/figures/*.png
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
TABLES = os.path.join(BASE, "outputs", "tables")
FIGURES = os.path.join(BASE, "outputs", "figures")
os.makedirs(FIGURES, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "KaiTi", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 140
plt.rcParams["savefig.dpi"] = 200

LABELS = ["0", "1", "2", "3", "4", "5"]


def read(name):
    return pd.read_csv(os.path.join(TABLES, name))


def save(fig, name):
    path = os.path.join(FIGURES, name)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("  figure ->", path)


def main():
    overview = read("01_data_overview.csv")
    label_df = read("03_label_distribution.csv")
    cleaning = read("04_cleaning_report.csv")
    gender = read("05_gender_distribution.csv")
    norm = read("06_normalization_stats.csv")

    # 图1 类别分布
    fig, ax = plt.subplots(figsize=(8, 4.6))
    x = range(6)
    w = 0.36
    ax.bar([i - w / 2 for i in x], label_df["训练集数量"], w, label="训练集", color="#4C78A8")
    ax.bar([i + w / 2 for i in x], label_df["测试集数量"], w, label="测试集", color="#F58518")
    ax.set_xticks(list(x), LABELS)
    ax.set_xlabel("类别编码")
    ax.set_ylabel("句子数")
    ax.set_title("图1  训练集与测试集类别分布")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    save(fig, "fig1_label_distribution.png")

    # 图2 对话长度
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.bar(["训练集", "测试集", "全部"],
           overview["平均对话长度"][:3], color=["#4C78A8", "#F58518", "#54A24B"])
    ax.set_ylabel("平均每段对话句子数")
    ax.set_title("图2  对话平均长度对比")
    ax.grid(axis="y", alpha=0.3)
    for i, v in enumerate(overview["平均对话长度"][:3]):
        ax.text(i, v + 0.5, f"{v:.1f}", ha="center", fontsize=10)
    save(fig, "fig2_dialog_length.png")

    # 图3 性别分布
    fig, ax = plt.subplots(figsize=(6.5, 4.4))
    x = range(2)
    ax.bar([i - 0.18 for i in x], gender["男(M)"], 0.36, label="男(M)", color="#4C78A8")
    ax.bar([i + 0.18 for i in x], gender["女(F)"], 0.36, label="女(F)", color="#E45756")
    ax.set_xticks(list(x), gender["数据集"])
    ax.set_ylabel("句子数")
    ax.set_title("图3  说话人性别分布")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    save(fig, "fig3_gender_distribution.png")

    # 图4 模态原始尺度
    fig, ax = plt.subplots(figsize=(8, 4.6))
    data = [norm["标准化前标准差"][:1024],
            norm["标准化前标准差"][1024:2606],
            norm["标准化前标准差"][2606:2948]]
    ax.boxplot(data, tick_labels=["文本(1024)", "音频(1582)", "视觉(342)"], showfliers=False)
    ax.set_ylabel("原始标准差")
    ax.set_title("图4  各模态特征原始尺度分布")
    ax.grid(axis="y", alpha=0.3)
    save(fig, "fig4_feature_scale.png")

    # 图5 标准化前后均值对比
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.boxplot([norm["标准化前均值"][:1024], norm["标准化后均值"][:1024]],
               tick_labels=["标准化前", "标准化后"], showfliers=False)
    ax.set_ylabel("文本模态各维度均值")
    ax.set_title("图5  文本特征标准化前后均值对比")
    ax.grid(axis="y", alpha=0.3)
    save(fig, "fig5_normalization_effect.png")

    # 图6 清洗检查
    fig, ax = plt.subplots(figsize=(8, 4.6))
    chk = cleaning[cleaning["检查项"] != "清洗后保留句子数"]
    ax.barh(chk["检查项"], chk["检出数量"], color="#4C78A8")
    ax.set_xlabel("检出数量")
    ax.set_title("图6  数据清洗各项检查结果")
    for i, v in enumerate(chk["检出数量"]):
        ax.text(v + 0.5, i, str(v), va="center", fontsize=9)
    ax.grid(axis="x", alpha=0.3)
    save(fig, "fig6_cleaning_checks.png")

    print("完成，共 6 张图。")


if __name__ == "__main__":
    main()
