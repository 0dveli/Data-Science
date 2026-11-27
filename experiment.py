"""严谨实验体系：对话级 5 折交叉验证 × 3 次重复，含基线对比、模态消融、
显著性检验与混淆矩阵，输出可直接写入论文的统计结果。

运行：
    D:/miniconda/envs/regionCLIP/python.exe F:/DataSource/Project/experiment.py

方法学约定（保证严谨、无数据泄漏）：
- 划分以“对话”为单位，同一对话的句子不会同时出现在训练集和验证集。
- 标准化均值/方差只用当前折的训练集拟合，再作用到验证集。
- 每个配置在 15 个划分上独立训练与评估，报告均值±标准差。
- 模型间比较用配对 t 检验（同一批划分上配对）。
- 测试集标签全程不参与训练、调参或阈值选择。
"""

import json
import os
import random
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from solution import (NUM_CLASSES, BATCH_DIALOGS, BATCH_UTTERANCES,
                      DialogGRU, MLP, build_features, collect_flat,
                      make_padded, predict_probs_gru, predict_probs_mlp,
                      weighted_f1)

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data")
OUT = os.path.join(BASE, "outputs")
TABLES = os.path.join(OUT, "tables")
os.makedirs(TABLES, exist_ok=True)

N_SPLITS = 5
N_REPEATS = 3
MAX_EPOCHS = 40
PATIENCE = 8
SEED_BASE = 2026

MODALITY_SLICES = {
    "full":        (0, 2950),
    "no_gender":   (0, 2948),
    "text_only":   (0, 1024),
    "audio_only":  (1024, 2606),
    "visual_only": (2606, 2948),
}

CONFIGS = [
    ("BiGRU-full", "gru", "full"),
    ("BiGRU-no_gender", "gru", "no_gender"),
    ("BiGRU-text_only", "gru", "text_only"),
    ("BiGRU-audio_only", "gru", "audio_only"),
    ("BiGRU-visual_only", "gru", "visual_only"),
    ("MLP-full", "mlp", "full"),
]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_gru_model(feats, labels, fit, val, mean, std, seed, epochs, device):
    set_seed(seed)
    model = DialogGRU(feats[fit[0]].shape[1], dim=256).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best, best_state, bad, best_ep = -1.0, None, 0, 0

    xv, xm, xy, _ = make_padded(feats, labels, val, mean, std)
    xy_flat = xy[~xm].numpy()
    xv, xm = xv.to(device), xm.to(device)

    for ep in range(1, epochs + 1):
        model.train()
        order = fit.copy()
        random.shuffle(order)
        for i in range(0, len(order), BATCH_DIALOGS):
            x, m, y, _ = make_padded(feats, labels, order[i:i + BATCH_DIALOGS], mean, std)
            x, m, y = x.to(device), m.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(x, m)[~m], y[~m])
            loss.backward()
            opt.step()
        sch.step()
        model.eval()
        with torch.no_grad():
            pred = model(xv, xm).argmax(-1)[~xm].cpu().numpy()
        score = weighted_f1(xy_flat, pred)[0]
        if score > best + 1e-5:
            best, best_ep, bad = score, ep, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    model.load_state_dict(best_state)
    return predict_probs_gru(model, feats, val, mean, std, device), best_ep


def train_mlp_model(x_fit, y_fit, x_val, y_val, mean, std, seed, epochs, device):
    set_seed(seed)
    model = MLP(x_fit.shape[1], hidden=256, dropout=0.5).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    xt = torch.tensor((x_fit - mean) / std, dtype=torch.float32)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(xt, torch.tensor(y_fit)),
        batch_size=BATCH_UTTERANCES, shuffle=True)
    best, best_state, bad, best_ep = -1.0, None, 0, 0
    for ep in range(1, epochs + 1):
        model.train()
        for bx, by in loader:
            opt.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(bx.to(device)), by.to(device))
            loss.backward()
            opt.step()
        sch.step()
        pred = predict_probs_mlp(model, x_val, mean, std, device).argmax(1)
        score = weighted_f1(y_val, pred)[0]
        if score > best + 1e-5:
            best, best_ep, bad = score, ep, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    model.load_state_dict(best_state)
    return predict_probs_mlp(model, x_val, mean, std, device), best_ep


def make_splits(dialogs, n_splits, n_repeats, seed_base):
    splits = []
    for repeat in range(n_repeats):
        rng = random.Random(seed_base + repeat * 1000)
        shuffled = dialogs.copy()
        rng.shuffle(shuffled)
        fold_size = len(shuffled) // n_splits
        for fold in range(n_splits):
            val = shuffled[fold * fold_size:(fold + 1) * fold_size]
            fit = [d for d in shuffled if d not in val]
            splits.append({"repeat": repeat, "fold": fold, "fit": fit, "val": val})
    return splits


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    text, audio, visual = (None, None, None)
    import pickle
    def load(name):
        with open(os.path.join(DATA, name), "rb") as f:
            return pickle.load(f)
    text, audio, visual = load("text_features.pkl"), load("audio_features.pkl"), load("visual_features.pkl")
    ids, labels, speakers = load("IDs.pkl"), load("train_label.pkl"), load("Speakers.pkl")
    train_dialogs = pd.read_csv(os.path.join(DATA, "train_ids.csv"))["ids"].tolist()

    feats_full = build_features(text, audio, visual, speakers, train_dialogs)
    splits = make_splits(train_dialogs, N_SPLITS, N_REPEATS, SEED_BASE)
    print(f"splits: {len(splits)} ({N_SPLITS}-fold x {N_REPEATS} repeats)")

    # 各配置的每折分数与预测
    results = {name: [] for name, _, _ in CONFIGS}
    results["majority"] = []
    results["random_prior"] = []
    epoch_records = []
    all_true, all_pred, all_split = [], [], []

    for si, sp in enumerate(splits):
        fit, val = sp["fit"], sp["val"]
        y_val = np.concatenate([np.asarray(labels[d], dtype=np.int64) for d in val])
        y_fit = np.concatenate([np.asarray(labels[d], dtype=np.int64) for d in fit])

        # 基线：多数类 / 按训练集先验随机
        maj = int(np.bincount(y_fit, minlength=NUM_CLASSES).argmax())
        maj_pred = np.full_like(y_val, maj)
        results["majority"].append(weighted_f1(y_val, maj_pred)[0])
        rng = np.random.RandomState(SEED_BASE + si)
        prior = np.bincount(y_fit, minlength=NUM_CLASSES).astype(float)
        prior /= prior.sum()
        rand_pred = rng.choice(NUM_CLASSES, size=len(y_val), p=prior)
        results["random_prior"].append(weighted_f1(y_val, rand_pred)[0])

        for name, kind, modality in CONFIGS:
            lo, hi = MODALITY_SLICES[modality]
            feats = {d: v[:, lo:hi] for d, v in feats_full.items()}
            fit_flat = np.concatenate([feats[d] for d in fit], axis=0)
            mean, std = fit_flat.mean(axis=0), fit_flat.std(axis=0)
            std[std < 1e-6] = 1.0
            seed = SEED_BASE + si * 7
            if kind == "gru":
                probs, ep = train_gru_model(feats, labels, fit, val, mean, std, seed, MAX_EPOCHS, device)
            else:
                val_flat = np.concatenate([feats[d] for d in val], axis=0)
                probs, ep = train_mlp_model(fit_flat, y_fit, val_flat, y_val, mean, std, seed, MAX_EPOCHS, device)
            pred = probs.argmax(1)
            score = weighted_f1(y_val, pred)[0]
            results[name].append(score)
            epoch_records.append({"配置": name, "repeat": sp["repeat"], "fold": sp["fold"], "best_epoch": ep})
            if name == "BiGRU-full":
                all_true.extend(y_val.tolist())
                all_pred.extend(pred.tolist())
                all_split.extend([f"r{sp['repeat']}f{sp['fold']}"] * len(y_val))
        print(f"  split {si + 1}/{len(splits)} done", flush=True)

    # 汇总表：均值±标准差、95% 置信区间
    summary_rows = []
    for name, scores in results.items():
        arr = np.asarray(scores)
        ci = stats.t.interval(0.95, len(arr) - 1, loc=arr.mean(),
                              scale=stats.sem(arr)) if len(arr) > 1 else (np.nan, np.nan)
        summary_rows.append({
            "配置": name,
            "均值": round(float(arr.mean()), 4),
            "标准差": round(float(arr.std(ddof=1)), 4),
            "最小值": round(float(arr.min()), 4),
            "最大值": round(float(arr.max()), 4),
            "95%CI下界": round(float(ci[0]), 4),
            "95%CI上界": round(float(ci[1]), 4),
        })
    summary = pd.DataFrame(summary_rows).sort_values("均值", ascending=False)
    summary.to_csv(os.path.join(TABLES, "07_model_comparison.csv"), index=False, encoding="utf-8-sig")
    print("\n模型对比：")
    print(summary.to_string(index=False))

    # 配对 t 检验：BiGRU-full vs 其他
    sig_rows = []
    base = np.asarray(results["BiGRU-full"])
    for name, scores in results.items():
        if name == "BiGRU-full":
            continue
        other = np.asarray(scores)
        t, p = stats.ttest_rel(base, other)
        sig_rows.append({
            "对比": f"BiGRU-full vs {name}",
            "均值差": round(float(base.mean() - other.mean()), 4),
            "t统计量": round(float(t), 4),
            "p值": round(float(p), 6),
            "显著性(p<0.05)": "是" if p < 0.05 else "否",
        })
    sig = pd.DataFrame(sig_rows)
    sig.to_csv(os.path.join(TABLES, "08_significance_tests.csv"), index=False, encoding="utf-8-sig")
    print("\n显著性检验：")
    print(sig.to_string(index=False))

    # 混淆矩阵（BiGRU-full 在全部划分上的汇总）
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=int)
    for t, p in zip(all_true, all_pred):
        cm[t, p] += 1
    cm_df = pd.DataFrame(cm, index=[f"真实{c}" for c in range(NUM_CLASSES)],
                         columns=[f"预测{c}" for c in range(NUM_CLASSES)])
    cm_df.to_csv(os.path.join(TABLES, "09_confusion_matrix.csv"), encoding="utf-8-sig")

    score, f1, prec, rec = weighted_f1(np.asarray(all_true), np.asarray(all_pred))
    literal_score = weighted_f1(np.asarray(all_true), np.asarray(all_pred), literal_requirement=True)[0]
    per_class = pd.DataFrame({
        "类别": range(NUM_CLASSES),
        "精确率": np.round(prec, 4),
        "召回率": np.round(rec, 4),
        "F1": np.round(f1, 4),
        "支持数": cm.sum(axis=1),
    })
    per_class.to_csv(os.path.join(TABLES, "10_per_class_metrics.csv"), index=False, encoding="utf-8-sig")
    print(f"\n汇总混淆矩阵 Weight-F1: {score:.4f} (图片口径 {literal_score:.4f})")
    print(per_class.to_string(index=False))

    pd.DataFrame(epoch_records).to_csv(os.path.join(TABLES, "11_best_epochs.csv"), index=False, encoding="utf-8-sig")

    # 保存 JSON 便于论文写作直接引用
    payload = {
        "n_splits": N_SPLITS, "n_repeats": N_REPEATS, "total_evaluations": len(splits),
        "summary": summary.to_dict("records"),
        "significance": sig.to_dict("records"),
        "confusion_matrix": cm.tolist(),
        "pooled_weight_f1": round(float(score), 4),
        "pooled_weight_f1_literal": round(float(literal_score), 4),
        "per_class": per_class.to_dict("records"),
    }
    with open(os.path.join(TABLES, "experiment_results.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print("\n结果已写入 outputs/tables/")


if __name__ == "__main__":
    main()
