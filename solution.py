"""IEMOCAP 多模态情感分类：训练 + 本地评估 + 生成 submission.csv。

运行方式（regionCLIP 环境，含 torch）：
    D:/miniconda/envs/regionCLIP/python.exe F:/DataSource/Project/solution.py

约定：
- 只用 train_ids.csv 中的 120 个对话训练；train_label.pkl 中测试对话的标签不参与训练或调参。
- 按“对话”划分验证集（24 个对话），避免同一对话的句子同时进入训练和验证。
- 提交顺序：test_ids.csv 的对话顺序 + 每个对话内句子顺序（IDs.pkl 的顺序）。
- 评估指标：每类 F1 按真实样本占比加权的 Weight-F1。
"""

import os
import pickle
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
OUT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "submission.csv")
NUM_CLASSES = 6
SEED = 42
BATCH_DIALOGS = 16
BATCH_UTTERANCES = 256
MAX_EPOCHS = 80
PATIENCE = 15
FINAL_SEEDS = (42, 2024, 7)
GRU_CFG = dict(dim=256, lr=1e-3, weight_decay=1e-3)
MLP_CFG = dict(hidden=256, dropout=0.5, lr=5e-4, weight_decay=1e-3)


def load_pkl(name):
    with open(os.path.join(DATA_DIR, name), "rb") as f:
        return pickle.load(f)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_features(text, audio, visual, speakers, dialogs):
    """每个句子拼接：文本 1024 + 音频 1582 + 视觉 342 + 性别 one-hot 2 = 2950 维。"""
    feats = {}
    for d in dialogs:
        t = np.asarray(text[d], dtype=np.float32)
        a = np.asarray(audio[d], dtype=np.float32)
        v = np.asarray(visual[d], dtype=np.float32)
        g = np.asarray([[1.0, 0.0] if s == "M" else [0.0, 1.0] for s in speakers[d]], dtype=np.float32)
        feats[d] = np.concatenate([t, a, v, g], axis=1)
    return feats


def collect_flat(feats, labels, dialogs):
    x = np.concatenate([feats[d] for d in dialogs], axis=0)
    y = np.concatenate([np.asarray(labels[d], dtype=np.int64) for d in dialogs], axis=0)
    return x, y


def make_padded(feats, labels, dialogs, mean, std):
    """把若干对话打包成 (B, T, D)，同时返回 padding mask 和展平后的真实标签。"""
    xs = [(feats[d] - mean) / std for d in dialogs]
    lengths = [len(x) for x in xs]
    t_max, dim = max(lengths), xs[0].shape[1]
    x = np.zeros((len(xs), t_max, dim), dtype=np.float32)
    mask = np.ones((len(xs), t_max), dtype=bool)
    y = torch.zeros((len(xs), t_max), dtype=torch.long) if labels is not None else None
    for i, (d, xi) in enumerate(zip(dialogs, xs)):
        x[i, :len(xi)] = xi
        mask[i, :len(xi)] = False
        if labels is not None:
            y[i, :len(xi)] = torch.tensor(np.asarray(labels[d], dtype=np.int64))
    return torch.tensor(x), torch.tensor(mask), y, lengths


def weighted_f1(y_true, y_pred, literal_requirement=False):
    """Weight-F1：每类 F1 按该类真实样本占比加权。

    literal_requirement=True 时按评测图片中显示的分子 2+P+R 计算；
    False（默认）使用标准 F1 = 2PR/(P+R)。
    """
    cm = np.bincount(y_true * NUM_CLASSES + y_pred, minlength=NUM_CLASSES ** 2).reshape(NUM_CLASSES, NUM_CLASSES)
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    p = tp / np.maximum(tp + fp, 1e-12)
    r = tp / np.maximum(tp + fn, 1e-12)
    f1 = (2.0 + p + r) / np.maximum(p + r, 1e-12) if literal_requirement else 2.0 * p * r / np.maximum(p + r, 1e-12)
    w = cm.sum(axis=1) / max(cm.sum(), 1)
    return float(np.sum(w * f1)), f1, p, r


class MLP(nn.Module):
    def __init__(self, in_dim, hidden=256, dropout=0.5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2), nn.LayerNorm(hidden // 2), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden // 2, NUM_CLASSES),
        )

    def forward(self, x):
        return self.net(x)


class DialogGRU(nn.Module):
    """对话级双向 GRU：用上下文逐句预测情感。"""

    def __init__(self, in_dim, dim=256):
        super().__init__()
        self.proj = nn.Linear(in_dim, dim)
        self.enc = nn.GRU(dim, dim // 2, batch_first=True, bidirectional=True)
        self.head = nn.Linear(dim, NUM_CLASSES)

    def forward(self, x, mask):
        h = self.enc(self.proj(x))[0]
        return self.head(h)


def predict_probs_mlp(model, x, mean, std, device):
    model.eval()
    xt = torch.tensor((x - mean) / std, dtype=torch.float32)
    out = []
    with torch.no_grad():
        for i in range(0, len(xt), 2048):
            out.append(torch.softmax(model(xt[i:i + 2048].to(device)), dim=1).cpu().numpy())
    return np.concatenate(out, axis=0)


def predict_probs_gru(model, feats, dialogs, mean, std, device):
    model.eval()
    x, mask, _, lengths = make_padded(feats, None, dialogs, mean, std)
    out = []
    with torch.no_grad():
        for i in range(0, len(x), 16):
            logits = model(x[i:i + 16].to(device), mask[i:i + 16].to(device))
            out.append(torch.softmax(logits, dim=-1).cpu().numpy())
    probs = np.concatenate(out, axis=0)
    # 按对话顺序、对话内句子顺序展平
    return np.concatenate([probs[i, :L] for i, L in enumerate(lengths)], axis=0)


def train_mlp(x_fit, y_fit, x_eval, y_eval, mean, std, seed, epochs, device, validate):
    set_seed(seed)
    cfg = MLP_CFG
    model = MLP(x_fit.shape[1], hidden=cfg["hidden"], dropout=cfg["dropout"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    xt = torch.tensor((x_fit - mean) / std, dtype=torch.float32)
    loader = DataLoader(TensorDataset(xt, torch.tensor(y_fit)), batch_size=BATCH_UTTERANCES, shuffle=True)
    best, best_state, best_ep, bad = -1.0, None, 0, 0
    for ep in range(1, epochs + 1):
        model.train()
        for bx, by in loader:
            opt.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(bx.to(device)), by.to(device))
            loss.backward()
            opt.step()
        sch.step()
        if validate:
            score = weighted_f1(y_eval, predict_probs_mlp(model, x_eval, mean, std, device).argmax(1))[0]
            if score > best + 1e-5:
                best, best_ep, bad = score, ep, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= PATIENCE:
                    break
    if validate:
        model.load_state_dict(best_state)
    return model, best_ep, best


def train_gru(feats, labels, fit_dialogs, eval_dialogs, mean, std, seed, epochs, device, validate):
    set_seed(seed)
    cfg = GRU_CFG
    model = DialogGRU(feats[fit_dialogs[0]].shape[1], dim=cfg["dim"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best, best_state, best_ep, bad = -1.0, None, 0, 0
    for ep in range(1, epochs + 1):
        model.train()
        order = fit_dialogs.copy()
        random.shuffle(order)
        for i in range(0, len(order), BATCH_DIALOGS):
            x, mask, y, _ = make_padded(feats, labels, order[i:i + BATCH_DIALOGS], mean, std)
            x, mask, y = x.to(device), mask.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(x, mask)
            loss = nn.functional.cross_entropy(logits[~mask], y[~mask])
            loss.backward()
            opt.step()
        sch.step()
        if validate:
            ev_x, ev_mask, ev_y, _ = make_padded(feats, labels, eval_dialogs, mean, std)
            with torch.no_grad():
                logits = model(ev_x.to(device), ev_mask.to(device))
                pred = logits.argmax(-1)[~ev_mask.to(device)].cpu().numpy()
            score = weighted_f1(ev_y[~ev_mask].cpu().numpy(), pred)[0]
            if score > best + 1e-5:
                best, best_ep, bad = score, ep, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= PATIENCE:
                    break
    if validate:
        model.load_state_dict(best_state)
    return model, best_ep, best


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    text, audio, visual = load_pkl("text_features.pkl"), load_pkl("audio_features.pkl"), load_pkl("visual_features.pkl")
    ids, labels, speakers = load_pkl("IDs.pkl"), load_pkl("train_label.pkl"), load_pkl("Speakers.pkl")
    train_dialogs = pd.read_csv(os.path.join(DATA_DIR, "train_ids.csv"))["ids"].tolist()
    test_dialogs = pd.read_csv(os.path.join(DATA_DIR, "test_ids.csv"))["ids"].tolist()

    feats = build_features(text, audio, visual, speakers, list(ids.keys()))
    set_seed(SEED)
    shuffled = train_dialogs.copy()
    random.shuffle(shuffled)
    val_dialogs, fit_dialogs = shuffled[:24], shuffled[24:]

    fit_flat, fit_y = collect_flat(feats, labels, fit_dialogs)
    val_flat, val_y = collect_flat(feats, labels, val_dialogs)
    mean, std = fit_flat.mean(axis=0), fit_flat.std(axis=0)
    std[std < 1e-6] = 1.0
    print(f"train: {len(train_dialogs)} dialogs / {sum(len(ids[d]) for d in train_dialogs)} utterances; "
          f"test: {len(test_dialogs)} dialogs / {sum(len(ids[d]) for d in test_dialogs)} utterances")

    # ---- 验证集：比较 MLP / BiGRU / 两者融合 ----
    gru_probs, gru_best_ep = [], []
    for seed in FINAL_SEEDS:
        model, ep, _ = train_gru(feats, labels, fit_dialogs, val_dialogs, mean, std, seed, MAX_EPOCHS, device, True)
        gru_probs.append(predict_probs_gru(model, feats, val_dialogs, mean, std, device))
        gru_best_ep.append(ep)
    mlp_probs, mlp_best_ep = [], []
    for seed in FINAL_SEEDS:
        model, ep, _ = train_mlp(fit_flat, fit_y, val_flat, val_y, mean, std, seed, MAX_EPOCHS, device, True)
        mlp_probs.append(predict_probs_mlp(model, val_flat, mean, std, device))
        mlp_best_ep.append(ep)

    candidates = {
        "BiGRU": np.mean(gru_probs, axis=0),
        "MLP": np.mean(mlp_probs, axis=0),
        "BiGRU+MLP": 0.7 * np.mean(gru_probs, axis=0) + 0.3 * np.mean(mlp_probs, axis=0),
    }
    scores = {name: weighted_f1(val_y, p.argmax(1))[0] for name, p in candidates.items()}
    for name, sc in scores.items():
        print(f"validation Weight-F1 [{name}]: {sc:.4f}")
    print("best epochs: BiGRU", gru_best_ep, "MLP", mlp_best_ep)
    best_name = max(scores, key=scores.get)
    print("selected model:", best_name)

    best_pred = candidates[best_name].argmax(1)
    score, f1, p, r = weighted_f1(val_y, best_pred)
    literal, _, _, _ = weighted_f1(val_y, best_pred, literal_requirement=True)
    print(f"selected validation: standard Weight-F1={score:.4f}, image-literal Weight-F1={literal:.4f}")
    print("  per-class F1:", np.round(f1, 3).tolist(), " P:", np.round(p, 3).tolist(), " R:", np.round(r, 3).tolist())

    # ---- 最终模型：全部 120 个训练对话，固定轮数，多随机种子概率平均 ----
    full_flat, full_y = collect_flat(feats, labels, train_dialogs)
    test_flat, _ = collect_flat(feats, labels, test_dialogs)
    full_mean, full_std = full_flat.mean(axis=0), full_flat.std(axis=0)
    full_std[full_std < 1e-6] = 1.0
    gru_epochs = min(MAX_EPOCHS, max(8, int(np.median(gru_best_ep))))
    mlp_epochs = min(MAX_EPOCHS, max(8, int(np.median(mlp_best_ep))))
    print("final epochs: BiGRU", gru_epochs, "MLP", mlp_epochs)

    final_probs = []
    if best_name in ("BiGRU", "BiGRU+MLP"):
        ps = []
        for seed in FINAL_SEEDS:
            model, _, _ = train_gru(feats, labels, train_dialogs, [], full_mean, full_std, seed, gru_epochs, device, False)
            ps.append(predict_probs_gru(model, feats, test_dialogs, full_mean, full_std, device))
        final_probs.append(("BiGRU", np.mean(ps, axis=0)))
    if best_name in ("MLP", "BiGRU+MLP"):
        ps = []
        for seed in FINAL_SEEDS:
            model, _, _ = train_mlp(full_flat, full_y, full_flat, full_y, full_mean, full_std, seed, mlp_epochs, device, False)
            ps.append(predict_probs_mlp(model, test_flat, full_mean, full_std, device))
        final_probs.append(("MLP", np.mean(ps, axis=0)))

    if best_name == "BiGRU+MLP":
        test_prob = 0.7 * final_probs[0][1] + 0.3 * final_probs[1][1]
    else:
        test_prob = final_probs[0][1]
    test_pred = test_prob.argmax(axis=1).astype(int)

    assert len(test_pred) == sum(len(ids[d]) for d in test_dialogs)
    sub = pd.DataFrame({"test_pred": test_pred})
    sub.to_csv(OUT_PATH, index=False)
    print("submission.csv rows:", len(sub), "label distribution:", np.bincount(test_pred, minlength=NUM_CLASSES).tolist())
    print("saved to:", OUT_PATH)


if __name__ == "__main__":
    main()
