# -*- coding: utf-8 -*-
"""
第 4 章 传统视觉基线：颜色直方图 + HOG + LBP + LinearSVC
=========================================================
数据入口（完全对齐 docs/data.ipynb 的产出，不另起一套）：
  data/processed/labels.csv     514 行，grade3 三档，split_random / split_group 两套划分
  data/processed/cache_512/     514 张短边 512 的 jpg（3.2-2 生成，与深度模型共用）
  data/processed/label_config.json  标签映射 + 严禁作为输入的元数据列
  data/processed/splits_*.csv  可追溯划分清单（本脚本以 labels.csv 的 split 列为准）

实验纪律：
  1. 特征只用图像像素；width_px/height_px/latitude/longitude 等元数据严禁入模（捷径特征）
  2. StandardScaler 只在 train 上 fit
  3. C 只在 val 上挑，test 全程只评一次
  4. 主任务标签 grade3 三档；主方案 = split_group，split_random 作为"虚高对照"
  5. class_weight="balanced"（A 占 80%，不用它模型全猜 A 就有 80% 准确率）

运行（任意目录下都可）：
  "D:/anaconda/envs/torch/python.exe" D:/project/scripts/baseline_svm.py
  "D:/anaconda/envs/torch/python.exe" D:/project/scripts/baseline_svm.py --rebuild   # 强制重提特征

产物：
  data/processed/features_baseline.npz        特征缓存（换分类器秒开）
  outputs/tables/baseline_metrics.csv         val/test 指标（含地板线）
  outputs/tables/baseline_preds.csv           test 逐样本预测（badcase 分析）
  outputs/tables/baseline_compare.csv         随机 vs 分组 的 test 对比
  outputs/tables/baseline_metrics.json        结构化结果 + 复现元信息
  outputs/figures/fig4_1_confusion_*.png      test 混淆矩阵
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import cv2
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

warnings.filterwarnings("ignore", category=ConvergenceWarning)
matplotlib.use("Agg")
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

# ----------------------------- 配置（全部固定，写进报告） -----------------------------
ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
CACHE_IMG = PROC / "cache_512"
FEAT_CACHE = PROC / "features_baseline.npz"
OUT_T = ROOT / "outputs" / "tables"
OUT_F = ROOT / "outputs" / "figures"

SEED = 42
IMG_SIZE = 128          # 统一 resize，两种原始分辨率（5712×4284 / 4032×3024）都压到这里
HIST_BINS = 32          # 每通道 32 bin × 3 = 96 维
HOG_CELL = 8            # 128/8 = 16 cells/边 → 15×15 blocks × 4 cells × 9 bin = 8100 维
HOG_BINS = 9
LBP_GRID = 2            # 2×2 网格 × 10 个 uniform bin = 40 维
C_GRID = [0.01, 0.1, 1.0, 10.0]

CLASSES = ["A(理想)", "B(达标)", "C+(不达标)"]
SHORT = {"A(理想)": "A", "B(达标)": "B", "C+(不达标)": "C+"}
SPLIT_COLS = {"random": "split_random", "group": "split_group"}
MAIN_SCHEME = "group"   # 报告正式结果用这个
# -----------------------------------------------------------------------------------


# ----------------------------- 特征 -----------------------------
def load_rgb(stem: str, raw_path: str) -> np.ndarray:
    """优先读 cache_512（与深度模型同源），缺失时回退原图。统一 resize 到 128×128。"""
    p = CACHE_IMG / f"{stem}.jpg"
    if not p.exists():
        p = Path(raw_path)
    if not p.exists():
        raise FileNotFoundError(f"找不到图像: {stem} (缓存={CACHE_IMG / (stem + '.jpg')}, 原图={raw_path})")
    im = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
    return cv2.resize(np.asarray(im), (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)


def color_feature(rgb: np.ndarray) -> np.ndarray:
    """RGB 各通道 32 bin 直方图，L1 归一化 → 96 维"""
    out = []
    for ch in range(3):
        h = np.histogram(rgb[:, :, ch], bins=HIST_BINS, range=(0, 256))[0].astype(np.float32)
        out.append(h / (h.sum() + 1e-6))
    return np.concatenate(out)


def hog_feature(gray: np.ndarray) -> np.ndarray:
    """无符号梯度方向直方图（9 bin, 8×8 cell, 2×2 block L2 归一化）→ 8100 维
    纯 numpy 实现，不依赖 skimage（当前环境没装）。"""
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag, ang = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    b = np.minimum((ang / (180.0 / HOG_BINS)).astype(np.int32), HOG_BINS - 1)

    ny = nx = IMG_SIZE // HOG_CELL
    m = mag[: ny * HOG_CELL, : nx * HOG_CELL].reshape(ny, HOG_CELL, nx, HOG_CELL)
    bb = b[: ny * HOG_CELL, : nx * HOG_CELL].reshape(ny, HOG_CELL, nx, HOG_CELL)
    hist = np.empty((ny, nx, HOG_BINS), np.float32)
    for k in range(HOG_BINS):
        hist[..., k] = np.where(bb == k, m, 0.0).sum(axis=(1, 3))

    blocks = []
    for i in range(ny - 1):
        for j in range(nx - 1):
            v = hist[i : i + 2, j : j + 2].ravel()
            v = v / (np.sqrt((v * v).sum()) + 1e-6)
            blocks.append(v)
    return np.concatenate(blocks).astype(np.float32)


def _lbp_lut() -> np.ndarray:
    """uniform pattern 查表：跳变次数<=2 按 1 的个数归入 0..8，其余归 9"""
    lut = np.zeros(256, np.uint8)
    for v in range(256):
        bits = [(v >> i) & 1 for i in range(8)]
        trans = sum(bits[i] != bits[(i + 1) % 8] for i in range(8))
        lut[v] = sum(bits) if trans <= 2 else 9
    return lut


LBP_LUT = _lbp_lut()
LBP_OFFSETS = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]


def lbp_feature(gray: np.ndarray) -> np.ndarray:
    """uniform LBP 直方图，2×2 空间网格，各格 L1 归一化 → 40 维"""
    c = gray.astype(np.int16)
    code = np.zeros(gray.shape, np.uint8)
    for i, (dy, dx) in enumerate(LBP_OFFSETS):
        nb = np.roll(np.roll(c, dy, axis=0), dx, axis=1)
        code |= (nb >= c).astype(np.uint8) << i
    u = LBP_LUT[code]
    h, w = u.shape
    out = []
    for gi in range(LBP_GRID):
        for gj in range(LBP_GRID):
            cell = u[gi * h // LBP_GRID : (gi + 1) * h // LBP_GRID,
                     gj * w // LBP_GRID : (gj + 1) * w // LBP_GRID].ravel()
            hist = np.bincount(cell, minlength=10)[:10].astype(np.float32)
            out.append(hist / (hist.sum() + 1e-6))
    return np.concatenate(out)


def extract_one(stem: str, raw_path: str) -> np.ndarray:
    rgb = load_rgb(stem, raw_path)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return np.concatenate([color_feature(rgb), hog_feature(gray), lbp_feature(gray)]).astype(np.float32)


def build_features(df: pd.DataFrame, rebuild: bool = False) -> np.ndarray:
    stems = df["stem"].astype(str).tolist()
    if FEAT_CACHE.exists() and not rebuild:
        z = np.load(FEAT_CACHE)
        if z["stems"].astype(str).tolist() == stems:
            print(f"[特征] 命中缓存 {FEAT_CACHE.name}，shape={z['X'].shape}")
            return z["X"]
        print("[特征] 缓存与 labels.csv 的 stem 顺序不一致，重新提取")

    t0 = time.time()
    feats, bad = [], []
    for i, r in enumerate(df.itertuples(index=False), 1):
        try:
            feats.append(extract_one(r.stem, r.path))
        except Exception as e:  # 损坏图记下来，不静默跳过
            bad.append((r.stem, str(e)))
            feats.append(np.zeros(96 + 8100 + 40, np.float32))
        if i % 100 == 0:
            print(f"  {i}/{len(df)} ... {time.time() - t0:.1f}s")
    if bad:
        print(f"[警告] {len(bad)} 张图提取失败，已填 0 向量，请检查: {bad[:3]}")
    X = np.stack(feats)
    np.savez_compressed(FEAT_CACHE, stems=np.array(stems), X=X)
    print(f"[特征] 完成 shape={X.shape}，耗时 {time.time() - t0:.1f}s -> {FEAT_CACHE}")
    return X


# ----------------------------- 评估 -----------------------------
def macro_f1(y_true, y_pred) -> float:
    return f1_score(y_true, y_pred, labels=CLASSES, average="macro", zero_division=0)


def metrics_row(scheme, model, subset, y_true, y_pred) -> dict:
    rep = classification_report(y_true, y_pred, labels=CLASSES,
                                output_dict=True, zero_division=0)
    row = {
        "scheme": scheme, "model": model, "subset": subset,
        "n": len(y_true),
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "macro_f1": round(macro_f1(y_true, y_pred), 4),
    }
    for c in CLASSES:
        row[f"f1_{SHORT[c]}"] = round(rep[c]["f1-score"], 4)
    row["confusion"] = confusion_matrix(y_true, y_pred, labels=CLASSES).tolist()
    return row


def plot_cm(cm, title: str, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(4.4, 3.8))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(CLASSES)))
    ax.set_xticklabels([SHORT[c] for c in CLASSES])
    ax.set_yticks(range(len(CLASSES)))
    ax.set_yticklabels([SHORT[c] for c in CLASSES])
    vmax = cm.max() if cm.size else 1
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > vmax * 0.6 else "black", fontsize=10)
    ax.set_xlabel("预测"); ax.set_ylabel("真实"); ax.set_title(title, fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


def run_scheme(df: pd.DataFrame, X: np.ndarray, scheme: str, col: str,
               rows: list, preds: list) -> dict:
    y = df["grade3"].to_numpy()
    idx = {s: np.where(df[col].to_numpy() == s)[0] for s in ("train", "val", "test")}
    tr, va, te = idx["train"], idx["val"], idx["test"]
    print(f"\n===== 划分 {scheme} ({col}) =====  train/val/test = {len(tr)}/{len(va)}/{len(te)}")
    print("  类分布 test:", dict(df.iloc[te]["grade3"].value_counts()))

    scaler = StandardScaler().fit(X[tr])
    Xtr, Xva, Xte = scaler.transform(X[tr]), scaler.transform(X[va]), scaler.transform(X[te])
    ytr, yva, yte = y[tr], y[va], y[te]

    # 地板线：永远预测 train 多数类
    majority = pd.Series(ytr).value_counts().idxmax()
    maj_val = metrics_row(scheme, "majority", "val", yva, np.full(len(va), majority))
    maj_test = metrics_row(scheme, "majority", "test", yte, np.full(len(te), majority))
    rows.extend([maj_val, maj_test])
    print(f"  地板线(永远猜 {majority}): test Macro-F1 = {maj_test['macro_f1']:.4f}")

    # C 只在 val 上选
    best_c, best_f1 = None, -1.0
    for c in C_GRID:
        clf = LinearSVC(C=c, class_weight="balanced", max_iter=5000, random_state=SEED)
        clf.fit(Xtr, ytr)
        f1 = macro_f1(yva, clf.predict(Xva))
        print(f"  C={c:<5} val Macro-F1 = {f1:.4f}")
        if f1 > best_f1:
            best_c, best_f1 = c, f1
    print(f"  选中 C={best_c}（val Macro-F1={best_f1:.4f}）→ 重训，test 只评一次")

    model = LinearSVC(C=best_c, class_weight="balanced", max_iter=5000, random_state=SEED)
    model.fit(Xtr, ytr)
    svm_test_row = None
    for subset, ids, Xs, ys in (("val", va, Xva, yva), ("test", te, Xte, yte)):
        pred = model.predict(Xs)
        row = metrics_row(scheme, "svm", subset, ys, pred)
        rows.append(row)
        print(f"  SVM {subset:<4} Accuracy={row['accuracy']:.4f}  Macro-F1={row['macro_f1']:.4f}")
        if subset == "test":
            svm_test_row = row
            preds.append(pd.DataFrame({
                "scheme": scheme, "stem": df.iloc[ids]["stem"].to_numpy(),
                "y_true": ys, "y_pred": pred, "correct": ys == pred,
            }))
            cm = np.array(row["confusion"])
            plot_cm(cm, f"图 4-1  SVM test 混淆矩阵（{scheme}）",
                    OUT_F / f"fig4_1_confusion_{scheme}.png")

    return {
        "scheme": scheme, "split_col": col, "n_train": len(tr), "n_val": len(va),
        "n_test": len(te), "best_C": best_c, "val_macro_f1_at_best_C": round(best_f1, 4),
        "majority_class": majority,
        "test_macro_f1_majority": maj_test["macro_f1"],
        "test_macro_f1_svm": svm_test_row["macro_f1"],
        "test_accuracy_svm": svm_test_row["accuracy"],
    }


# ----------------------------- 主流程 -----------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true", help="强制重新提取特征")
    args = ap.parse_args()

    for d in (OUT_T, OUT_F):
        d.mkdir(parents=True, exist_ok=True)

    labels_path = PROC / "labels.csv"
    df = pd.read_csv(labels_path, encoding="utf-8-sig")
    need = {"stem", "path", "grade3", *SPLIT_COLS.values()}
    missing = need - set(df.columns)
    if missing:
        sys.exit(f"[错误] labels.csv 缺列 {missing}；请先跑完 data.ipynb 的 2.3-3 / 3.1 各格")
    if len(df) != 514:
        print(f"[警告] 预期 514 行，实际 {len(df)} 行")

    # 明确声明：元数据绝不进模型
    cfg = json.loads((PROC / "label_config.json").read_text(encoding="utf8"))
    print(f"[数据] {labels_path}  {len(df)} 行 × {len(df.columns)} 列")
    print(f"[数据] 主任务标签 grade3 = {dict(df['grade3'].value_counts())}")
    print(f"[数据] 严禁入模的元数据列 = {cfg['non_feature_cols']}（本脚本只用图像像素）")
    n_cache = len(list(CACHE_IMG.glob("*.jpg"))) if CACHE_IMG.exists() else 0
    print(f"[数据] cache_512 图像数 = {n_cache}（与深度模型共用同一份预处理图）")

    X = build_features(df, rebuild=args.rebuild)
    print(f"[特征] 维度 {X.shape[1]} = 颜色 {HIST_BINS*3} + HOG 8100 + LBP {LBP_GRID*LBP_GRID*10}")

    rows, preds, summary = [], [], []
    for scheme, col in SPLIT_COLS.items():
        summary.append(run_scheme(df, X, scheme, col, rows, preds))

    met = pd.DataFrame(rows)
    met.drop(columns=["confusion"]).to_csv(OUT_T / "baseline_metrics.csv",
                                           index=False, encoding="utf-8-sig")
    pd.concat(preds, ignore_index=True).to_csv(OUT_T / "baseline_preds.csv",
                                               index=False, encoding="utf-8-sig")

    s = pd.DataFrame(summary)
    comp = s[["scheme", "n_train", "n_val", "n_test", "best_C",
              "test_macro_f1_majority", "test_macro_f1_svm", "test_accuracy_svm"]].copy()
    r = comp.set_index("scheme")
    comp.loc[comp["scheme"] == MAIN_SCHEME, "note"] = "主方案（正式结果）"
    comp.loc[comp["scheme"] != MAIN_SCHEME, "note"] = "对照（虚高基线）"
    if {"random", "group"} <= set(r.index):
        delta = r.loc["random", "test_macro_f1_svm"] - r.loc["group", "test_macro_f1_svm"]
        comp["random_minus_group_test_macrof1"] = round(delta, 4)
    comp.to_csv(OUT_T / "baseline_compare.csv", index=False, encoding="utf-8-sig")

    payload = {
        "meta": {
            "seed": SEED, "img_size": IMG_SIZE, "C_grid": C_GRID,
            "feature_dim": int(X.shape[1]),
            "features": "RGB 32bin×3 + HOG(9bin,8×8cell,2×2block) + uniform LBP 2×2grid",
            "label": "grade3 三档", "main_scheme": MAIN_SCHEME,
            "data_entry": "data/processed/labels.csv + cache_512/",
            "discipline": "C 只在 val 选，test 只评一次；元数据不入模；class_weight=balanced",
            "versions": {"cv2": cv2.__version__, "pandas": pd.__version__,
                         "numpy": np.__version__, "matplotlib": matplotlib.__version__,
                         "python": sys.version.split()[0]},
        },
        "summary": summary, "metrics": rows,
    }
    (OUT_T / "baseline_metrics.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf8")

    print("\n" + "=" * 62)
    print("结果速览（test Macro-F1）")
    print(comp.to_string(index=False))
    print("=" * 62)
    print(f"主方案 = {MAIN_SCHEME}（split_group）；random 为虚高对照。")
    print("产物：outputs/tables/baseline_*.csv|json、outputs/figures/fig4_1_confusion_*.png")
    print("把 baseline_metrics.csv / baseline_compare.csv 的数字贴出来，即可写第 4 章 4.1–4.3。")


if __name__ == "__main__":
    main()
