# -*- coding: utf-8 -*-
"""
第 4 章  错误样本墙（error wall）
================================
复用 baseline_svm.py 的产物，不重新划分、不重新选 C、不用 test 调参：
  outputs/tables/baseline_preds.csv    test 逐样本预测
  outputs/tables/baseline_metrics.json 最佳 C
  data/processed/labels.csv            补 width / damage 用于标注
  data/processed/features_baseline.npz 特征缓存（仅用于算决策间隔）
  data/processed/cache_512/{stem}.jpg  配图

决策间隔 margin = 预测类得分 - 真实类得分（LinearSVC 的 OvR decision_function），
越大表示模型"错得越自信"。脚本会断言重算的预测与 baseline_preds.csv 完全一致。

运行：
  "D:/anaconda/envs/torch/python.exe" D:/project/scripts/error_wall.py
  "D:/anaconda/envs/torch/python.exe" D:/project/scripts/error_wall.py --n 16
  "D:/anaconda/envs/torch/python.exe" D:/project/scripts/error_wall.py --all
  "D:/anaconda/envs/torch/python.exe" D:/project/scripts/error_wall.py --scheme random

产物（--scheme random 时文件名加 _random 后缀，不覆盖主方案）：
  outputs/figures/fig4_2_error_wall.png         带总标题（单独查看用）
  outputs/figures/fig4_2_error_wall_notitle.png 无总标题（插报告用，配独立图注）
  outputs/tables/error_wall_list.csv            test 集全部错误样本 + margin + 错误类型
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

matplotlib.use("Agg")
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
CACHE_IMG = PROC / "cache_512"
FEAT_CACHE = PROC / "features_baseline.npz"
OUT_T = ROOT / "outputs" / "tables"
OUT_F = ROOT / "outputs" / "figures"

CLASSES = ["A(理想)", "B(达标)", "C+(不达标)"]
SHORT = {"A(理想)": "A", "B(达标)": "B", "C+(不达标)": "C+"}
RANK = {c: i for i, c in enumerate(CLASSES)}
SEED = 42


def get_margin(preds: pd.DataFrame, labels: pd.DataFrame, scheme: str) -> pd.Series:
    """重训一次只为了拿 decision_function；断言预测与基线完全一致。"""
    meta = json.loads((OUT_T / "baseline_metrics.json").read_text(encoding="utf8"))
    best_c = next(s["best_C"] for s in meta["summary"] if s["scheme"] == scheme)
    split_col = "split_group" if scheme == "group" else "split_random"

    z = np.load(FEAT_CACHE)
    X = z["X"]
    stems = z["stems"].astype(str).tolist()
    if stems != labels["stem"].astype(str).tolist():
        raise ValueError("特征缓存 stem 顺序与 labels.csv 不一致，请先重跑 baseline_svm.py")

    tr = np.where(labels[split_col].to_numpy() == "train")[0]
    te_rows = preds["_row"].to_numpy()
    scaler = StandardScaler().fit(X[tr])
    model = LinearSVC(C=best_c, class_weight="balanced", max_iter=5000,
                      random_state=SEED)
    model.fit(scaler.transform(X[tr]), labels.iloc[tr]["grade3"].to_numpy())

    Xte = scaler.transform(X[te_rows])
    check = model.predict(Xte)
    if not (check == preds["y_pred"].to_numpy()).all():
        raise ValueError("重训预测与 baseline_preds.csv 不一致，请重跑 baseline_svm.py 后再试")

    score = model.decision_function(Xte)
    ci = {c: i for i, c in enumerate(CLASSES)}
    pi = np.array([ci[c] for c in preds["y_pred"]])
    ti = np.array([ci[c] for c in preds["y_true"]])
    return pd.Series(score[np.arange(len(preds)), pi] - score[np.arange(len(preds)), ti],
                     index=preds.index)


def pick_errors(err: pd.DataFrame, n: int) -> pd.DataFrame:
    """跨档错和邻档错各取一半，按 margin 降序（错得最自信的优先）。"""
    if n <= 0 or len(err) <= n:
        return err.sort_values("margin", ascending=False)
    chunks = []
    for sev in ["跨档错", "邻档错"]:
        sub = err[err["错误类型"] == sev].sort_values("margin", ascending=False)
        chunks.append(sub.head(math.ceil(n / 2)))
    got = pd.concat(chunks)
    if len(got) < n:
        rest = err[~err["stem"].isin(got["stem"])].sort_values("margin", ascending=False)
        got = pd.concat([got, rest.head(n - len(got))])
    return got.head(n).sort_values(["错误类型", "margin"], ascending=[True, False])


def draw_wall(sel: pd.DataFrame, out: Path, title: bool) -> None:
    cols = 4
    rows = math.ceil(len(sel) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.3, rows * 2.9))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")

    for ax, (_, r) in zip(axes, sel.iterrows()):
        im = Image.open(CACHE_IMG / f"{r['stem']}.jpg").convert("RGB")
        ax.imshow(im)
        ax.set_aspect("auto")
        color = "#c0392b" if r["错误类型"] == "跨档错" else "#d68910"
        ax.set_title(f"真 {SHORT[r['y_true']]} → 判 {SHORT[r['y_pred']]}",
                     color=color, fontsize=11, fontweight="bold", pad=16)
        note = f"宽 {r['width']:.2f} m"
        if isinstance(r["margin"], (int, float)) and not pd.isna(r["margin"]):
            note += f"  ·  margin {r['margin']:.2f}"
        ax.text(0.5, -0.05, note, transform=ax.transAxes,
                ha="center", fontsize=9, color="#333333")
        ax.axis("off")

    if title:
        fig.suptitle("错误样本墙（主方案，test 集）", fontsize=14, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.95])
    else:
        fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scheme", default="group", choices=["group", "random"])
    ap.add_argument("--n", type=int, default=12, help="墙上放几张，默认 12")
    ap.add_argument("--all", action="store_true", help="放全部错误样本")
    args = ap.parse_args()

    preds = pd.read_csv(OUT_T / "baseline_preds.csv")
    preds = preds[preds["scheme"] == args.scheme].copy()
    labels = pd.read_csv(PROC / "labels.csv", encoding="utf-8-sig")
    labels["_row"] = np.arange(len(labels))
    preds = preds.merge(labels[["stem", "_row", "width", "damage"]], on="stem", how="left")
    if len(preds) != len(preds["stem"].unique()):
        raise ValueError("预测表里有重复 stem")

    preds["margin"] = get_margin(preds, labels, args.scheme)
    preds["错误类型"] = np.where(
        np.abs(preds["y_true"].map(RANK) - preds["y_pred"].map(RANK)) >= 2,
        "跨档错", "邻档错")

    err = preds[~preds["correct"]].copy()
    tag = "" if args.scheme == "group" else f"_{args.scheme}"
    err.to_csv(OUT_T / f"error_wall_list{tag}.csv", index=False, encoding="utf-8-sig")

    print(f"[{args.scheme}] test {len(preds)} 张，错 {len(err)} 张 "
          f"({len(err)/len(preds):.1%})")
    print(err["错误类型"].value_counts().to_string())
    print("错误方向 TOP:")
    print(err.groupby(["y_true", "y_pred"]).size().sort_values(ascending=False).head(8).to_string())

    n = len(err) if args.all else args.n
    sel = pick_errors(err, n)
    draw_wall(sel, OUT_F / f"fig4_2_error_wall{tag}.png", title=True)
    draw_wall(sel, OUT_F / f"fig4_2_error_wall_notitle{tag}.png", title=False)
    print(f"\n已生成 {len(sel)} 张错误样本墙 -> outputs/figures/fig4_2_error_wall*{tag}.png")
    print(f"错误清单 -> outputs/tables/error_wall_list{tag}.csv")


if __name__ == "__main__":
    main()
