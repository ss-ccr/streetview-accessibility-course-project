# -*- coding: utf-8 -*-
"""
Created on Sat Dec  5 21:36:42 2026

@author: lenovo
"""

# -*- coding: utf-8 -*-
"""
传统视觉基线：颜色+HOG+LBP 特征回归（宽度、纵坡、横坡）
"""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import warnings
warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
OUT_T = ROOT / "outputs" / "tables"
OUT_T.mkdir(parents=True, exist_ok=True)

# 1. 读取数据与特征
df = pd.read_csv(PROC / "labels.csv", encoding="utf-8-sig")
z = np.load(PROC / "features_baseline.npz")
X_all = z["X"]
targets = ["width", "running_slope", "cross_slope"]

# 2. 使用主方案（空间分组 split_group）进行数据划分
idx_tr = np.where(df["split_group"] == "train")[0]
idx_te = np.where(df["split_group"] == "test")[0]

X_tr, X_te = X_all[idx_tr], X_all[idx_te]

# 3. 特征标准化（只在训练集 fit）
scaler = StandardScaler().fit(X_tr)
X_tr_scaled = scaler.transform(X_tr)
X_te_scaled = scaler.transform(X_te)

results = []

# 4. 循环跑三个回归目标
for target in targets:
    y_tr = df.iloc[idx_tr][target].to_numpy()
    y_te = df.iloc[idx_te][target].to_numpy()

    # --- 基线：预测训练集均值 ---
    mean_pred = np.full_like(y_te, y_tr.mean())
    results.append({
        "target": target, "model": "Baseline(Mean)",
        "MAE": mean_absolute_error(y_te, mean_pred),
        "RMSE": np.sqrt(mean_squared_error(y_te, mean_pred)),
        "R2": r2_score(y_te, mean_pred)
    })

    # --- 模型 1：Ridge 回归 ---
    ridge = Ridge(alpha=10.0) # 因为特征维度高，alpha设大一点防过拟合
    ridge.fit(X_tr_scaled, y_tr)
    pred_ridge = ridge.predict(X_te_scaled)
    results.append({
        "target": target, "model": "Ridge",
        "MAE": mean_absolute_error(y_te, pred_ridge),
        "RMSE": np.sqrt(mean_squared_error(y_te, pred_ridge)),
        "R2": r2_score(y_te, pred_ridge)
    })

    # --- 模型 2：随机森林 ---
    rf = RandomForestRegressor(n_estimators=100, max_depth=5, random_state=42, n_jobs=-1)
    rf.fit(X_tr_scaled, y_tr)
    pred_rf = rf.predict(X_te_scaled)
    results.append({
        "target": target, "model": "RandomForest",
        "MAE": mean_absolute_error(y_te, pred_rf),
        "RMSE": np.sqrt(mean_squared_error(y_te, pred_rf)),
        "R2": r2_score(y_te, pred_rf)
    })

# 5. 汇总保存
res_df = pd.DataFrame(results).round(4)
res_df.to_csv(OUT_T / "baseline_regression_metrics.csv", index=False, encoding="utf-8-sig")
print(res_df.to_string(index=False))