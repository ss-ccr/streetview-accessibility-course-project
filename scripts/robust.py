# -*- coding: utf-8 -*-
"""
第 6 章：图像扰动鲁棒性测试
"""
import torch
import pandas as pd
from PIL import Image, ImageOps, ImageFilter
import torchvision.transforms as T
import numpy as np
from pathlib import Path
from torchvision import models
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score, accuracy_score
import random

ROOT = Path(r"D:/project")
PROC = ROOT / "data" / "processed"
CACHE_IMG = PROC / "cache_512"

df_test = pd.read_csv(PROC / "labels.csv", encoding="utf-8-sig")
df_test = df_test[df_test['split_group'] == 'test'].reset_index(drop=True)
CLASSES = ["A(理想)", "B(达标)", "C+(不达标)"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

# 基础变换
base_tf = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# 1. 加载 ResNet18
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, 3)
# 注意：这里需要加载你上次跑出来保存的模型权重！
# model.load_state_dict(torch.load("你的最优模型权重.pth", map_location=device))
model.load_state_dict(torch.load(ROOT / "best_resnet18.pth", map_location=device))
model.eval().to(device)

def apply_perturbation(img, p_type, level):
    """图像扰动函数"""
    if p_type == "brightness":
        factor = 0.7 if level == "light" else 0.4
        return T.functional.adjust_brightness(img, factor)
    if p_type == "contrast":
        factor = 0.7 if level == "light" else 0.4
        return T.functional.adjust_contrast(img, factor)
    if p_type == "blur":
        radius = 3 if level == "light" else 7
        return img.filter(ImageFilter.GaussianBlur(radius=radius))
    if p_type == "noise":
        arr = np.array(img).astype(np.float32)
        sigma = 10 if level == "light" else 30
        noise = np.random.normal(0, sigma, arr.shape)
        arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
        return Image.fromarray(arr)
    if p_type == "occlusion":
        arr = np.array(img)
        h, w = arr.shape[:2]
        area = 0.1 if level == "light" else 0.3
        size = int(np.sqrt(area * h * w))
        x1, y1 = random.randint(0, w - size), random.randint(0, h - size)
        arr[y1:y1+size, x1:x1+size] = 0 # 黑块遮挡
        return Image.fromarray(arr)
    return img

def eval_model(loader):
    preds, trues = [], []
    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(device)
            outputs = model(imgs)
            _, p = torch.max(outputs, 1)
            preds.extend(p.cpu().numpy())
            trues.extend(labels.numpy())
    return f1_score(trues, preds, average='macro', zero_division=0), accuracy_score(trues, preds)

# 2. 循环测试
perturbations = ["brightness", "contrast", "blur", "noise", "occlusion"]
levels = ["light", "heavy"]
results = []

for p in perturbations:
    for l in levels:
        imgs_tensor = []
        labels = []
        for _, row in df_test.iterrows():
            img = Image.open(CACHE_IMG / f"{row['stem']}.jpg").convert("RGB")
            img = apply_perturbation(img, p, l)
            imgs_tensor.append(base_tf(img))
            labels.append(CLASS_TO_IDX[row['grade3']])
        
        # 手工构建 dataloader
        dummy_ds = torch.utils.data.TensorDataset(torch.stack(imgs_tensor), torch.tensor(labels))
        loader = torch.utils.data.DataLoader(dummy_ds, batch_size=16)
        
        f1, acc = eval_model(loader)
        print(f"扰动: {p:<10} | 强度: {l:<5} | Macro-F1: {f1:.4f} | Accuracy: {acc:.4f}")
        results.append({"type": p, "level": l, "f1": round(f1, 4), "acc": round(acc, 4)})

pd.DataFrame(results).to_csv(ROOT / "outputs/tables/robustness_results.csv", index=False)