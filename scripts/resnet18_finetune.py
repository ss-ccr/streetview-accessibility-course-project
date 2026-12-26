# -*- coding: utf-8 -*-
"""
第 5 章 深度学习模型：ImageNet 预训练 ResNet18 微调 (分类任务)
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image, ImageOps
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False    # 用来正常显示负号
import seaborn as sns
import time
import copy
from torch.utils.data import WeightedRandomSampler
# 1. 路径与参数配置
ROOT = Path(r"D:/project") # 根据你的实际路径修改
PROC = ROOT / "data" / "processed"
CACHE_IMG = PROC / "cache_512"
OUT_T = ROOT / "outputs" / "tables"
OUT_F = ROOT / "outputs" / "figures"
OUT_T.mkdir(parents=True, exist_ok=True)
OUT_F.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 16
EPOCHS = 50
LR = 1e-4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLASSES = ["A(理想)", "B(达标)", "C+(不达标)"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

# 2. 数据集定义
class SidewalkDataset(Dataset):
    def __init__(self, df, transform=None):
        self.df = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = CACHE_IMG / f"{row['stem']}.jpg"
        # 读图并转为RGB
        img = ImageOps.exif_transpose(Image.open(img_path)).convert("RGB")
        label = CLASS_TO_IDX[row['grade3']]
        
        if self.transform:
            img = self.transform(img)
        return img, label

# 3. 定义变换（输入分辨率提升到 224）
train_tf = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.65, 1.0)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.1, hue=0.02),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

val_test_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# 4. 主训练流程
def main():
    print(f"使用设备: {DEVICE}")
    df = pd.read_csv(PROC / "labels.csv", encoding="utf-8-sig")
    
    # 强制使用主方案：空间分组
    df_train = df[df['split_group'] == 'train']
    df_val = df[df['split_group'] == 'val']
    df_test = df[df['split_group'] == 'test']
    train_labels = [CLASS_TO_IDX[g] for g in df_train['grade3']]
    class_counts = np.bincount(train_labels) # 统计每类的数量
    # 权重 = 1.0 / 该类样本数（越少样本的类，权重越大）
    class_sample_weights = 1.0 / class_counts
# 为每个样本赋予权重
    sample_weights = [class_sample_weights[label] for label in train_labels]

# 构建采样器：每次抽 batch 时，按权重抽，彻底打破不平衡
    sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights), replacement=True)

# 替换原来的 DataLoader，注意这里不能再用 shuffle=True，要用 sampler=sampler
    train_loader = DataLoader(SidewalkDataset(df_train, train_tf), batch_size=BATCH_SIZE, sampler=sampler)
    val_loader = DataLoader(SidewalkDataset(df_val, val_test_tf), batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(SidewalkDataset(df_test, val_test_tf), batch_size=BATCH_SIZE, shuffle=False)

    # 5. 模型加载
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    # 冻结骨干网络前几层
    for param in model.parameters():
        param.requires_grad = False
    # 替换全连接层（解冻此层）
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, 3)
    for param in model.layer4.parameters():
        param.requires_grad = True
    model = model.to(DEVICE)

    # 6. 损失函数（带权重，克制极端不平衡）
    # 权重计算：总样本数 / (类别数 * 各类样本数)
    # A:412, B:82, C+:20 => 权重大约为 [0.4, 2.0, 8.5]
    class_weights = torch.tensor([1.0, 3.0, 8.0]).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)

    best_val_f1 = 0.0
    best_model_wts = copy.deepcopy(model.state_dict())

    # 7. 训练循环
    print("\n开始训练...")
    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * inputs.size(0)

        # 验证集评估
        model.eval()
        val_preds, val_trues = [], []
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)
                val_preds.extend(preds.cpu().numpy())
                val_trues.extend(labels.cpu().numpy())

        val_f1 = f1_score(val_trues, val_preds, average='macro', zero_division=0)
        val_acc = accuracy_score(val_trues, val_preds)
        
        print(f"Epoch {epoch+1}/{EPOCHS} | Loss: {running_loss/len(df_train):.4f} | Val Acc: {val_acc:.4f} | Val Macro-F1: {val_f1:.4f}")

        # 保存最佳模型
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_model_wts = copy.deepcopy(model.state_dict())
            print(f"  -> 发现新高 Macro-F1，保存模型")

    # 8. 测试集最终评估
    print("\n加载最佳模型在测试集上进行最终评估...")
    model.load_state_dict(best_model_wts)
    model.eval()
    test_preds, test_trues = [], []
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            test_preds.extend(preds.cpu().numpy())
            test_trues.extend(labels.cpu().numpy())

    test_f1 = f1_score(test_trues, test_preds, average='macro', zero_division=0)
    test_acc = accuracy_score(test_trues, test_preds)
    print(f"\n===== 最终测试集结果 =====")
    print(f"Accuracy:  {test_acc:.4f}")
    print(f"Macro-F1:  {test_f1:.4f}")
    print("\n逐类报告:")
    print(classification_report(test_trues, test_preds, target_names=["A", "B", "C+"], zero_division=0))

    # 9. 画混淆矩阵并保存
    cm = confusion_matrix(test_trues, test_preds)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['A', 'B', 'C+'], yticklabels=['A', 'B', 'C+'])
    plt.xlabel('预测')
    plt.ylabel('真实')
    plt.title('图 5-1 ResNet18 微调模型 test 混淆矩阵 (group)')
    plt.tight_layout()
    plt.savefig(OUT_F / "fig5_1_confusion_cnn.png", dpi=150)
    print(f"混淆矩阵已保存至 {OUT_F / 'fig5_1_confusion_cnn.png'}")
    torch.save(model.state_dict(), ROOT / "best_resnet18.pth")
    print("模型权重已成功保存！")
# 在 main() 函数的最后，加上这一句保存模型

if __name__ == '__main__':
    main()
    