# 基于街景图像的无障碍出行可达性评估

用街景图像判断人行道通行等级：先做数据清洗、标注审计和划分，再用颜色/HOG/LBP + LinearSVC 做传统基线，然后用预训练 ResNet18 微调，最后做错误样本分析和扰动鲁棒性测试。

## 数据

图像来自公开数据集 Seoul Sidewalk Accessibility Image Dataset，包含人行道宽度、纵坡、横坡的实地测量值和铺装状况的视觉评级。数据集自带的标注协议在 `data/raw/ground_truth_protocol/docs/ground_truth_protocol.md`，属性表在 `data/raw/summary_attributes.csv`；铺装分级标准出自韩国国土交通部《보도 설치 및 관리 지침》。

`data/processed/labels.csv` 里的 grade3 三档标签和 split_random / split_group 两套划分按标注协议和场景分组整理得到。原始高分辨率图像约 4.3 GB，没有放进仓库；跑代码要用的 512 缓存图已经随仓库提供，在 `data/processed/cache_512/`，所以 clone 下来就能直接复现。

## 跑起来

Python 3.9+，`pip install -r requirements.txt`（实测环境为 `D:/anaconda/envs/torch/python.exe`）。数据和缓存图都在，按顺序跑：

```
python scripts/baseline_svm.py         # 传统基线，产出特征和指标表
python scripts/error_wall.py --n 16    # 错误样本墙
python scripts/baseline_regression.py  # 特征回归对照
python scripts/resnet18_finetune.py    # ResNet18 微调
python scripts/robust.py               # 扰动鲁棒性测试
```

指标写到 `outputs/tables/`，图写到 `outputs/figures/`。换了机器的话，`resnet18_finetune.py` 和 `robust.py` 里的 `ROOT = Path(r"D:/project")` 要改成实际路径；其余脚本用 `__file__` 找根目录，不用改。

## 目录

- `scripts/` 实验脚本：`baseline_svm.py`（颜色/HOG/LBP + LinearSVC 传统基线）、`baseline_regression.py`（特征回归对照）、`resnet18_finetune.py`（ResNet18 微调）、`error_wall.py`（错误样本墙）、`robust.py`（扰动鲁棒性测试）
- `docs/` `data.ipynb`，数据处理、标注审计、划分与增强的过程
- `outputs/tables/` 实验结果表：`baseline_metrics.csv/json`、`baseline_compare.csv`、`baseline_preds.csv`、`baseline_regression_metrics.csv`、`robustness_results.csv`、`error_wall_list.csv`，以及 `tab2_*`、`tab3_*` 开头的数据审计、类别分布、划分统计和增强参数表
- `data/processed/` `labels.csv` 主表和 `label_config.json`、`index.csv`，`splits_group.csv` / `splits_random.csv` 两套划分，`dup_report.json` / `near_dup_pairs.csv` 重复图像检查结果；`cache_512/` 放跑代码要用的 512 缓存图
- `data/raw/` `summary_attributes.csv` 属性表和 `ground_truth_protocol/docs/ground_truth_protocol.md` 标注协议，都是数据集自带的；原始高分辨率图像不在这里
- 根目录 `README.md`、`requirements.txt`、`.gitignore`

## 几点说明

- 特征只用图像像素，width_px、latitude、longitude 这些元数据不入模，避免模型靠捷径。
- StandardScaler 只在 train 上 fit，C 只在 val 上挑，test 只评一次。
- 主方案是 split_group（按场景分组），split_random 只作对照；A 类占八成，所以用了 `class_weight="balanced"`，同时报了"永远猜多数类"的地板线。
- 随机种子固定 42，`baseline_metrics.json` 里记了特征维度、超参和各库版本，方便核对结果。
