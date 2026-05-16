# 游泳分析系统 (Swim Analysis)

基于 YOLOv8-pose 的游泳姿态识别与教练评估系统。包含：
- 实时高肘检测、划频与游进速度估计
- 与专业动作的 DTW 比对评分
- 完整的「抽帧 → 自动标注 → 手工编辑 → 8:2 切分 → 训练」数据流水线

## 目录结构

```
analysis/
├── swim_coach/             # 应用层：业务入口与姿态引擎
│   ├── preprocess.py
│   ├── core_engine.py
│   └── swim_main.py
├── data_pipeline/          # 数据集制作 + 训练（按 1→5 顺序运行）
│   ├── 1_extract.py
│   ├── 2_pose_auto_detect.py
│   ├── 3_clear.py
│   ├── 4_pose_editor_pro.py
│   └── 5_train_pose.py
├── data/                   # 数据（gitignore）：视频、帧、标注
├── models/                 # 权重统一存放（gitignore）
├── samples/                # 测试视频（gitignore）
├── runs/                   # 训练输出（gitignore）
└── archive/                # 历史/遗留产物（gitignore）
```

## 快速开始

```bash
pip install -r requirements.txt

# 运行应用
cd swim_coach
python swim_main.py
```

进入交互菜单后选择：
1. 视觉动作反馈（实时高肘检测 + 像素速度显示）
2. 划频与速度分析（双子图报告：手腕轨迹峰值 + 髋部速度曲线）
3. 专业动作对比（DTW 评分，需要同时提供选手视频和参考视频）

## 训练流水线

把视频放到 `data/videos/`，然后依次运行：

```bash
cd data_pipeline
python 1_extract.py            # 抽帧 → data/frames_raw/
python 2_pose_auto_detect.py   # YOLO 自动标注 → data/labels_auto/
python 3_clear.py              # 清理空标签
python 4_pose_editor_pro.py    # 手工编辑（GUI），按 S 保存，A/D 翻页
python 5_train_pose.py         # 8:2 切分 + 训练，best.pt 自动复制到 models/
```

训练完成后 `models/swimmer_pose_best.pt` 会被 `swim_coach/core_engine.py` 优先加载；如果不存在则回退到 `models/yolov8n-pose.pt`。

## 依赖

见 [requirements.txt](requirements.txt)。注：`ultralytics` 会自动拉取 PyTorch；如需 GPU 训练请按官方文档单独安装匹配 CUDA 版本的 torch。
