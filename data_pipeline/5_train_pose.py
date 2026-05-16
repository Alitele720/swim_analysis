import os
import shutil
import random
from ultralytics import YOLO


# ===============================
# 1️⃣ 基础路径
# ===============================

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

IMAGES_EDITOR_DIR = os.path.join(PROJECT_ROOT, "data", "frames_edited")
LABELS_EDITOR_DIR = os.path.join(PROJECT_ROOT, "data", "labels_edited")

# YOLO 训练要求 images/labels 同名映射，这里把已编辑样本物理拷到标准布局
DATASET_DIR = os.path.join(PROJECT_ROOT, "data", "dataset_yolo")
DATASET_IMG_DIR = os.path.join(DATASET_DIR, "images")
DATASET_LBL_DIR = os.path.join(DATASET_DIR, "labels")

YAML_PATH = os.path.join(PROJECT_ROOT, "data", "pose_dataset.yaml")

RUNS_DIR = os.path.join(PROJECT_ROOT, "runs")
PROJECT_NAME = "pose_train"

MODEL_OUT_DIR = os.path.join(PROJECT_ROOT, "models")

os.makedirs(MODEL_OUT_DIR, exist_ok=True)


# ===============================
# 2️⃣ 8:2 切分（每次重建保证幂等）
# ===============================

def split_dataset(seed=42, val_ratio=0.2):
    if os.path.exists(DATASET_DIR):
        shutil.rmtree(DATASET_DIR)
    os.makedirs(DATASET_IMG_DIR, exist_ok=True)
    os.makedirs(DATASET_LBL_DIR, exist_ok=True)

    pairs = []
    for img_name in sorted(os.listdir(IMAGES_EDITOR_DIR)):
        if not img_name.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        base, _ = os.path.splitext(img_name)
        lbl_name = base + ".txt"
        if not os.path.exists(os.path.join(LABELS_EDITOR_DIR, lbl_name)):
            continue
        pairs.append((img_name, lbl_name))

    if not pairs:
        raise RuntimeError(
            f"未找到任何已编辑的样本对，请确认 {IMAGES_EDITOR_DIR} 与 {LABELS_EDITOR_DIR}"
        )

    rng = random.Random(seed)
    rng.shuffle(pairs)

    val_count = max(1, int(len(pairs) * val_ratio))
    val_pairs = pairs[:val_count]
    train_pairs = pairs[val_count:]

    def materialize(items, split_name):
        list_file = os.path.join(DATASET_DIR, f"{split_name}.txt")
        with open(list_file, "w", encoding="utf-8") as f:
            for img_name, lbl_name in items:
                shutil.copy(
                    os.path.join(IMAGES_EDITOR_DIR, img_name),
                    os.path.join(DATASET_IMG_DIR, img_name),
                )
                shutil.copy(
                    os.path.join(LABELS_EDITOR_DIR, lbl_name),
                    os.path.join(DATASET_LBL_DIR, lbl_name),
                )
                f.write(f"./images/{img_name}\n")

    materialize(train_pairs, "train")
    materialize(val_pairs, "val")

    print(
        f"✅ 数据集切分完成：train={len(train_pairs)} | val={len(val_pairs)} "
        f"(val_ratio={val_ratio}, seed={seed})"
    )


# ===============================
# 3️⃣ 创建标准 Pose YAML
# ===============================

def create_yaml():
    yaml_content = f"""
path: {DATASET_DIR}
train: train.txt
val: val.txt

kpt_shape: [17, 3]

names:
  0: swimmer
"""

    with open(YAML_PATH, "w", encoding="utf-8") as f:
        f.write(yaml_content)

    print("✅ pose_dataset.yaml 已更新（使用 8:2 切分）")


# ===============================
# 4️⃣ 训练
# ===============================

def train_model():

    split_dataset()
    create_yaml()

    model = YOLO(os.path.join(PROJECT_ROOT, "models", "yolov8n-pose.pt"))

    model.train(
        data=YAML_PATH,
        epochs=100,
        imgsz=640,
        batch=16,
        device=0,
        project=RUNS_DIR,
        name=PROJECT_NAME,
        exist_ok=True,
        pretrained=True,
        val=True
    )

    print("✅ 训练完成")

    # ===============================
    # 5️⃣ 复制 best.pt
    # ===============================

    best_model_path = os.path.join(
        RUNS_DIR,
        PROJECT_NAME,
        "weights",
        "best.pt"
    )

    if os.path.exists(best_model_path):
        target_path = os.path.join(MODEL_OUT_DIR, "swimmer_pose_best.pt")
        shutil.copy(best_model_path, target_path)
        print(f"✅ best.pt 已复制到 {target_path}")
    else:
        print("❌ 未找到 best.pt")


# ===============================
# 主程序
# ===============================

if __name__ == "__main__":
    train_model()