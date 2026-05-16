import os


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
LABEL_DIR = os.path.join(PROJECT_ROOT, "data", "labels_auto")

for file in os.listdir(LABEL_DIR):
    path = os.path.join(LABEL_DIR, file)
    if os.path.getsize(path) == 0:
        os.remove(path)
        print("删除空文件:", file)
