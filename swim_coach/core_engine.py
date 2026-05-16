import os
import sys

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(ROOT_DIR)

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import cv2
import numpy as np
from ultralytics import YOLO
from swim_coach.preprocess import preprocess_frame


class PoseEngine:
    def __init__(self):
        print("正在加载 YOLOv8-pose 模型...")
        MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "swimmer_pose_best.pt")

        if os.path.exists(MODEL_PATH):
            print("加载自训练模型...")
            self.model = YOLO(MODEL_PATH)
        else:
            print("未找到自训练模型，加载官方模型...")
            self.model = YOLO(os.path.join(PROJECT_ROOT, "models", "yolov8n-pose.pt"))

    @staticmethod
    def calculate_angle(a, b, c):
        """计算三点夹角"""
        a, b, c = np.array(a), np.array(b), np.array(c)
        radians = np.arctan2(c[1] - b[1], c[0] - b[0]) - np.arctan2(a[1] - b[1], a[0] - b[0])
        angle = np.abs(radians * 180.0 / np.pi)
        return 360 - angle if angle > 180.0 else angle

    @staticmethod
    def enhance_frame(frame):
        """CLAHE 图像增强"""
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        cl = clahe.apply(l)
        limg = cv2.merge((cl, a, b))
        return cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)

    def process_video(self, video_path, enable_enhance=False, frame_skip=1):
        """
        核心视频生成器：负责读取、增强、推理，动态输出最优的手臂数据和游进速度
        """
        cap = cv2.VideoCapture(video_path, cv2.CAP_ANY)

        if not cap.isOpened() and sys.platform == "win32" and os.path.exists(video_path):
            try:
                import ctypes
                buf = ctypes.create_unicode_buffer(260)
                if ctypes.windll.kernel32.GetShortPathNameW(video_path, buf, 260) > 0:
                    cap = cv2.VideoCapture(buf.value, cv2.CAP_ANY)
            except Exception:
                pass

        if not cap.isOpened():
            raise FileNotFoundError(f"无法打开视频: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # 第一次 yield 返回视频基础信息
        yield cap, fps, w, h

        frame_count = 0

        # === 新增：速度追踪所需的状态变量 ===
        prev_hip_x = None
        prev_speed = None

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret: break
            frame_count += 1

            if frame_count % frame_skip != 0:
                continue

            # 1. 图像增强/预处理
            input_frame = preprocess_frame(frame, training=False)

            # 2. YOLO 推理
            results = self.model(input_frame, verbose=False)
            annotated_frame = results[0].plot()

            best_arm = None
            pixel_speed = None  # 本帧速度初始化为空

            if results[0].keypoints is not None and len(results[0].keypoints.data) > 0:
                kp = results[0].keypoints.data[0].cpu().numpy()

                # --- A. 动态左右臂识别逻辑 (原有逻辑) ---
                left_conf = kp[5][2] * kp[7][2] * kp[9][2]
                right_conf = kp[6][2] * kp[8][2] * kp[10][2]

                if max(left_conf, right_conf) > 0.5:
                    if right_conf >= left_conf:
                        best_arm = {'side': 'Right', 'sh': kp[6][:2], 'el': kp[8][:2], 'wr': kp[10][:2],
                                    'wr_y': kp[10][1]}
                    else:
                        best_arm = {'side': 'Left', 'sh': kp[5][:2], 'el': kp[7][:2], 'wr': kp[9][:2], 'wr_y': kp[9][1]}

                # --- B. 速度计算逻辑 (新增功能) ---
                l_hip = kp[11]  # 左髋
                r_hip = kp[12]  # 右髋

                if l_hip[2] > 0.5 and r_hip[2] > 0.5:
                    # 获取骨盆中心点X坐标
                    center_x = (l_hip[0] + r_hip[0]) / 2.0

                    if prev_hip_x is not None:
                        # 计算绝对像素位移
                        delta_x = abs(center_x - prev_hip_x)
                        # 计算经过的时间 (防止除以0)
                        time_interval = frame_skip / fps if fps > 0 else 1.0 / 30.0

                        current_speed = delta_x / time_interval

                        # 一阶低通滤波平滑瞬时速度，防止轻微抖动造成画面数值乱跳
                        if prev_speed is not None:
                            pixel_speed = 0.3 * current_speed + 0.7 * prev_speed
                        else:
                            pixel_speed = current_speed
                        prev_speed = pixel_speed

                        # 在画面左上角打印实时速度
                        cv2.putText(annotated_frame, f"Speed: {int(pixel_speed)} px/s",
                                    (30, 120), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 165, 255), 3)  # 橙色字体

                    prev_hip_x = center_x

            # 每次循环产出: 当前帧数, 标注图, 手臂数据, 速度数据 (新增)
            yield frame_count, annotated_frame, best_arm, pixel_speed

        cap.release()