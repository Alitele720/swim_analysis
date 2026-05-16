import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from fastdtw import fastdtw
from scipy.spatial.distance import euclidean
from core_engine import PoseEngine


class SwimCoachAI:
    def __init__(self):
        self.engine = PoseEngine()

    # ================= 业务模块 1: 实时反馈 =================
    def analyze_pose(self, video_path, output_path='out_visual.mp4', enable_enhance=False):
        stream = self.engine.process_video(video_path, enable_enhance)
        cap, fps, w, h = next(stream)
        out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))

        print("\n▶ 正在分析姿态... (在视频窗口按 'Q' 键可随时中止并返回菜单)")

        # === 重点修改：增加了 pixel_speed 变量解包 ===
        for frame_count, annotated_frame, best_arm, pixel_speed in stream:
            if best_arm:
                angle = self.engine.calculate_angle(best_arm['sh'], best_arm['el'], best_arm['wr'])
                color, status = ((0, 0, 255), f"WARN: Straight Arm ({best_arm['side']})") if angle > 160 else (
                    (0, 255, 0), f"Good: High Elbow ({best_arm['side']})")

                el_pt = best_arm['el']
                cv2.putText(annotated_frame, f"{int(angle)} deg", (int(el_pt[0]), int(el_pt[1]) - 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                cv2.putText(annotated_frame, status, (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

            out.write(annotated_frame)
            cv2.imshow("Visual Feedback (Press 'Q' to abort)", annotated_frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("\n[提示]用户手动中止了分析，正在返回主菜单...")
                break

        out.release()
        cv2.destroyAllWindows()

    # ================= 业务模块 2: 划频与速度分析 =================
    def analyze_rate(self, video_path, enable_enhance=False):
        stream = self.engine.process_video(video_path, enable_enhance)
        cap, fps, _, _ = next(stream)

        wrist_history, frame_indices = [], []
        speed_history, speed_frames = [], []  # 新增：用于存储速度历史
        abort = False

        print("\n▶ 正在提取划频与速度数据... (在视频窗口按 'Q' 键可随时中止)")

        # === 重点修改：增加了 pixel_speed 的数据收集 ===
        for frame_count, annotated_frame, best_arm, pixel_speed in stream:
            if best_arm:
                wrist_history.append(-1 * best_arm['wr_y'])
                frame_indices.append(frame_count)

            if pixel_speed is not None:
                speed_history.append(pixel_speed)
                speed_frames.append(frame_count)

            cv2.imshow("Analyzing Stroke & Speed (Press 'Q' to abort)", annotated_frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("\n[提示]用户手动中止提取，已取消报告生成，返回主菜单...")
                abort = True
                break

        cv2.destroyAllWindows()
        if abort: return

        if len(wrist_history) < 10:
            print("\n[错误]有效手腕数据不足（模型未能清晰捕捉到手臂连续动作）。")
            return

        print("\n⚙️ 数据提取完毕，正在生成综合报告图表...")

        # --- 划频数据平滑与找峰 ---
        full_frames = np.arange(frame_indices[0], frame_indices[-1] + 1)
        y_interp = np.interp(full_frames, frame_indices, wrist_history)

        window_size = 15 if len(y_interp) > 15 else (3 if len(y_interp) > 3 else 1)
        if window_size > 1:
            y_smoothed = np.convolve(y_interp, np.hanning(window_size) / np.hanning(window_size).sum(), mode='same')
        else:
            y_smoothed = y_interp

        threshold = np.min(y_smoothed) + (np.max(y_smoothed) - np.min(y_smoothed)) * 0.4
        peaks, _ = find_peaks(y_smoothed, height=threshold, distance=int(fps * 0.6))

        duration = (full_frames[-1] - full_frames[0]) / fps
        spm = (len(peaks) / duration) * 60 if duration > 0 else 0

        print(f"报告生成成功！\n检测到划水次数: {len(peaks)} 次\n平均划频: {spm:.1f} SPM")
        print("提示：请关闭弹出的图表窗口，即可自动返回主菜单。")

        # === 新增：双子图（Subplots）绘制逻辑 ===
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 9), sharex=True)

        # 【图表 1】：手腕划频曲线
        ax1.plot(full_frames, y_smoothed, label='Smoothed Wrist Track', color='#1f77b4', linewidth=2)
        ax1.plot(full_frames[peaks], y_smoothed[peaks], "x", color='red', markersize=10, markeredgewidth=2,
                 label='Stroke Peak')
        ax1.axhline(y=threshold, color='green', linestyle='--', label='Threshold')
        ax1.set_title(f'Stroke Rate Analysis (SPM: {spm:.1f})', fontsize=12, fontweight='bold')
        ax1.set_ylabel('Wrist Position (Vertical)')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # 【图表 2】：像素速度曲线
        if len(speed_history) > 10:
            full_speed_frames = np.arange(speed_frames[0], speed_frames[-1] + 1)
            s_interp = np.interp(full_speed_frames, speed_frames, speed_history)

            # 对速度做稍微大一点的平滑，显示趋势
            s_window = 21 if len(s_interp) > 21 else (3 if len(s_interp) > 3 else 1)
            if s_window > 1:
                s_smoothed = np.convolve(s_interp, np.hanning(s_window) / np.hanning(s_window).sum(), mode='same')
            else:
                s_smoothed = s_interp

            ax2.plot(full_speed_frames, s_smoothed, label='Swimming Speed (px/s)', color='#ff7f0e', linewidth=2.5)
            # 为了便于观察速度爆发与划水的关联，绘制垂直辅助线(峰值对齐)
            for p in full_frames[peaks]:
                ax2.axvline(x=p, color='red', linestyle=':', alpha=0.4)

            ax2.set_title('Speed Tracking via Hip Center (Pixels/sec)', fontsize=12, fontweight='bold')
            ax2.set_xlabel('Video Frames')
            ax2.set_ylabel('Speed (px/s)')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
        else:
            ax2.text(0.5, 0.5, "Insufficient Tracking Data for Speed Analysis",
                     horizontalalignment='center', verticalalignment='center', transform=ax2.transAxes)

        plt.tight_layout()
        plt.show()

        # ================= 业务模块 3: 动作对比 (DTW) =================

    def _extract_angle_sequence(self, video_path, enable_enhance=False, window_title="Extracting"):
        stream = self.engine.process_video(video_path, enable_enhance, frame_skip=2)
        next(stream)

        angles, frame_indices = [], []
        abort = False

        # === 重点修改：增加了 pixel_speed 解包占位符 ===
        for frame_count, annotated_frame, best_arm, pixel_speed in stream:
            if best_arm:
                angle = self.engine.calculate_angle(best_arm['sh'], best_arm['el'], best_arm['wr'])
                angles.append(angle)
                frame_indices.append(frame_count)

            cv2.putText(annotated_frame, f"Task: {window_title}", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.imshow(f"{window_title} (Press 'Q' to abort)", annotated_frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                print(f"\n[提示]用户手动中止了 {window_title} 的提取。")
                abort = True
                break

        cv2.destroyAllWindows()

        if abort or len(angles) < 5: return None

        full_frames = np.arange(frame_indices[0], frame_indices[-1] + 1)
        y_interp = np.interp(full_frames, frame_indices, angles)
        window_size = 9 if len(y_interp) > 9 else 3
        y_smoothed = np.convolve(y_interp, np.hanning(window_size) / np.hanning(window_size).sum(), mode='same')
        return y_smoothed.reshape(-1, 1)

    def compare_form(self, user_video, pro_video, enable_enhance=False):
        seq_user = self._extract_angle_sequence(user_video, enable_enhance, window_title="User Video")
        if seq_user is None:
            print("\n[错误]用户视频姿态数据提取失败或被中止，无法对比。")
            return

        seq_pro = self._extract_angle_sequence(pro_video, enable_enhance, window_title="Pro Video")
        if seq_pro is None:
            print("\n[错误]标准视频姿态数据提取失败或被中止，无法对比。")
            return

        print("\n⚙️ 双侧序列提取完毕，正在用 DTW 进行动作比对...")
        distance, path = fastdtw(seq_user, seq_pro, dist=euclidean)
        avg_error = distance / len(path) if len(path) > 0 else float('inf')
        score = max(0.0, 100.0 - avg_error * 1.5)

        print(f"动作对比完成！\nDTW 平均误差: {avg_error:.2f}\n动作相似度评分: {score:.1f} / 100")
        print("提示：请关闭弹出的图表窗口，即可自动返回主菜单。")

        _, ax = plt.subplots(figsize=(12, 6))
        ax.plot(seq_user.flatten(), label='User', color='#1f77b4', linewidth=2)
        ax.plot(seq_pro.flatten(), label='Pro', color='#ff7f0e', linewidth=2, linestyle='--')
        ax.set_title(f'Stroke Form Comparison (Score: {score:.1f} / 100)', fontsize=12, fontweight='bold')
        ax.set_xlabel('Frame Index (aligned)')
        ax.set_ylabel('Elbow Angle (deg)')
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()


# ================= 交互菜单启动 =================
if __name__ == "__main__":
    coach = SwimCoachAI()
    _SAMPLES_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "samples")
    default_video = os.path.join(_SAMPLES_DIR, "test.mp4")
    default_pro = os.path.join(_SAMPLES_DIR, "pro.mp4")

    while True:
        print("\n========= 游泳分析系统  =========")
        print("1. 视觉动作反馈 (高肘检测/实时画面)")
        print("2. 划频，速度分析)")
        print("3. 专业动作对比 (DTW算法评分)")
        print("q. 退出系统")
        print("===============================================")
        # ... (以下保留之前的菜单交互代码)

        choice = input("请选择功能 (输入 1/2/3/q): ").lower()

        if choice == 'q':
            print("系统已退出。")
            break

        if choice not in ['1', '2', '3']:
            print("无效的选择，请重新输入。")
            continue

        target_video = input(f"请输入测试视频路径 [默认: {default_video}]: ").strip()
        if not target_video: target_video = default_video

        if not os.path.exists(target_video):
            print(f"错误：找不到文件 '{target_video}'，请检查路径。")
            continue

        use_enhance = input("是否启用 CLAHE 图像增强 (针对水花遮挡/模糊)? (y/n) [默认: n]: ").strip().lower() == 'y'

        if choice == '1':
            coach.analyze_pose(target_video, enable_enhance=use_enhance)
        elif choice == '2':
            coach.analyze_rate(target_video, enable_enhance=use_enhance)
        elif choice == '3':
            pro_video = input(f"请输入标准(专业)视频路径 [默认: {default_pro}]: ").strip()
            if not pro_video: pro_video = default_pro

            if os.path.exists(pro_video):
                coach.compare_form(target_video, pro_video, enable_enhance=use_enhance)
            else:
                print(f"错误：找不到标准视频文件 '{pro_video}'。")