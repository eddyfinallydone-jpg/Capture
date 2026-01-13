import cv2
import numpy as np
import subprocess
from ultralytics import YOLO
from collections import deque
from video_processor.extractor import extract_frames

# ================= 配置区域 =================
# 1. 输入输出路径
INPUT_VIDEO = '/home/eddy/uvprojects/movie/assets/input/extreme/board_intermediate.mp4'
OUTPUT_VIDEO = '/home/eddy/uvprojects/movie/skiing_final_dynamic_v2.mp4'

# 2. 模型路径 (OpenVINO)
MODEL_PATH = '/home/eddy/uvprojects/movie/yolo/yolo11m-pose_openvino_model'

# 3. 裁剪参数
TARGET_W, TARGET_H = 1080, 1920  # 9:16 竖屏
SMOOTH_FACTOR = 0.1        # 平滑系数

# 4. 垂直构图偏移 (POV视角)
# 0.25 = 相机向上抬25%，人就在画面下方25%处，更有代入感
OFFSET_RATIO = 0.25              

# 5. 水平视线引导 (动态预判)
# 1.0 = 镜头中心对齐 "胯部 + 头部倾斜偏移量"
# 0.8 = 稍微保守一点的预判
LOOK_AHEAD_FACTOR = 0.8
# ===========================================

def main():
    print(f">>> 初始化模型: {MODEL_PATH} ...")
    # 显式指定 task='pose'
    model = YOLO(MODEL_PATH, task='pose')

    cap = cv2.VideoCapture(INPUT_VIDEO)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f">>> 视频信息: {width}x{height} @ {fps}fps, 总帧数: {total_frames}")

    # --- FFmpeg QSV 编码命令 ---
    ffmpeg_cmd = [
        'ffmpeg',
        '-y',
        '-f', 'rawvideo',
        '-vcodec', 'rawvideo',
        '-s', f'{TARGET_W}x{TARGET_H}',
        '-pix_fmt', 'bgr24',
        '-r', str(fps),
        '-i', '-',
        '-c:v', 'h264_qsv',     # Intel核显加速
        '-b:v', '10M',          # 高码率
        '-maxrate', '14M',
        '-bufsize', '20M',
        '-preset', 'medium',
        OUTPUT_VIDEO
    ]
    
    process = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE)

    # 平滑队列
    pos_history = deque(maxlen=int(fps * 0.5))
    
    # 初始状态
    last_avg_tx = width / 2
    last_avg_ty = height / 2

    frame_idx = 0
    
    while True:
        ret, frame = cap.read()
        if not ret: break
        
        frame_idx += 1
        if frame_idx % 50 == 0:
            print(f"处理中: {frame_idx}/{total_frames} ...")

        # 1. 推理 (imgsz=1280 保证远景精度，如卡顿可改 960)
        results = model.track(frame, persist=True, tracker="bytetrack.yaml", imgsz=1280, verbose=False,device="intel:gpu")
        
        target_center = None
        
        if results[0].boxes.id is not None:
            # 获取数据
            kps = results[0].keypoints.data.cpu().numpy()[0] # 关键点
            box = results[0].boxes.xyxy.cpu().numpy()[0]     # 方框
            
            # 获取部位: 11左髋, 12右髋, 0鼻, 3左耳, 4右耳
            l_hip, r_hip = kps[11], kps[12]
            nose, l_ear, r_ear = kps[0], kps[3], kps[4]
            
            # 判定置信度
            hips_valid = (l_hip[2] > 0.5) and (r_hip[2] > 0.5)
            # 只要有一个头部特征清晰就算头部有效
            head_valid = (nose[2] > 0.3) or (l_ear[2] > 0.3) or (r_ear[2] > 0.3)
            
            if hips_valid:
                # --- 策略 A: 骨架追踪 (稳定模式) ---
                
                # 1. 基础重心：胯部
                hip_cx = (l_hip[0] + r_hip[0]) / 2
                hip_cy = (l_hip[1] + r_hip[1]) / 2
                
                final_tx = hip_cx
                final_ty = hip_cy
                
                # 2. 动态视线引导 (Lead Room)
                if head_valid:
                    # 找出所有可见的头部点
                    head_pts = [p for p in [nose, l_ear, r_ear] if p[2] > 0.3]
                    if head_pts:
                        # 计算头部中心 X
                        head_cx = sum(p[0] for p in head_pts) / len(head_pts)
                        
                        # 计算倾斜向量 (头 - 胯)
                        # 如果向左倾斜，向量为负；向右倾斜，向量为正
                        lean_vector_x = head_cx - hip_cx
                        
                        # 施加引导力
                        final_tx = hip_cx + (lean_vector_x * LOOK_AHEAD_FACTOR)

                # 3. 垂直 POV 偏移 (人靠下)
                # 目标点向上移 -> 相机向上抬 -> 人在画面中向下沉
                offset_px = TARGET_H * OFFSET_RATIO
                final_ty = final_ty - offset_px
                
                target_center = (final_tx, final_ty)
                
            else:
                # --- 策略 B: 方框追踪 (保底模式) ---
                print(f"Frame {frame_idx}: 骨架丢失，切换回方框追踪")
                bx = (box[0] + box[2]) / 2
                by = (box[1] + box[3]) / 2
                
                # 依然应用垂直偏移，保持画面不跳变
                by = by - (TARGET_H * OFFSET_RATIO)
                target_center = (bx, by)

        # 2. 坐标平滑处理
        if target_center:
            pos_history.append(target_center)
        
        # 计算滑动平均
        if len(pos_history) > 0:
            avg_tx = sum(p[0] for p in pos_history) / len(pos_history)
            avg_ty = sum(p[1] for p in pos_history) / len(pos_history)
        else:
            avg_tx, avg_ty = last_avg_tx, last_avg_ty

        # 二次平滑 (指数加权)
        curr_tx = last_avg_tx + (avg_tx - last_avg_tx) * SMOOTH_FACTOR
        curr_ty = last_avg_ty + (avg_ty - last_avg_ty) * SMOOTH_FACTOR
        
        last_avg_tx, last_avg_ty = curr_tx, curr_ty

        # 3. 裁剪与边界填充
        x1 = int(curr_tx - TARGET_W / 2)
        y1 = int(curr_ty - TARGET_H / 2)
        x2 = x1 + TARGET_W
        y2 = y1 + TARGET_H

        # 计算 Padding (防止越界)
        pad_left = max(0, -x1)
        pad_top = max(0, -y1)
        pad_right = max(0, x2 - width)
        pad_bottom = max(0, y2 - height)

        src_x1 = max(0, x1)
        src_y1 = max(0, y1)
        src_x2 = min(width, x2)
        src_y2 = min(height, y2)

        crop = frame[src_y1:src_y2, src_x1:src_x2]

        # 填充黑边
        if pad_left > 0 or pad_top > 0 or pad_right > 0 or pad_bottom > 0:
            crop = cv2.copyMakeBorder(crop, pad_top, pad_bottom, pad_left, pad_right, cv2.BORDER_CONSTANT, value=(0, 0, 0))

        # 强制 Resize (消除 1px 计算误差)
        crop_final = cv2.resize(crop, (TARGET_W, TARGET_H))

        # 4. 写入视频流
        process.stdin.write(crop_final.tobytes())

    # 结束
    cap.release()
    process.stdin.close()
    process.wait()
    print(f"\n>>> 处理完成！文件: {OUTPUT_VIDEO}")

if __name__ == "__main__":
    main()