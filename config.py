import cv2
from ultralytics import YOLO
import numpy as np

# --- 1. 加载模型 ---
# 必须指定 task='pose'，否则 OpenVINO 文件夹加载时可能有时会混淆
model_path = '/home/eddy/uvprojects/movie/yolo/yolo11m-pose_openvino_model'
# model_path = "/home/eddy/uvprojects/movie/yolo/yolov8l_openvino_model"
print(f"正在加载模型: {model_path} ...")
model = YOLO(model_path, task='pose')

# --- 2. 打开视频 ---
video_path = '/home/eddy/uvprojects/movie/assets/input/extreme/board_intermediate.mp4'
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("错误：无法打开视频文件")
    exit()

print(">>> 开始验证 (按 'q' 提前退出，或等待 60 帧自动结束)...")
frame_cnt = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break
    
    frame_cnt += 1
    
    # --- 3. 推理 ---
    # verbose=False 不让它打印默认的日志，我们要自己打印
    results = model.track(frame, persist=True, tracker="bytetrack.yaml", verbose=False)
    
    # --- 4. 数据解剖 (这就是你想要的“返回信息”) ---
    result = results[0] # 获取第一帧结果
    
    print(f"\n=== 第 {frame_cnt} 帧 ===")
    
    # 检查有没有检测到人
    if result.boxes.id is None:
        print("  [未检测到目标]")
    else:
        num_persons = len(result.boxes)
        print(f"  检测人数: {num_persons}")
        
        # 获取关键点数据 (Tensor 转 numpy)
        # 形状通常是 (N, 17, 3)，即 N个人，17个点，(x, y, conf)
        keypoints = result.keypoints.data.cpu().numpy()
        
        # 只打印第一个人(主角)的关键数据
        p1_kps = keypoints[0] 
        
        # 打印 髋关节 (Hips) 数据用来验证
        # 索引 11: 左髋, 12: 右髋
        l_hip = p1_kps[11]
        r_hip = p1_kps[12]
        
        print(f"  主角数据结构形状: {p1_kps.shape}") # 应该是 (17, 3)
        print(f"  左髋坐标: x={l_hip[0]:.1f}, y={l_hip[1]:.1f}, 置信度={l_hip[2]:.2f}")
        print(f"  右髋坐标: x={r_hip[0]:.1f}, y={r_hip[1]:.1f}, 置信度={r_hip[2]:.2f}")
        
        # 简单判断姿态质量
        if l_hip[2] > 0.5 and r_hip[2] > 0.5:
            print("  >> 姿态清晰 (可用骨架追踪)")
        else:
            print("  >> !! 姿态模糊 (可能需要降级为方框)")

    # --- 5. 视觉验证 ---
    annotated_frame = result.plot()
    
    # 【修改这里】
    # 1. 创建一个允许缩放的窗口
    cv2.namedWindow("Pose Verification", cv2.WINDOW_NORMAL)
    
    # 2. (可选) 初始化一个合适的大小，比如 540x960 (1080p的一半)
    # 这样一弹出来就是个合适的小窗口
    cv2.resizeWindow("Pose Verification", 540, 960)
    
    # 3. 显示
    cv2.imshow("Pose Verification", annotated_frame)
    
    # 按 Q 退出
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
        
    # --- 6. 自动结束 (只看前 60 帧) ---
    if frame_cnt >= 1600:
        print("\n>>> 验证结束：前 60 帧测试完成。")
        break

cap.release()
cv2.destroyAllWindows()