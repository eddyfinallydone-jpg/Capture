import cv2
from pathlib import Path
from ultralytics import YOLO

# 导入我们整理好的模块
from clipper.manager import SegmentManager
from clipper.vision import process_frame, stream_video_frames
from clipper.exporter import cut_video_clips

def get_video_fps(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened(): return 0
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return fps

def main():
    # 1. 配置
    model_path = "/home/eddy/uvprojects/movie/openvino/yolov8l_openvino_model"
    video_file = Path("/home/eddy/uvprojects/movie/clips/clip_second.mp4")
    
    # 2. 初始化
    print("Initializing System...")
    model = YOLO(model_path, task="detect")
    fps = get_video_fps(video_file)
    if fps == 0:
        print("Invalid Video File.")
        return
        
    manager = SegmentManager(fps, patience_frame=20)
    
    # 3. 执行分析流水线
    print(f"Start Analyzing: {video_file.name}")
    
    for frame_id, frame in stream_video_frames(video_file):
        # 视觉识别
        detections = process_frame(model, frame)
        
        # 逻辑判断
        has_person = len(detections) > 0
        manager.update(frame_id, has_person)
        
        # 进度展示
        if frame_id % 50 == 0:
            print(f"Processing... Frame {frame_id}")

    # 结束录制
    manager.finalize()
    
    # 4. 汇报结果
    print("="*30)
    print(f"Analysis Complete. Found {len(manager.completed_segment)} segments.")
    for seg in manager.completed_segment:
        print(seg)
    print("="*30)
    
    # 5. 执行导出
    cut_video_clips(video_file, manager.completed_segment)

if __name__ == "__main__":
    main()