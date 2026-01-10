# clipper/vision.py
import cv2
from .models import DetectedObject

# 注意：YOLO 模型对象通常很大，我们不在这里实例化，而是作为参数传进来
def process_frame(model, frame_data):
    """
    处理单帧图像，返回 DetectedObject 列表
    """
    results = model(frame_data, verbose=False)
    first_result = results[0]
    
    detections = []
    
    for box in first_result.boxes:
        cls_id = int(box.cls[0].item())
        coord = box.xyxy[0].tolist()
        
        # 这里只保留人(ID=0)且置信度>0.5
        if cls_id == 0 and box.conf[0].item() > 0.5:
            # 这里的 label 我们也可以从 model.names 获取，为了简化先存 ID
            obj = DetectedObject(cls_id, box.conf[0].item(), coord)
            detections.append(obj)
            
    return detections

def stream_video_frames(video_path):
    """
    生成器：逐帧读取视频
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"Error: Cannot open video {video_path}")
        return
        
    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f">>> Video loaded: {total} frames, FPS: {fps:.1f}")
    
    frame_count = 0
    while True:
        success, frame = cap.read()
        if not success:
            break
        frame_count += 1
        yield frame_count, frame
        
    cap.release()