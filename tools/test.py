import cv2
import numpy as np
from ultralytics import YOLO

# --- 使用和你主程序一模一样的参数 ---
VIDEO_PATH = "out.mp4"
MODEL_PATH = "yolov8m.pt"
OUTPUT_DEBUG = "debug_visual.mp4"

CONF_THRESHOLD = 0.3
MIN_BOX_AREA = 0.005  # 这里用了新参数
CENTER_WEIGHT = 1.2

def calculate_score(box, frame_w, frame_h):
    x, y, w, h = box
    
    # 1. 面积分
    area_ratio = (w * h) / (frame_w * frame_h)
    # 不再直接返回0，而是打印出来看看
    size_score = min(area_ratio / 0.05, 1.0) * 100 

    # 2. 居中分
    center_x, center_y = x + w/2, y + h/2
    img_cx, img_cy = frame_w/2, frame_h/2
    dist = np.sqrt((center_x - img_cx)**2 + (center_y - img_cy)**2)
    max_dist = np.sqrt(img_cx**2 + img_cy**2)
    center_score = (1 - (dist / max_dist)) * 100

    # 综合分
    final_score = (size_score * 0.4) + (center_score * 0.6 * CENTER_WEIGHT)
    
    # 返回详细数据以便调试
    return final_score, area_ratio, center_score

def debug_visualizer():
    model = YOLO(MODEL_PATH)
    cap = cv2.VideoCapture(VIDEO_PATH)
    
    # 获取视频属性
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    # 写入器 (用于生成调试视频)
    # 如果不想生成文件只想弹窗看，可以注释掉 Writer 相关代码
    writer = cv2.VideoWriter(OUTPUT_DEBUG, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
    
    print(f"👁️ 开始可视化调试... 按 'Q' 退出")
    
    while cap.isOpened():
        success, frame = cap.read()
        if not success: break
        
        # 每一帧都检测，为了看清楚
        results = model(frame, classes=[0], conf=CONF_THRESHOLD, verbose=False)
        
        if results[0].boxes:
            boxes = results[0].boxes.xywh.cpu().numpy() # 中心x, 中心y, 宽, 高
            orig_boxes = results[0].boxes.xyxy.cpu().numpy() # 左上x, 左上y, 右下x, 右下y
            
            # 找到分数最高的人
            best_score = -1
            best_info = ""
            best_box_draw = None
            
            for i, box in enumerate(boxes):
                score, area_ratio, c_score = calculate_score(box, w, h)
                
                # 画框 (由 xyxy 坐标画)
                x1, y1, x2, y2 = map(int, orig_boxes[i])
                
                # 颜色：如果分数 > 60 (及格) 用绿色，否则用红色
                color = (0, 255, 0) if score > 60 else (0, 0, 255)
                
                # 在画面上画框
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 4)
                
                # 在框头顶写上：总分 | 面积%
                label = f"Score:{int(score)} | Area:{area_ratio:.3f}"
                cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                
        # 写入视频
        writer.write(frame)
        
        # 实时显示 (为了让你现在就能看到)
        # 如果是 4K 屏可能显示不下，缩放一下预览
        preview = cv2.resize(frame, (1280, 720))
        cv2.imshow("YOLO Debug View", preview)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    writer.release()
    cv2.destroyAllWindows()
    print(f"调试视频已保存: {OUTPUT_DEBUG}")

if __name__ == "__main__":
    debug_visualizer()