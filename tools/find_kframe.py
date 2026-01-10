import subprocess
import cv2

def get_keyframe_times(video_path):
    """
    极速获取视频所有关键帧的时间戳
    """
    cmd = [
        'ffprobe', 
        '-v', 'error', 
        '-select_streams', 'v:0', 
        '-show_entries', 'packet=pts_time,flags', 
        '-of', 'csv=p=0', 
        video_path
    ]
    
    try:
        # 直接调用你刚才成功的命令
        output = subprocess.check_output(cmd, encoding='utf-8')
        times = []
        for line in output.splitlines():
            if 'K' in line: # 只认准带有 K 标记的行
                t = float(line.split(',')[0])
                times.append(t)
        return times
    except Exception as e:
        print(f"Error: {e}")
        return []

# --- 实战演示：极速抽帧预览 ---
video_file = "output.mp4"
print("正在分析视频结构...")
key_times = get_keyframe_times(video_file)
print(f"分析完成！共发现 {len(key_times)} 个关键跳跃点。")

cap = cv2.VideoCapture(video_file)

# 比如：我们只看前 10 个关键点，瞬间生成预览
print("开始极速抽帧...")
for t in key_times[:10]: # 遍历前10个时间点
    # 1. 告诉 OpenCV 跳转到毫秒级位置
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    
    # 2. 读取一帧 (因为是关键帧，几乎0延迟)
    success, frame = cap.read()
    
    if success:
        # 显示一下
        preview = cv2.resize(frame, (640, 360))
        cv2.imshow(f"Keyframe Preview", preview)
        print(f"已跳转到: {t:.2f}秒")
        cv2.waitKey(1000) # 停留 0.5秒 让你看清楚

cap.release()
cv2.destroyAllWindows()
