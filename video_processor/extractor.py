# clipper/vision.py
import cv2
from dataclasses import dataclass

@dataclass
class VideoMeta:
    fps: float
    frame_height: int
    frame_width: int
    total_frames: int

frame_idx = 0
def extract_frames(video_path):
    """
    :params: video_path
    
    :return generator() 每次取值包含frame_idx， timestamp， frame
    
    :metadata

    usage:
    
    for video_gen, metadata in extract_frames("path/to/video"):
    
        fps = metadata.fps
    
        frame_height = metadata.height
        
        frame_width = metadata.width
        
        total_frame_count = metadata.total_frames

        for frame_idx， timestamp，frame in video_gen：
            
            pass
    """

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    metadata = VideoMeta(
        fps,
        int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    )
    
    def generator():
        frame_idx = 0
        while True:
            success, frame = cap.read()
            if not success:
                break
            timestamp = frame_idx / fps
            yield frame_idx, timestamp, frame
            frame_idx += 1
        cap.release()

    return generator(), metadata