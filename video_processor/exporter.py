# clipper/exporter.py
import subprocess
from pathlib import Path

def cut_video_clips(video_path, segments, output_folder="output_clips"):
    """
    接收视频路径和片段列表，调用 ffmpeg 进行批量剪辑
    """
    if not segments:
        print("No segments to export.")
        return

    video_path = Path(video_path)
    output_dir = video_path.parent / output_folder
    output_dir.mkdir(exist_ok=True)
    
    # 获取FPS用于计算时间（这里为了简单，我们假设调用者会处理好时间，
    # 或者我们再次读取。为了解耦，我们假定 segments 已经有了 duration 和 start_frame）
    # 但 segment 存的是帧号，所以我们需要计算 start_time。
    # 更好的设计是让 Segment 对象自己知道 start_time，但现在我们先在循环里算。
    
    print(f"\n>>> Starting Export to: {output_dir}")
    
    for i, seg in enumerate(segments):
        start_time = seg.start_frame / seg.fps
        duration = seg.duration
        
        output_name = f"{video_path.stem}_highlight_{i}.mp4"
        save_path = output_dir / output_name
        
        cmd = [
            "ffmpeg", "-y",
            "-ss", f"{start_time:.2f}",
            "-i", str(video_path),
            "-t", f"{duration:.2f}",
            "-c", "copy",
            str(save_path)
        ]
        
        # print(f"Exporting: {save_path.name}...")
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        
    print(f"✅ All {len(segments)} clips saved.")