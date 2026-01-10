class VideoSegment:
    """
    VideoSegment 的 Docstring
    Represent a video segment:
    use: segment = VideoSegment(start_frame, fps)
         segment.duration
         print(segment)
    """
    def __init__(self, start_frame, fps):
        self.start_frame = start_frame
        self.end_frame = start_frame
        self.fps =fps

    def extend(self, current_frame):
        self.end_frame = current_frame

    @property
    def duration(self):
        return (self.end_frame - self.start_frame) / self.fps
    
    def __repr__(self):
        return f"<Segment: {self.start_frame} -> {self.end_frame} > Duration: {self.duration:.1f}s"
    

class DetectedObject:
    """
    DetectedObject 的 Docstring
    params
    label: frame_id or frame_name
    conf: box.conf[0].item()
    box: metadata about a result detected  by YOLO

    Usage:
        detected_object = DetectedObject(**params)
        print(detected_object)
    """
    def __init__(self, label, conf, box):
        self.label = label
        self.conf = conf
        self.box = box

    def __repr__(self):
        return f"[{self.label}] conf= {self.conf:.2f} box= {self.box}"