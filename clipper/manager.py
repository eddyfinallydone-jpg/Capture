from .models import VideoSegment


class SegmentManager:
    def __init__(self, fps, patience_frame=5):
        self.fps = fps
        self.patience = patience_frame
        self.current_patience = 0
        self.active_segment = None
        self.completed_segment = []

    def update(self, frame_id, has_detection):
        """
        update 的 Docstring
        :param frame_id: 
        :param has_detection: Find person or not
        """
        if has_detection:
            self.current_patience = self.patience
            # 
            if self.active_segment is None:
                self.active_segment = VideoSegment(frame_id, self.fps)
            else:
                self.active_segment.extend(frame_id)
        else:
            if self.active_segment is not None:
                if self.current_patience > 0:
                    self.active_segment.extend(frame_id)
                    self.current_patience -= 1
                else:
                    self.finish_current_segment()

    def finish_current_segment(self):
        if self.active_segment:
            if self.active_segment.duration > 1.0:
                self.completed_segment.append(self.active_segment)
            else:
                print(f"DEBUG: Drop bad segment:duration {self.active_segment.duration:.1f}s ")
        self.active_segment = None
        return
    
    def finalize(self):
        self.finish_current_segment()
        return
