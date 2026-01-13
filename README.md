Data we need to automate clipping video.

1. source video
    ```python
    video_path = "path/to/video"
    ```

2. fps, height, width, rec, frame
    ```python
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    '''
    rec is Boolean, True when a frame is read successfully.
    frame is a datatype represents a picture of a video.
    '''
    def get_frame():
        rec, frame = cap.read()
        if not rec:
            break
        yield frame # This is better way returning frame
        cap.release()
    ```

