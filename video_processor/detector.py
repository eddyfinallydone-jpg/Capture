def detect(model, frame, fps):
    """
    detect 的 Docstring
    
    :param model: 执行特定任务的yolo model
    :param frame: 视频文件的每一帧
    """
    has_person = False
    detected = []
    miss_count = 0
    max_miss = 1.5

    results = model(frame, persist=True, verbose=False, device="intel:gpu")
    if results[0].boxes.id is not None:

