from typing import List, Tuple


def extreme_strategy(frame_height: int, frame_width: int, cam_coords: Tuple, l_hip_coords: Tuple, r_hip_coords: Tuple) ->List[Tuple]:
    """
    extreme_strategy 的 Docstring
    :param frame_height 说明 原始画面像素高
    :param frame_width 说明  原始画面像素宽
    :param cam_coords: 说明    镜头中心点坐标
    :type cam_coords: Tuple
    :param l_hip_coords: 说明  左髋坐标元组
    :type l_hip_coords: Tuple
    :param r_hip_coords: 说明  右髋坐标元组
    :type r_hip_coords: Tuple 
    :return: 包含2个元组的列表，代表剪辑框的左上角和右下角坐标
    :rtype: List[Tuple]
    """
    SMOOTH_FACTOR = 0.1 #平滑因子，控制相机运动速度
    LEAD_FACTOR = 0.3 

    person_cx = (l_hip_coords[0] + r_hip_coords[0]) / 2
    person_cy = (l_hip_coords[1] + r_hip_coords[1]) / 2

    screen_cx = frame_width / 2
    screen_cy = frame_height / 2

    diff_x = person_cx - screen_cx
    diff_y = person_cy - screen_cy

    target_x = person_cx + (diff_x * LEAD_FACTOR)
    target_y = person_cy + (diff_y * LEAD_FACTOR)

    cam_x = cam_coords[0] + (target_x - cam_coords[0]) * SMOOTH_FACTOR
    cam_y = cam_coords[1] + (target_y - cam_coords[1]) * SMOOTH_FACTOR

    crop_x1 = cam_x - 540
    crop_y1 = cam_y - 960

    crop_x1 = int(min(max(crop_x1, 0), frame_width - 1080))
    crop_y1 = int(min(max(crop_y1, 0), frame_height - 1920))

    crop_x2 = crop_x1 + 1080
    crop_y2 = crop_y1 + 1920

    return [(crop_x1, crop_y1), (crop_x2, crop_y2)]