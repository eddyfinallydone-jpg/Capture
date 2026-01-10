from pathlib import Path
from ultralytics import YOLO
import shutil

class Config:
    """
    Config 的 Docstring
    只需要传model名称和要转化的目标格式。
    model_name示例: yolov8l.pt
    target_format示例: openvino
    task默认为 detect，你可以传不同任务类型参数比如：pose

    返回值：一个直接可用的model。
    model = config("yolov8l.yml", "openvino")
    model.info()
    """
    BASE_DIR = Path(__file__).resolve().parent
    YOLO_DIR = BASE_DIR / "yolo"

    def __init__(self, model_name: str, target_format: str, task: str = "detect"):
        self.model_name = model_name
        self.target_format = target_format
        self.task = task

        self.YOLO_DIR.mkdir(exist_ok=True)

        self.model_path = self._ensure_yolo_model()
        self.target_path = self._ensure_target_model()

        self.model = self._load_final_model()

    # =========================
    # 1. 确保 YOLO 权重存在
    # =========================
    def _ensure_yolo_model(self) -> Path:
        model_path = self.YOLO_DIR / self.model_name

        if model_path.is_file():
            return model_path

        # 触发 ultralytics 自动下载
        model = YOLO(self.model_name)

        # 从 ultralytics 缓存拷贝到 yolo/
        src = Path(model.ckpt_path)
        shutil.copy(src, model_path)

        return model_path

    # =========================
    # 2. 确保目标格式存在
    # =========================
    def _ensure_target_model(self) -> Path:
        if self.target_format == "pt":
            return self.model_path

        target_dir = self.BASE_DIR / self.target_format
        export_dir = target_dir / f"{self.model_path.stem}_{self.target_format}"

        if export_dir.exists():
            return export_dir

        model = YOLO(self.model_path)
        model.export(format=self.target_format)

        # Ultralytics 默认导出在当前工作目录，需要收拢
        generated = Path.cwd() / export_dir.name
        target_dir.mkdir(exist_ok=True)

        shutil.move(str(generated), export_dir)

        return export_dir

    # =========================
    # 3. 加载最终模型
    # =========================
    def _load_final_model(self):
        if self.target_format == "pt":
            return YOLO(self.model_path)

        return YOLO(self.target_path)
