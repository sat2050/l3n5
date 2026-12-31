import os
import shutil
from typing import List, Optional
from ultralytics import YOLO
from services.logging_service import LoggingService

class MarineTrainerService:
    def __init__(
        self,
        dataset_dir: str = "./marine_dataset",
        specialist_weights: str = "marine_yolov8s.pt",
        base_weights: str = "yolov8s.pt",
        class_names: Optional[List[str]] = None
    ):
        self.dataset_dir = os.path.abspath(dataset_dir)
        self.specialist_weights = specialist_weights
        self.base_weights = base_weights
        self.class_names = class_names or [
            "nudibranch", "seahorse", "pygmy seahorse", "cuttlefish",
            "mating cuttlefish", "octopus", "squid", "shark", "reef shark",
            "manta ray", "stingray", "stonefish", "scorpionfish", "frogfish",
            "snapper", "pufferfish", "boxfish", "trevally", "moray eel",
            "sea turtle", "small reef fish", "scuba diver"
        ]
        self.logger = LoggingService.get_logger("MarineTrainerService")

    def count_training_samples(self) -> int:
        img_dir = os.path.join(self.dataset_dir, "images", "train")
        if not os.path.exists(img_dir):
            return 0
        return len([f for f in os.listdir(img_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))])

    def write_dataset_yaml(self) -> str:
        yaml_path = os.path.join(self.dataset_dir, "marine_data.yaml")
        names_block = "\n".join(f"  {idx}: {name}" for idx, name in enumerate(self.class_names))
        content = (
            f"path: {self.dataset_dir.replace(chr(92), '/')}\n"
            f"train: images/train\n"
            f"val: images/train\n"
            f"names:\n{names_block}\n"
        )
        os.makedirs(self.dataset_dir, exist_ok=True)
        with open(yaml_path, "w", encoding="utf-8", newline="") as f:
            f.write(content)
        return yaml_path

    def train_and_promote(self, epochs: int = 25, imgsz: int = 640, batch: int = 8) -> bool:
        sample_count = self.count_training_samples()
        if sample_count < 8:
            self.logger.warning(
                f"Only {sample_count} training sample(s) in {self.dataset_dir}. "
                "Need at least 8 samples (or move reviewed files from review_queue/ into images/train & labels/train)."
            )
            return False

        yaml_path = self.write_dataset_yaml()
        start_weights = self.specialist_weights if os.path.exists(self.specialist_weights) else self.base_weights
        self.logger.info(
            f"Self-upgrading marine model from '{start_weights}' on {sample_count} reef samples ({epochs} epochs)..."
        )

        model = YOLO(start_weights)
        results = model.train(
            data=yaml_path,
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            project="marine_runs",
            name="reef_self_upgrade",
            exist_ok=True,
            verbose=False
        )

        best_pt = os.path.join("marine_runs", "reef_self_upgrade", "weights", "best.pt")
        if os.path.exists(best_pt):
            shutil.copy2(best_pt, self.specialist_weights)
            self.logger.info(f"Promoted upgraded specialist checkpoint -> {self.specialist_weights}")
            return True
        return False