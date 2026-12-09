from pathlib import Path

from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_CONFIG = PROJECT_ROOT / "data" / "CarDD_YOLO" / "dataset.yaml"

# Start with the nano detection model so training is lighter on the computer.
PRETRAINED_MODEL = "yolo11n.pt"
EPOCHS =20
IMAGE_SIZE = 640
BATCH_SIZE = 8


def fine_tune_model() -> None:
    if not DATASET_CONFIG.is_file():
        raise FileNotFoundError(f"YOLO dataset config was not found: {DATASET_CONFIG}")

    model = YOLO(PRETRAINED_MODEL)
    model.train(
        data=str(DATASET_CONFIG),
        epochs=EPOCHS,
        imgsz=IMAGE_SIZE,
        batch=BATCH_SIZE,
        project=str(PROJECT_ROOT / "runs" / "detect"),
        name="cardd_yolo11n",
    )


if __name__ == "__main__":
    fine_tune_model()
