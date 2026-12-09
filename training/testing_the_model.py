"""Evaluate the fine-tuned CarDD model on the held-out test split."""

from pathlib import Path

from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "runs" / "detect" / "cardd_yolo11n" / "weights" / "best.pt"
DATASET_CONFIG = PROJECT_ROOT / "data" / "CarDD_YOLO" / "dataset.yaml"


def test_model() -> None:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Trained model not found: {MODEL_PATH}")
    if not DATASET_CONFIG.is_file():
        raise FileNotFoundError(f"Dataset config not found: {DATASET_CONFIG}")

    model = YOLO(str(MODEL_PATH))
    metrics = model.val(
        data=str(DATASET_CONFIG),
        split="test",
        imgsz=640,
        batch=8,
        project=str(PROJECT_ROOT / "runs" / "detect"),
        name="cardd_yolo11n_test",
    )

    print("Test results for the fine-tuned CarDD model:")
    print(f"Precision: {metrics.box.mp:.4f}")
    print(f"Recall:    {metrics.box.mr:.4f}")
    print(f"mAP50:     {metrics.box.map50:.4f}")
    print(f"mAP50-95:  {metrics.box.map:.4f}")
    print(f"Detailed results saved under: {PROJECT_ROOT / 'runs' / 'detect' / 'cardd_yolo11n_test'}")


if __name__ == "__main__":
    test_model()
