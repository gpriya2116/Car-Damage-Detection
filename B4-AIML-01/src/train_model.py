
from ultralytics import YOLO
from pathlib import Path

# Get project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Dataset location
DATA_DIR = BASE_DIR / "dataset"

# Check dataset exists
if not DATA_DIR.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_DIR}")

# Load pretrained YOLOv8 classification model
model = YOLO("yolov8n-cls.pt")

# Train the model
results = model.train(
    data=str(DATA_DIR),
    epochs=50,
    imgsz=224,
    batch=16,
    patience=10,
    project=str(BASE_DIR / "outputs"),
    name="car_damage_model",
    exist_ok=True,
    save=True,
    plots=True
)

print("Car Damage Detection training completed!")
print("Best model saved in the training output weights folder.")
