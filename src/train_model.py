from ultralytics import YOLO
from pathlib import Path

# Dataset location
DATA_DIR = Path("dataset")

# Load classification model
model = YOLO("yolov8n-cls.pt")

# Train the model
results = model.train(
    data=str(DATA_DIR),
    epochs=20,
    imgsz=224,
    batch=16,
    project="outputs",
    name="car_damage_model"
)

print("Car Damage Detection training completed!")
