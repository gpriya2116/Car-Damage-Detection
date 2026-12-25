
from ultralytics import YOLO
from pathlib import Path

# Load your trained model
MODEL_PATH = Path(
    "runs/classify/outputs/car_damage_model-2/weights/best.pt"
)

# Dataset location
DATASET_PATH = Path("dataset")

print("Loading trained model...")

model = YOLO(str(MODEL_PATH))

print("Evaluating model...")

# Evaluate on test dataset
metrics = model.val(
    data=str(DATASET_PATH),
    split="test"
)

print("\n===== MODEL EVALUATION RESULTS =====")

print(f"Top-1 Accuracy: {metrics.top1 * 100:.2f}%")
print(f"Top-5 Accuracy: {metrics.top5 * 100:.2f}%")

print("\nConfusion Matrix:")
print(metrics.confusion_matrix.matrix)

print("\nEvaluation completed!")

from sklearn.metrics import classification_report
from ultralytics import YOLO
from pathlib import Path

# Load trained model
model = YOLO(
    "runs/classify/outputs/car_damage_model-2/weights/best.pt"
)

# Evaluate validation dataset
DATA_DIR = Path("dataset/val")

results = model.val(
    data=str(DATA_DIR),
    split="val"
)

print("\n===== CLASSIFICATION PERFORMANCE =====")

print("Top-1 Accuracy:",
      results.top1)

print("Top-5 Accuracy:",
      results.top5)

print("\nConfusion Matrix:")
print(results.confusion_matrix.matrix)

print("\nEvaluation completed successfully!")
