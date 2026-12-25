
from ultralytics import YOLO
import numpy as np
from sklearn.metrics import classification_report
from pathlib import Path

# Load trained model
model = YOLO(
    "runs/classify/outputs/car_damage_model-2/weights/best.pt"
)

# Evaluate model on validation dataset
results = model.val(
    data="dataset",
    split="val"
)

# Get class names
names = model.names
class_ids = sorted(names.keys())
class_names = [names[i] for i in class_ids]

# Get confusion matrix
cm = results.confusion_matrix.matrix

# Keep only actual class rows and columns
cm = np.asarray(cm)[:len(class_names), :len(class_names)]

# Convert confusion matrix into actual and predicted labels
cm = np.rint(cm).astype(int)

y_true = []
y_pred = []

for actual in range(len(class_names)):
    for predicted in range(len(class_names)):
        count = cm[actual, predicted]

        y_true.extend([actual] * count)
        y_pred.extend([predicted] * count)

# Generate classification report
report = classification_report(
    y_true,
    y_pred,
    labels=class_ids,
    target_names=class_names,
    zero_division=0
)

print("\n========== CLASSIFICATION REPORT ==========")
print(report)

# Save report to text file
output_path = Path("classification_report.txt")

with open(output_path, "w") as file:
    file.write(report)

print("\nReport saved successfully!")
print("File:", output_path.resolve())
