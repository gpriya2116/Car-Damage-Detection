
from ultralytics import YOLO
from pathlib import Path

# Load trained model
model = YOLO(
    "runs/classify/outputs/car_damage_model-2/weights/best.pt"
)

# Test image
image_path = "test_images/damaged_01.JPEG"

# Predict car damage
results = model.predict(
    source=image_path,
    save=True,
    show=True
)

# Display prediction
for result in results:
    probs = result.probs
    class_id = probs.top1

    confidence = probs.top1conf.item()
    damage_category = model.names[class_id]

    print("\n========== CAR DAMAGE REPORT ==========")
    print("Damage Category:", damage_category)
    print(f"Confidence: {confidence * 100:.2f}%")
    print("=======================================")

print("Prediction completed!")

