
from ultralytics import YOLO
from pathlib import Path

# Load trained model
model = YOLO(
    "runs/classify/outputs/car_damage_model-2/weights/best.pt"
)

# Test image folder
TEST_DIR = Path("test_images")

# Supported image formats
extensions = ["*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG"]

images = []
for ext in extensions:
    images.extend(TEST_DIR.glob(ext))

if not images:
    print("No test images found!")
    exit()

print("\n===== CAR DAMAGE MODEL TESTING =====\n")

correct = 0
total = 0

for image_path in images:

    results = model.predict(
        source=str(image_path),
        verbose=False
    )

    result = results[0]

    class_id = result.probs.top1
    confidence = result.probs.top1conf.item()

    category = model.names[class_id]

    print("--------------------------------")
    print("Image:", image_path.name)
    print("Predicted Category:", category)
    print(f"Confidence: {confidence * 100:.2f}%")

    total += 1

print("\n===== TESTING SUMMARY =====")
print("Total Images Tested:", total)
print("Testing Completed Successfully!")
