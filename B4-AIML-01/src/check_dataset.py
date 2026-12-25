
from pathlib import Path

# Dataset location
DATA_DIR = Path("data")

folders = [
    DATA_DIR / "training" / "00-damage",
    DATA_DIR / "training" / "01-whole",
    DATA_DIR / "validation" / "00-damage",
    DATA_DIR / "validation" / "01-whole"
]

print("CAR DAMAGE DETECTION")
print("--------------------")

for folder in folders:
    if folder.exists():
        images = [
            file for file in folder.iterdir()
            if file.suffix.lower() in [".jpg", ".jpeg", ".png"]
        ]

        print(f"{folder}: {len(images)} images")
    else:
        print(f"Folder not found: {folder}")

print("\nDataset checking completed!")

