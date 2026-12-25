
from pathlib import Path
import shutil

SOURCE = Path("data")
DESTINATION = Path("dataset")

folders = {
    "train": "training",
    "val": "validation"
}

classes = ["00-damage", "01-whole"]

for split, source_split in folders.items():
    for class_name in classes:

        source_folder = SOURCE / source_split / class_name
        destination_folder = DESTINATION / split / class_name

        destination_folder.mkdir(parents=True, exist_ok=True)

        if not source_folder.exists():
            raise FileNotFoundError(
                f"Missing folder: {source_folder}"
            )

        for image in source_folder.iterdir():
            if image.suffix.lower() in [".jpg", ".jpeg", ".png"]:
                shutil.copy2(
                    image,
                    destination_folder / image.name
                )

        print(f"Prepared: {destination_folder}")

print("Dataset preparation completed!")
