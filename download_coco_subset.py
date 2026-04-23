import fiftyone.zoo as foz
import fiftyone as fo
from collections import Counter

CLASSES = ["person", "car", "bicycle", "dog", "motorcycle", "cow"]
SAMPLES_PER_CLASS = 150  # Balanced samples per class

DATASET_NAME = "coco_balanced"

print("Downloading balanced COCO subset...")

# Delete existing dataset if it exists
if DATASET_NAME in fo.list_datasets():
    print(f"Deleting existing dataset '{DATASET_NAME}'...")
    fo.delete_dataset(DATASET_NAME)

# Create fresh dataset
merged = fo.Dataset(name=DATASET_NAME)

for cls in CLASSES:
    print(f"  Loading {cls}...")
    try:
        ds = foz.load_zoo_dataset(
            "coco-2017",
            split="validation",
            label_types=["detections"],
            classes=[cls],
            max_samples=SAMPLES_PER_CLASS,
            dataset_name=f"coco_{cls}_temp"
        )
        merged.add_samples(ds)
        print(f"    ✅ {cls}: {len(ds)} samples added")
    except Exception as e:
        print(f"    ❌ Error loading {cls}: {e}")

merged.persistent = True

print(f"\n✅ Total samples: {len(merged)}")
print(f"✅ Dataset '{DATASET_NAME}' created and ready!")