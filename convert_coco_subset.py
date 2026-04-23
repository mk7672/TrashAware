import json
import os
import random
from collections import defaultdict

# ================================
# CONFIG
# ================================
labels_file = r"C:\Users\Mayank Kumar\fiftyone\coco-2017\validation\labels.json"
images_dir = r"C:\Users\Mayank Kumar\fiftyone\coco-2017\validation\data"

OUTPUT_FILE = "annotations.txt"

CLASSES = ["person", "car", "bicycle", "dog", "motorcycle", "cow"]
class_to_id = {cls: i for i, cls in enumerate(CLASSES)}

SAMPLES_PER_CLASS = 150

# ================================
# LOAD JSON
# ================================
if not os.path.exists(labels_file):
    print(f"❌ labels.json not found: {labels_file}")
    exit(1)

with open(labels_file, "r") as f:
    data = json.load(f)

print("✅ Loaded COCO annotations")

# ================================
# LOOKUP TABLES
# ================================
image_lookup = {img["id"]: img for img in data["images"]}
category_lookup = {cat["id"]: cat["name"] for cat in data["categories"]}

# ================================
# FILTER + COLLECT ANNOTATIONS
# ================================
class_counts = {cls: 0 for cls in CLASSES}
image_annotations = defaultdict(list)

for ann in data["annotations"]:
    cat_name = category_lookup[ann["category_id"]]

    if cat_name not in CLASSES:
        continue

    if class_counts[cat_name] >= SAMPLES_PER_CLASS:
        continue

    img_info = image_lookup[ann["image_id"]]
    img_name = img_info["file_name"]
    img_path = os.path.join(images_dir, img_name)

    if not os.path.exists(img_path):
        continue

    x, y, w, h = ann["bbox"]
    img_w = img_info["width"]
    img_h = img_info["height"]

    # ================================
    # NORMALIZE (YOLO FORMAT)
    # ================================
    cx = (x + w / 2) / img_w
    cy = (y + h / 2) / img_h
    w_norm = w / img_w
    h_norm = h / img_h

    class_id = class_to_id[cat_name]

    # Store per image (important for training later)
    image_annotations[img_path].append((cx, cy, w_norm, h_norm, class_id))

    class_counts[cat_name] += 1

# ================================
# WRITE TO FILE
# ================================
lines = []

for img_path, objs in image_annotations.items():
    for (cx, cy, w, h, cls_id) in objs:
        lines.append(f"{img_path} {cx} {cy} {w} {h} {cls_id}")

# Shuffle to avoid class ordering bias
random.shuffle(lines)

with open(OUTPUT_FILE, "w") as f:
    for line in lines:
        f.write(line + "\n")

# ================================
# SUMMARY
# ================================
print("\n✅ annotations.txt created successfully!")
print(f"Total images used: {len(image_annotations)}")
print(f"Total annotations: {len(lines)}\n")

print("📊 Class distribution:")
for cls, count in sorted(class_counts.items(), key=lambda x: -x[1]):
    print(f"  {cls:10s}: {count}")

print("\n📌 Format:")
print("image_path cx cy w h class_id")