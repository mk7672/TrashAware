import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt
import random

from model import Detector

# ================================
# CONFIG
# ================================
CLASSES = ["person","car","bicycle","dog","motorcycle","cow"]

IMAGE_SIZE = 128
GRID = 16

CONF_THRESH = 0.5
IOU_THRESH = 0.5

# ================================
# NMS
# ================================
def nms(boxes, iou_threshold=0.5):
    if len(boxes) == 0:
        return []

    boxes = sorted(boxes, key=lambda x: -x[4])
    keep = []

    while boxes:
        current = boxes.pop(0)
        keep.append(current)

        new_boxes = []
        for box in boxes:
            if compute_iou(current, box) < iou_threshold:
                new_boxes.append(box)

        boxes = new_boxes

    return keep


def compute_iou(b1, b2):
    cx1, cy1, w1, h1 = b1[:4]
    cx2, cy2, w2, h2 = b2[:4]

    x1_min, y1_min = cx1 - w1/2, cy1 - h1/2
    x1_max, y1_max = cx1 + w1/2, cy1 + h1/2

    x2_min, y2_min = cx2 - w2/2, cy2 - h2/2
    x2_max, y2_max = cx2 + w2/2, cy2 + h2/2

    inter_xmin = max(x1_min, x2_min)
    inter_ymin = max(y1_min, y2_min)
    inter_xmax = min(x1_max, x2_max)
    inter_ymax = min(y1_max, y2_max)

    inter_w = max(0, inter_xmax - inter_xmin)
    inter_h = max(0, inter_ymax - inter_ymin)
    inter_area = inter_w * inter_h

    area1 = w1 * h1
    area2 = w2 * h2

    union = area1 + area2 - inter_area
    return inter_area / (union + 1e-6)


# ================================
# LOAD IMAGE PATHS
# ================================
image_paths = []

with open("annotations.txt") as f:
    for line in f:
        parts = line.strip().split()
        path = " ".join(parts[:-5])
        image_paths.append(path)

image_paths = list(set(image_paths))

print(f"Loaded {len(image_paths)} images")

# ================================
# MODEL
# ================================
model = Detector()

try:
    model.load_state_dict(torch.load("model.pth", map_location="cpu"))
    print("✅ Model loaded")
except:
    print("❌ model.pth not found")
    exit(1)

model.eval()


# ================================
# DECODE
# ================================
def decode(pred):
    boxes = []

    for i in range(GRID):
        for j in range(GRID):
            conf = pred[i, j, 4]

            if conf < CONF_THRESH:
                continue

            tx, ty, w, h = pred[i, j, 0:4]
            cls_scores = pred[i, j, 5:]
            cls_id = np.argmax(cls_scores)

            cx = (j + tx) / GRID
            cy = (i + ty) / GRID

            boxes.append((cx, cy, w, h, conf, cls_id))

    return boxes


# ================================
# LOAD IMAGE
# ================================
def load_image(path):
    img = cv2.imread(path)

    if img is None:
        return None, None, None, None

    orig = img.copy()
    h, w = orig.shape[:2]

    img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))
    img = img.astype(np.float32) / 255.0
    img = np.transpose(img, (2, 0, 1))
    img = torch.tensor(img).unsqueeze(0)

    return orig, img, h, w


# ================================
# LOOP
# ================================
idx = 0

while True:
    path = image_paths[idx]
    print(f"\nImage {idx+1}/{len(image_paths)}")

    orig, img_tensor, h, w = load_image(path)

    if orig is None:
        idx = (idx + 1) % len(image_paths)
        continue

    with torch.no_grad():
        pred = model(img_tensor)[0].permute(1, 2, 0).numpy()

    boxes = decode(pred)
    boxes = nms(boxes, IOU_THRESH)

    img_draw = orig.copy()

    for cx, cy, bw, bh, conf, cls_id in boxes:
        x1 = int((cx - bw/2) * w)
        y1 = int((cy - bh/2) * h)
        x2 = int((cx + bw/2) * w)
        y2 = int((cy + bh/2) * h)

        cv2.rectangle(img_draw, (x1,y1), (x2,y2), (0,255,0), 2)
        cv2.putText(img_draw,
                    f"{CLASSES[cls_id]} {conf:.2f}",
                    (x1, max(0, y1-5)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0,255,0),
                    1)

    plt.imshow(cv2.cvtColor(img_draw, cv2.COLOR_BGR2RGB))
    plt.title(f"{len(boxes)} detections")
    plt.axis("off")
    plt.show()

    cmd = input("[n-next, r-random, q-quit]: ").strip()

    if cmd == "q":
        break
    elif cmd == "r":
        idx = random.randint(0, len(image_paths)-1)
    else:
        idx = (idx + 1) % len(image_paths)