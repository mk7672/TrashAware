import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt
import sys

from model import Detector

# ================================
# CONFIG
# ================================
CLASSES = ["person","car","bicycle","dog","motorcycle","cow"]

IMAGE_SIZE = 128
GRID = 16

CONF_THRESH = 0.4   # adjust if needed
IOU_THRESH = 0.5

# ================================
# CHECK INPUT
# ================================
if len(sys.argv) < 2:
    print("❌ Usage: python predict.py <image_path>")
    exit()

img_path = sys.argv[1]

# ================================
# LOAD MODEL
# ================================
model = Detector()

try:
    model.load_state_dict(torch.load("model.pth", map_location="cpu"))
except:
    print("❌ model.pth not found")
    exit()

model.eval()

# ================================
# LOAD IMAGE
# ================================
img = cv2.imread(img_path)

if img is None:
    print(f"❌ Could not read image: {img_path}")
    exit()

orig = img.copy()
h_orig, w_orig = orig.shape[:2]

img_resized = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))
img_resized = img_resized.astype(np.float32) / 255.0
img_resized = np.transpose(img_resized, (2, 0, 1))

img_tensor = torch.tensor(img_resized).unsqueeze(0)

# ================================
# IOU + NMS
# ================================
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


def nms(boxes):
    boxes = sorted(boxes, key=lambda x: -x[4])
    keep = []

    while boxes:
        curr = boxes.pop(0)
        keep.append(curr)
        boxes = [b for b in boxes if compute_iou(curr, b) < IOU_THRESH]

    return keep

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
# INFERENCE
# ================================
with torch.no_grad():
    pred = model(img_tensor)[0].permute(1,2,0).numpy()

boxes = decode(pred)
boxes = nms(boxes)

print(f"\n✅ Detected {len(boxes)} objects\n")

# ================================
# DRAW
# ================================
img_draw = orig.copy()

for i, (cx, cy, bw, bh, conf, cls_id) in enumerate(boxes):
    x1 = int((cx - bw/2) * w_orig)
    y1 = int((cy - bh/2) * h_orig)
    x2 = int((cx + bw/2) * w_orig)
    y2 = int((cy + bh/2) * h_orig)

    cv2.rectangle(img_draw, (x1,y1), (x2,y2), (0,255,0), 2)

    label = f"{CLASSES[cls_id]} {conf:.2f}"
    cv2.putText(img_draw, label, (x1, max(0, y1-5)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)

    print(f"{i+1}. {CLASSES[cls_id]} | conf={conf:.3f}")

# ================================
# SHOW
# ================================
plt.imshow(cv2.cvtColor(img_draw, cv2.COLOR_BGR2RGB))
plt.title(f"{len(boxes)} detections")
plt.axis("off")
plt.show()