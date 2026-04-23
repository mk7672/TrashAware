import torch
import torch.optim as optim
import numpy as np
import cv2
import random
from collections import defaultdict

from model import Detector
from loss import detection_loss

# ================================
# CONFIG
# ================================
DEVICE = "cpu"

IMAGE_SIZE = 128
GRID = 16
BATCH_SIZE = 8
EPOCHS = 50

CLASSES = ["person","car","bicycle","dog","motorcycle","cow"]
NUM_CLASSES = len(CLASSES)

# ================================
# LOAD ANNOTATIONS (GROUPED)
# ================================
data = defaultdict(list)

with open("annotations.txt") as f:
    for line in f:
        parts = line.strip().split()

        cls_id = int(parts[-1])                  # ✅ already int
        cx, cy, w, h = map(float, parts[-5:-1])
        path = " ".join(parts[:-5])

        data[path].append((cx, cy, w, h, cls_id))

image_paths = list(data.keys())

print(f"Loaded {len(image_paths)} images")

# ================================
# IMAGE LOADER
# ================================
def load_image(path):
    img = cv2.imread(path)

    if img is None:
        return None

    img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))
    img = img.astype(np.float32) / 255.0
    img = np.transpose(img, (2, 0, 1))  # CHW

    return img

# ================================
# BATCH GENERATOR
# ================================
def get_batch(batch_size):
    imgs = []
    targets = []

    while len(imgs) < batch_size:
        path = random.choice(image_paths)

        img = load_image(path)
        if img is None:
            continue

        # Grid target
        target = np.zeros((GRID, GRID, 5 + NUM_CLASSES))

        for (cx, cy, w, h, cls_id) in data[path]:
            gx = int(cx * GRID)
            gy = int(cy * GRID)

            gx = min(max(gx, 0), GRID - 1)
            gy = min(max(gy, 0), GRID - 1)

            tx = cx * GRID - gx
            ty = cy * GRID - gy

            # Assign
            target[gy, gx, 0:4] = [tx, ty, w, h]
            target[gy, gx, 4] = 1.0
            target[gy, gx, 5 + cls_id] = 1.0

        imgs.append(img)
        targets.append(target)

    imgs = torch.from_numpy(np.array(imgs)).float().to(DEVICE)
    targets = torch.from_numpy(np.array(targets)).float().to(DEVICE)

    return imgs, targets

# ================================
# MODEL
# ================================
model = Detector(num_classes=NUM_CLASSES).to(DEVICE)

optimizer = optim.Adam(model.parameters(), lr=0.001)

print("\n🚀 Starting training...\n")

# ================================
# TRAIN LOOP
# ================================
for epoch in range(EPOCHS):
    losses = []

    num_batches = max(1, len(image_paths) // BATCH_SIZE)

    for _ in range(num_batches):
        imgs, targets = get_batch(BATCH_SIZE)

        pred = model(imgs)
        pred = pred.permute(0, 2, 3, 1)  # (B,C,H,W) → (B,H,W,C)

        loss = detection_loss(pred, targets)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        losses.append(loss.item())

    avg_loss = np.mean(losses)

    print(f"Epoch {epoch+1:3d}/{EPOCHS} | Loss: {avg_loss:.4f}")

# ================================
# SAVE
# ================================
torch.save(model.state_dict(), "model.pth")

print("\n✅ Training complete!")
print("✅ Model saved as model.pth")