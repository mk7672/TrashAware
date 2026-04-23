import torch
import torch.nn as nn
import torch.nn.functional as F

# ================================
# BASIC BLOCK
# ================================
class ConvBlock(nn.Module):
    def __init__(self, in_c, out_c, k=3, s=1, p=1):
        super().__init__()
        self.conv = nn.Conv2d(in_c, out_c, k, s, p)
        self.bn = nn.BatchNorm2d(out_c)
        self.act = nn.LeakyReLU(0.1)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

# ================================
# MODEL
# ================================
class Detector(nn.Module):
    def __init__(self, num_classes=6):
        super().__init__()
        self.num_classes = num_classes

        # Backbone (stronger)
        self.layer1 = nn.Sequential(
            ConvBlock(3, 32),
            nn.MaxPool2d(2)
        )

        self.layer2 = nn.Sequential(
            ConvBlock(32, 64),
            ConvBlock(64, 64),
            nn.MaxPool2d(2)
        )

        self.layer3 = nn.Sequential(
            ConvBlock(64, 128),
            ConvBlock(128, 128),
            nn.MaxPool2d(2)
        )

        self.layer4 = nn.Sequential(
            ConvBlock(128, 256),
            ConvBlock(256, 256)
        )

        # Head
        self.head = nn.Sequential(
            ConvBlock(256, 256),
            ConvBlock(256, 128),
            nn.Conv2d(128, 5 + num_classes, 1)
        )

    def forward(self, x):
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.head(x)

        xy = torch.sigmoid(x[:, 0:2])
        wh = torch.sigmoid(x[:, 2:4])
        conf = torch.sigmoid(x[:, 4:5])
        cls = x[:, 5:]

        return torch.cat([xy, wh, conf, cls], dim=1)