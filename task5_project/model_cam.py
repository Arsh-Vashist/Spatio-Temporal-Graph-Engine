"""
Day 4: a SEPARATE small CNN, structured specifically to support classic CAM
(Class Activation Mapping). CAM REQUIRES the network to end in Global
Average Pooling (GAP) followed DIRECTLY by one linear layer to class
scores -- no extra hidden FC layers in between. Day 1's SimpleLeNet has two
hidden FC layers (fc1, fc2) before its output, so CAM cannot be applied to
it directly -- this is a genuine architectural requirement of the method,
not a design oversight.
"""

import torch.nn as nn
import torch.nn.functional as F


class SimpleCAMNet(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 6, kernel_size=5, padding=2)
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5, padding=2)  # padding keeps spatial size larger -> clearer CAM
        self.gap = nn.AdaptiveAvgPool2d(1)      # Global Average Pooling -- REQUIRED for CAM
        self.fc = nn.Linear(16, num_classes)    # single linear layer directly after GAP -- REQUIRED for CAM

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)  # -> 6x14x14
        x = F.relu(self.conv2(x))                    # -> 16x14x14 -- this IS the "last conv feature map" CAM uses
        pooled = self.gap(x).view(x.size(0), -1)      # -> 16
        out = self.fc(pooled)                          # -> num_classes
        return out