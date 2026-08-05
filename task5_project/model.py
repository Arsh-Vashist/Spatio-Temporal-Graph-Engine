"""
A small LeNet-style CNN, standing in for Task 2's real trained classifier
until it's ready (teammates still on dataset collection -- same philosophy
as Task 4: build and test against a placeholder now, swap the real model in
later). Architecturally matches the spec doc's description: "keep the model
light and self-trainable like LeNet".

Layers are named explicitly (conv1, conv2, fc1, fc2, fc3) on purpose --
Day 2's activation-hierarchy script and Day 3's Grad-CAM script need to
"hook into" specific layers by name, so this naming matters, not just
style.
"""

import torch.nn as nn
import torch.nn.functional as F


class SimpleLeNet(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        # Input: 1x28x28 (MNIST-style grayscale image)
        self.conv1 = nn.Conv2d(1, 6, kernel_size=5, padding=2)   # -> 6x28x28
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5)              # -> 16x10x10 (before pooling)
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, num_classes)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(x, 2)          # -> 6x14x14
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)          # -> 16x5x5
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x