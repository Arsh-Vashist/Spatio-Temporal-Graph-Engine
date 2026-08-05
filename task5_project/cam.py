"""
cam.py
--------
Day 4: classic CAM (Class Activation Mapping). Requires SimpleCAMNet's
GAP-based architecture (model_cam.py) -- cannot be applied to Day 1's
SimpleLeNet.

Key difference from Grad-CAM: CAM needs NO gradients or backward pass at
all. Because the architecture forces GAP directly into one Linear layer,
the connection between each feature-map channel and the final class score
is already explicit and linear -- the FC layer's weights themselves ARE
each channel's importance for each class.
"""

import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from torchvision import datasets, transforms
from model_cam import SimpleCAMNet

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

_stored = {}


def forward_hook(module, input, output):
    _stored["conv2_raw"] = output.detach()


def generate_cam(model, image_tensor, target_class=None):
    model.eval()
    handle = model.conv2.register_forward_hook(forward_hook)

    with torch.no_grad():
        output = model(image_tensor)
        predicted_class = output.argmax(dim=1).item()
        class_to_explain = target_class if target_class is not None else predicted_class

        # Same feature map the model itself computes: raw conv2 output -> ReLU
        # (matches model_cam.py's forward() exactly: F.relu(self.conv2(x)))
        feature_maps = F.relu(_stored["conv2_raw"])[0]     # [16, 14, 14]

        # The FC layer's weight row for the target class -- one number per
        # channel, exactly how much that channel's average activation
        # contributes to this class's score (this IS the GAP->Linear structure).
        class_weights = model.fc.weight[class_to_explain]  # [16]

        cam = torch.zeros(feature_maps.shape[1:])           # [14, 14]
        for i, w in enumerate(class_weights):
            cam += w * feature_maps[i]

        cam = F.relu(cam)
        cam = cam.numpy()
        if cam.max() > 0:
            cam = cam / cam.max()

    handle.remove()

    cam_tensor = torch.tensor(cam).unsqueeze(0).unsqueeze(0)
    cam_upsampled = F.interpolate(cam_tensor, size=(28, 28), mode="bilinear", align_corners=False)
    cam_upsampled = cam_upsampled.squeeze().numpy()

    return cam_upsampled, predicted_class


def main():
    transform = transforms.Compose([transforms.ToTensor()])
    test_dataset = datasets.MNIST(root="./data", train=False, download=True, transform=transform)

    model = SimpleCAMNet(num_classes=10).to(DEVICE)
    model.load_state_dict(torch.load("simple_camnet.pth", map_location=DEVICE))

    image, label = test_dataset[0]
    image_batch = image.unsqueeze(0).to(DEVICE)

    heatmap, predicted = generate_cam(model, image_batch)
    print(f"Actual label: {label}, Model predicted: {predicted}")

    fig, axes = plt.subplots(1, 3, figsize=(10, 4))
    axes[0].imshow(image.squeeze(), cmap="gray")
    axes[0].set_title(f"Input (label={label})")
    axes[0].axis("off")

    axes[1].imshow(heatmap, cmap="jet")
    axes[1].set_title("CAM heatmap")
    axes[1].axis("off")

    axes[2].imshow(image.squeeze(), cmap="gray")
    axes[2].imshow(heatmap, cmap="jet", alpha=0.5)
    axes[2].set_title(f"Overlay (predicted={predicted})")
    axes[2].axis("off")

    plt.tight_layout()
    plt.savefig("cam_result.png", dpi=150)
    print("Saved cam_result.png")


if __name__ == "__main__":
    main()