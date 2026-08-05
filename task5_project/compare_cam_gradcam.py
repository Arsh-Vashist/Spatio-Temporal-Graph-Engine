"""
Day 4 deliverable: CAM and Grad-CAM side by side on the SAME input image,
using their respective models (simple_lenet.pth for Grad-CAM,
simple_camnet.pth for CAM -- two different models is expected and correct,
since CAM requires the GAP architecture and Grad-CAM doesn't).
"""

import torch
import matplotlib.pyplot as plt
from torchvision import datasets, transforms
from model import SimpleLeNet
from model_cam import SimpleCAMNet
from gradcam import generate_gradcam
from cam import generate_cam

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main():
    transform = transforms.Compose([transforms.ToTensor()])
    test_dataset = datasets.MNIST(root="./data", train=False, download=True, transform=transform)

    lenet = SimpleLeNet(num_classes=10).to(DEVICE)
    lenet.load_state_dict(torch.load("simple_lenet.pth", map_location=DEVICE))

    camnet = SimpleCAMNet(num_classes=10).to(DEVICE)
    camnet.load_state_dict(torch.load("simple_camnet.pth", map_location=DEVICE))

    # Use the SAME sample image for a fair, direct comparison
    image, label = test_dataset[0]
    image_batch = image.unsqueeze(0).to(DEVICE)

    gradcam_heatmap, gradcam_pred = generate_gradcam(lenet, image_batch)
    cam_heatmap, cam_pred = generate_cam(camnet, image_batch)

    print(f"Actual label: {label}")
    print(f"SimpleLeNet (Grad-CAM) predicted: {gradcam_pred}")
    print(f"SimpleCAMNet (CAM) predicted: {cam_pred}")

    fig, axes = plt.subplots(1, 4, figsize=(14, 4))

    axes[0].imshow(image.squeeze(), cmap="gray")
    axes[0].set_title(f"Input (label={label})")
    axes[0].axis("off")

    axes[1].imshow(image.squeeze(), cmap="gray")
    axes[1].imshow(cam_heatmap, cmap="jet", alpha=0.5)
    axes[1].set_title(f"CAM (predicted={cam_pred})")
    axes[1].axis("off")

    axes[2].imshow(image.squeeze(), cmap="gray")
    axes[2].imshow(gradcam_heatmap, cmap="jet", alpha=0.5)
    axes[2].set_title(f"Grad-CAM (predicted={gradcam_pred})")
    axes[2].axis("off")

    # Direct difference map -- where do the two methods actually disagree?
    diff = abs(cam_heatmap - gradcam_heatmap)
    axes[3].imshow(diff, cmap="hot")
    axes[3].set_title("|CAM - Grad-CAM| difference")
    axes[3].axis("off")

    plt.suptitle("CAM vs Grad-CAM: Same Input, Two Methods")
    plt.tight_layout()
    plt.savefig("cam_vs_gradcam_comparison.png", dpi=150)
    print("Saved cam_vs_gradcam_comparison.png")


if __name__ == "__main__":
    main()