"""
Day 2: the literal "hierarchy of feature space activation" requirement from
Task 5 -- not just the final layer's output (that's what Grad-CAM/CAM use
in Days 3-4), but how a SINGLE input image's representation evolves
layer by layer through the network.

Uses PyTorch forward hooks: a hook is a function that PyTorch automatically
calls every time a specific layer finishes its computation during a forward
pass, letting us "peek" at that layer's output without modifying the model
itself.

Produces one figure: the original input, all 6 of conv1's feature maps
(early layer -- simple patterns like edges/strokes), and all 16 of conv2's
feature maps (deeper layer -- more complex, combined patterns).
"""

import torch
import matplotlib.pyplot as plt
from torchvision import datasets, transforms
from model import SimpleLeNet

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Hooks write into this dict every time the hooked layer runs.
activations = {}


def get_activation(name):
    """Returns a hook function. When PyTorch calls it (automatically, after
    the named layer finishes), it stores that layer's output tensor into
    the activations dict, detached from the computation graph (we're only
    looking, not training)."""
    def hook(model, input, output):
        activations[name] = output.detach()
    return hook


def main():
    transform = transforms.Compose([transforms.ToTensor()])
    test_dataset = datasets.MNIST(root="./data", train=False, download=True, transform=transform)

    model = SimpleLeNet(num_classes=10).to(DEVICE)
    model.load_state_dict(torch.load("simple_lenet.pth", map_location=DEVICE))
    model.eval()

    # Attach hooks to both convolutional layers -- this is the ONLY setup
    # needed; PyTorch calls these automatically during the forward pass below.
    model.conv1.register_forward_hook(get_activation("conv1"))
    model.conv2.register_forward_hook(get_activation("conv2"))

    # Pick one sample image to inspect end-to-end
    image, label = test_dataset[0]
    image_batch = image.unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        output = model(image_batch)
        predicted = output.argmax(dim=1).item()

    print(f"Sample image actual label: {label}, model predicted: {predicted}")
    print(f"conv1 activation shape: {tuple(activations['conv1'].shape)}")  # (1, 6, 28, 28)
    print(f"conv2 activation shape: {tuple(activations['conv2'].shape)}")  # (1, 16, 10, 10)

    conv1_maps = activations["conv1"][0]  # drop batch dim -> [6, 28, 28]
    conv2_maps = activations["conv2"][0]  # -> [16, 10, 10]

    fig, axes = plt.subplots(3, 16, figsize=(20, 5))
    for ax_row in axes:
        for ax in ax_row:
            ax.axis("off")

    # Row 1: original input image
    axes[0, 0].imshow(image.squeeze(), cmap="gray")
    axes[0, 0].set_title(f"Input (label={label}, predicted={predicted})", fontsize=8)
    axes[0, 0].axis("on")
    axes[0, 0].set_xticks([])
    axes[0, 0].set_yticks([])

    # Row 2: conv1's 6 feature maps -- EARLY layer, simple patterns
    for i in range(6):
        axes[1, i].imshow(conv1_maps[i].cpu(), cmap="viridis")
        axes[1, i].axis("on")
        axes[1, i].set_xticks([])
        axes[1, i].set_yticks([])
    axes[1, 0].set_ylabel("conv1\n(early)", fontsize=8)

    # Row 3: conv2's 16 feature maps -- DEEPER layer, more complex patterns
    for i in range(16):
        axes[2, i].imshow(conv2_maps[i].cpu(), cmap="viridis")
        axes[2, i].axis("on")
        axes[2, i].set_xticks([])
        axes[2, i].set_yticks([])
    axes[2, 0].set_ylabel("conv2\n(deeper)", fontsize=8)

    plt.suptitle("Hierarchy of Feature Space Activation: Input -> conv1 -> conv2")
    plt.tight_layout()
    plt.savefig("activation_hierarchy.png", dpi=150)
    print("Saved activation_hierarchy.png")


if __name__ == "__main__":
    main()