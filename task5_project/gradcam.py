"""
Day 3: Grad-CAM. This is the literal "find what activation is represented
in input space" requirement -- takes conv2's internal activations, weights
each channel by how much it influenced the model's decision (via
gradients), and projects the result back onto the original image as a
heatmap.

Works on ANY CNN architecture (unlike CAM, Day 4) -- this is why Grad-CAM
is the PRIMARY method going forward; CAM is built only for comparison,
as required by the project spec.

Uses the SAME model (simple_lenet.pth) trained in Day 1 -- no retraining
needed.
"""

import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from torchvision import datasets, transforms
from model import SimpleLeNet

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

_stored = {}


def forward_hook(module, input, output):
    # Keep the tensor attached to the computation graph (no .detach() here)
    # and ask PyTorch to preserve its .grad after backward() -- normally
    # only "leaf" tensors (like model weights) keep gradients; retain_grad()
    # overrides that for this intermediate tensor so we can inspect it.
    output.retain_grad()
    _stored["activation"] = output


def generate_gradcam(model, image_tensor, target_class=None):
    """
    image_tensor: shape [1, 1, 28, 28].
    target_class: which class's score to explain. None = use the model's
                  own top prediction (the standard "why did you say this" case).
    Returns: (heatmap as a 28x28 numpy array scaled to [0,1], predicted_class)
    """
    model.eval()
    handle = model.conv2.register_forward_hook(forward_hook)

    output = model(image_tensor)  # deliberately NOT wrapped in torch.no_grad() -- gradients needed
    predicted_class = output.argmax(dim=1).item()
    class_to_explain = target_class if target_class is not None else predicted_class

    model.zero_grad()
    score = output[0, class_to_explain]
    score.backward()

    activation = _stored["activation"]   # shape [1, 16, 10, 10]
    gradients = activation.grad           # shape [1, 16, 10, 10]

    # Global-average-pool the gradients over spatial dims -> one importance
    # weight per channel (this is Grad-CAM's key idea: "how much does
    # nudging this whole channel change the class score?").
    weights = gradients.mean(dim=(2, 3), keepdim=True)              # [1, 16, 1, 1]
    weighted_sum = (weights * activation).sum(dim=1, keepdim=True)  # [1, 1, 10, 10]
    heatmap = F.relu(weighted_sum)  # only POSITIVE contributions matter for "why this class"

    heatmap = heatmap.squeeze().detach().cpu().numpy()
    if heatmap.max() > 0:
        heatmap = heatmap / heatmap.max()

    # Upsample from conv2's 10x10 spatial size to the input's 28x28
    heatmap_tensor = torch.tensor(heatmap).unsqueeze(0).unsqueeze(0)
    heatmap_upsampled = F.interpolate(heatmap_tensor, size=(28, 28), mode="bilinear", align_corners=False)
    heatmap_upsampled = heatmap_upsampled.squeeze().numpy()

    handle.remove()  # good practice: detach the hook once done with it
    return heatmap_upsampled, predicted_class


def main():
    transform = transforms.Compose([transforms.ToTensor()])
    test_dataset = datasets.MNIST(root="./data", train=False, download=True, transform=transform)

    model = SimpleLeNet(num_classes=10).to(DEVICE)
    model.load_state_dict(torch.load("simple_lenet.pth", map_location=DEVICE))

    image, label = test_dataset[0]
    image_batch = image.unsqueeze(0).to(DEVICE)

    heatmap, predicted = generate_gradcam(model, image_batch)
    print(f"Actual label: {label}, Model predicted: {predicted}")

    fig, axes = plt.subplots(1, 3, figsize=(10, 4))
    axes[0].imshow(image.squeeze(), cmap="gray")
    axes[0].set_title(f"Input (label={label})")
    axes[0].axis("off")

    axes[1].imshow(heatmap, cmap="jet")
    axes[1].set_title("Grad-CAM heatmap")
    axes[1].axis("off")

    axes[2].imshow(image.squeeze(), cmap="gray")
    axes[2].imshow(heatmap, cmap="jet", alpha=0.5)
    axes[2].set_title(f"Overlay (predicted={predicted})")
    axes[2].axis("off")

    plt.tight_layout()
    plt.savefig("gradcam_result.png", dpi=150)
    print("Saved gradcam_result.png")


if __name__ == "__main__":
    main()