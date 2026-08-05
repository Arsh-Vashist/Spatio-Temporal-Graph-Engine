"""
real_explainability.py
--------------------------
Day 4 (Part 4): Grad-CAM AND CAM on the real fine-tuned ResNet18 from Day 3
-- the SAME model serves both methods this time, unlike the MNIST phase
which needed two separate architectures (SimpleLeNet for Grad-CAM,
SimpleCAMNet for CAM). ResNet18 already ends in
layer4 -> avgpool (Global Average Pooling) -> fc (one Linear layer) --
exactly the structure CAM requires, and Grad-CAM works on it too since it
doesn't need any particular structure.

Both hook model.layer4 (ResNet's last convolutional block, before pooling)
-- this is the standard, well-established target layer for Grad-CAM/CAM on
ResNet architectures.
"""

import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from torchvision import models, transforms
from PIL import Image

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

_stored = {}


def _forward_hook(module, input, output):
    # Only retain_grad() when gradients are actually enabled on this tensor.
    # generate_cam() runs its forward pass inside torch.no_grad() (CAM
    # doesn't need gradients), so output.requires_grad is False there --
    # calling retain_grad() on a no-grad tensor raises RuntimeError. This
    # same hook is shared by both generate_gradcam() (needs it) and
    # generate_cam() (doesn't) -- this check makes it safe for both.
    if output.requires_grad:
        output.retain_grad()
    _stored["activation"] = output


def load_real_model(model_path, classes_path):
    with open(classes_path) as f:
        classes = f.read().splitlines()

    model = models.resnet18(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, len(classes))
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.to(DEVICE).eval()
    return model, classes


def preprocess_image(pil_image):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return transform(pil_image).unsqueeze(0).to(DEVICE)


def generate_gradcam(model, image_tensor, target_class=None):
    """Same algorithm as the MNIST-phase gradcam.py, targeting ResNet18's
    layer4 instead of a custom conv2 layer."""
    handle = model.layer4.register_forward_hook(_forward_hook)

    output = model(image_tensor)
    predicted_class = output.argmax(dim=1).item()
    class_to_explain = target_class if target_class is not None else predicted_class

    model.zero_grad()
    score = output[0, class_to_explain]
    score.backward()

    activation = _stored["activation"]      # [1, 512, 7, 7] for ResNet18 at 224x224 input
    gradients = activation.grad

    weights = gradients.mean(dim=(2, 3), keepdim=True)
    weighted_sum = (weights * activation).sum(dim=1, keepdim=True)
    heatmap = F.relu(weighted_sum)

    heatmap = heatmap.squeeze().detach().cpu().numpy()
    if heatmap.max() > 0:
        heatmap = heatmap / heatmap.max()

    heatmap_tensor = torch.tensor(heatmap).unsqueeze(0).unsqueeze(0)
    heatmap_upsampled = F.interpolate(heatmap_tensor, size=(224, 224), mode="bilinear",
                                        align_corners=False)
    heatmap_upsampled = heatmap_upsampled.squeeze().numpy()

    handle.remove()
    return heatmap_upsampled, predicted_class


def generate_cam(model, image_tensor, target_class=None):
    """
    CAM using ResNet18's NATURAL structure -- no separate GAP-only model
    needed this time, since ResNet already ends layer4 -> avgpool -> fc.
    """
    handle = model.layer4.register_forward_hook(_forward_hook)

    with torch.no_grad():
        output = model(image_tensor)
        predicted_class = output.argmax(dim=1).item()
        class_to_explain = target_class if target_class is not None else predicted_class

        feature_maps = _stored["activation"][0]         # [512, 7, 7]
        class_weights = model.fc.weight[class_to_explain]  # [512]

        cam = torch.zeros(feature_maps.shape[1:])
        for i, w in enumerate(class_weights):
            cam += w * feature_maps[i]

        cam = F.relu(cam)
        cam = cam.numpy()
        if cam.max() > 0:
            cam = cam / cam.max()

    handle.remove()

    cam_tensor = torch.tensor(cam).unsqueeze(0).unsqueeze(0)
    cam_upsampled = F.interpolate(cam_tensor, size=(224, 224), mode="bilinear", align_corners=False)
    cam_upsampled = cam_upsampled.squeeze().numpy()

    return cam_upsampled, predicted_class


def explain_real_image(model, classes, image_path, save_prefix):
    image = Image.open(image_path).convert("RGB")
    image_tensor = preprocess_image(image)

    gradcam_heatmap, gradcam_pred = generate_gradcam(model, image_tensor)
    cam_heatmap, cam_pred = generate_cam(model, image_tensor)

    print(f"Grad-CAM predicted: {classes[gradcam_pred]}, CAM predicted: {classes[cam_pred]}")

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    display_image = image.resize((224, 224))

    axes[0].imshow(display_image)
    axes[0].set_title("Real cropped image")
    axes[0].axis("off")

    axes[1].imshow(display_image)
    axes[1].imshow(cam_heatmap, cmap="jet", alpha=0.5)
    axes[1].set_title(f"CAM (predicted={classes[cam_pred]})")
    axes[1].axis("off")

    axes[2].imshow(display_image)
    axes[2].imshow(gradcam_heatmap, cmap="jet", alpha=0.5)
    axes[2].set_title(f"Grad-CAM (predicted={classes[gradcam_pred]})")
    axes[2].axis("off")

    plt.tight_layout()
    out_path = f"{save_prefix}_real_explainability.png"
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved {out_path}")


if __name__ == "__main__":
    import sys
    if len(sys.argv) != 2:
        print("Usage: python real_explainability.py <path_to_one_real_cropped_image.jpg>")
        sys.exit(1)

    model, classes = load_real_model("real_classifier.pth", "real_classifier_classes.txt")
    explain_real_image(model, classes, sys.argv[1], save_prefix="sample")