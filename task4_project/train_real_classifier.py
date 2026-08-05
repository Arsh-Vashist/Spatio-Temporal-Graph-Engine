"""
train_real_classifier.py
---------------------------
Day 3, part 2 (Part 4): fine-tunes a PRETRAINED ResNet18 on the real
dataset built by build_real_dataset.py + split_dataset.py.

WHY PRETRAINED, NOT FROM SCRATCH: with ~30 classes and ~102 total images
(some classes with just 1-2 examples), training a CNN from scratch (like
SimpleLeNet on MNIST) would badly overfit -- it would essentially
memorize these specific images rather than learn anything general.
ResNet18 pretrained on ImageNet already knows general visual features
(edges, textures, shapes); only its final layer is retrained here, which
is dramatically more sample-efficient.

BONUS: ResNet18 already ends in Global Average Pooling -> one Linear
layer -- exactly the structure CAM requires. This is the SAME model
Day 4 will use for both Grad-CAM and CAM, unlike the MNIST placeholder
phase which needed two separate architectures.

Handles the real class imbalance (A: 21 examples vs six classes with 1)
via a class-weighted loss, and reports PER-CLASS accuracy, explicitly
excluding classes with zero test examples from any accuracy claim.
"""

import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EPOCHS = 20
BATCH_SIZE = 8  # small on purpose -- this is a small dataset
LEARNING_RATE = 0.001

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def build_transforms():
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomRotation(10),  # small rotation only -- letters are NOT symmetric,
                                          # large rotations could make them ambiguous too
        # NOTE: RandomHorizontalFlip deliberately NOT used -- most classes here are
        # letters/digits (A, S, M, B, ... 1-6, 9), and flipping these produces images
        # that don't represent real handwriting (a mirrored "F" isn't a valid "F").
        # Safe to re-add ONLY for a flip-invariant subset (e.g. circle/square shapes)
        # if you ever want to augment those classes specifically.
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return train_transform, test_transform


def build_model(num_classes):
    """
    Loads pretrained ResNet18, freezes everything except the final layer,
    and replaces that final layer to match our real number of classes.
    """
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    for param in model.parameters():
        param.requires_grad = False  # freeze the pretrained backbone

    num_features = model.fc.in_features
    model.fc = nn.Linear(num_features, num_classes)  # this layer IS trainable (fresh, not frozen)
    return model.to(DEVICE)


def compute_class_weights(dataset):
    """
    Inverse-frequency class weights -- prevents the 21-example 'A' class
    from dominating training at the expense of the 1-2 example classes.
    """
    counts = torch.zeros(len(dataset.classes))
    for _, label in dataset.samples:
        counts[label] += 1
    weights = 1.0 / counts.clamp(min=1)
    weights = weights / weights.sum() * len(counts)  # normalize so avg weight ~1
    return weights.to(DEVICE)


def train(train_folder, test_folder):
    train_transform, test_transform = build_transforms()

    # allow_empty=True is required here: the 6 singleton classes (F, O, P, Q,
    # T, Y) have EMPTY test/ subfolders by design (nothing to hold out from
    # a class with only 1 example) -- without this flag, torchvision refuses
    # to load a dataset containing any empty class folder at all.
    train_dataset = datasets.ImageFolder(train_folder, transform=train_transform, allow_empty=True)
    test_dataset = datasets.ImageFolder(test_folder, transform=test_transform, allow_empty=True)

    print(f"Classes: {train_dataset.classes}")
    print(f"Train images: {len(train_dataset)}, Test images: {len(test_dataset)}")

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    model = build_model(num_classes=len(train_dataset.classes))
    class_weights = compute_class_weights(train_dataset)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(model.fc.parameters(), lr=LEARNING_RATE)  # only fc is trainable

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch}/{EPOCHS} -- avg loss: {total_loss / len(train_loader):.4f}")

    # --- Per-class evaluation, explicitly excluding zero-test-example classes ---
    model.eval()
    class_correct = torch.zeros(len(train_dataset.classes))
    class_total = torch.zeros(len(train_dataset.classes))

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            predicted = outputs.argmax(dim=1)
            for label, pred in zip(labels, predicted):
                class_total[label] += 1
                if label == pred:
                    class_correct[label] += 1

    print(f"\n=== PER-CLASS RESULTS ===")
    evaluated_classes = []
    for i, cls_name in enumerate(train_dataset.classes):
        if class_total[i] == 0:
            print(f"  {cls_name}: NO TEST DATA -- excluded from accuracy (train-only class)")
            continue
        acc = class_correct[i] / class_total[i]
        print(f"  {cls_name}: {int(class_correct[i])}/{int(class_total[i])} correct ({acc:.1%})")
        evaluated_classes.append(cls_name)

    overall_correct = class_correct.sum()
    overall_total = class_total.sum()
    print(f"\nOverall (across {len(evaluated_classes)} classes WITH test data): "
          f"{int(overall_correct)}/{int(overall_total)} = {(overall_correct/overall_total):.1%}")
    print(f"({len(train_dataset.classes) - len(evaluated_classes)} class(es) had no test data "
          f"and are excluded from this number.)")

    torch.save(model.state_dict(), "real_classifier.pth")
    with open("real_classifier_classes.txt", "w") as f:
        f.write("\n".join(train_dataset.classes))
    print(f"\nSaved model to real_classifier.pth")
    print(f"Saved class list to real_classifier_classes.txt (needed to interpret model outputs later)")


if __name__ == "__main__":
    import sys
    if len(sys.argv) != 3:
        print("Usage: python train_real_classifier.py <train_folder> <test_folder>")
        sys.exit(1)
    train(sys.argv[1], sys.argv[2])