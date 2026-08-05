"""
Day 4: trains SimpleCAMNet (the GAP-based architecture) on MNIST -- same
training recipe as Day 1's train_classifier.py, just a different model
class, because CAM needs this specific GAP->Linear structure.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from model_cam import SimpleCAMNet

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EPOCHS = 3
BATCH_SIZE = 64
LEARNING_RATE = 0.001


def main():
    print(f"Using device: {DEVICE}")
    transform = transforms.Compose([transforms.ToTensor()])

    train_dataset = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST(root="./data", train=False, download=True, transform=transform)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    model = SimpleCAMNet(num_classes=10).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.CrossEntropyLoss()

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
        avg_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch}/{EPOCHS} -- avg training loss: {avg_loss:.4f}")

    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            predicted = outputs.argmax(dim=1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)
    accuracy = 100 * correct / total
    print(f"\nTest accuracy: {accuracy:.2f}%")
    # Note: this simpler GAP-based model may land a point or two below
    # SimpleLeNet's accuracy -- expected, since GAP discards some spatial
    # detail that fc1/fc2 in the Day 1 model could otherwise use. Not a bug.

    torch.save(model.state_dict(), "simple_camnet.pth")
    print("Saved trained model to simple_camnet.pth")


if __name__ == "__main__":
    main()