"""
Day 1: trains SimpleLeNet on MNIST as a placeholder for Task 2's real
classifier. MNIST digits (0-9) stand in for the project's real
alphabet/digit dataset -- close enough (small grayscale images, simple
classes) to prove the explainability mechanisms (Days 2-5) work, before
Task 2's real trained model exists.

Only 3 training epochs -- this is intentionally NOT about achieving
state-of-the-art accuracy, only about having a genuinely-trained, working
classifier to explain. LeNet-scale models on MNIST typically reach ~97-99%
test accuracy even with this few epochs.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from model import SimpleLeNet

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EPOCHS = 3
BATCH_SIZE = 64
LEARNING_RATE = 0.001


def main():
    print(f"Using device: {DEVICE}")
    transform = transforms.Compose([transforms.ToTensor()])

    print("Downloading/loading MNIST (only happens once, cached in ./data)...")
    train_dataset = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST(root="./data", train=False, download=True, transform=transform)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    model = SimpleLeNet(num_classes=10).to(DEVICE)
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

    # Quick accuracy check -- confirms the model actually learned something
    # real, not just that training ran without crashing.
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

    torch.save(model.state_dict(), "simple_lenet.pth")
    print("Saved trained model to simple_lenet.pth")


if __name__ == "__main__":
    main()