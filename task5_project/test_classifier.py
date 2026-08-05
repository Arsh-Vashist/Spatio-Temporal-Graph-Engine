"""
Day 1: quick sanity check -- loads simple_lenet.pth and runs prediction on
10 test images, printing predicted vs actual labels. Confirms the saved
model file actually works before building anything else on top of it.
"""

import torch
from torchvision import datasets, transforms
from model import SimpleLeNet

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main():
    transform = transforms.Compose([transforms.ToTensor()])
    test_dataset = datasets.MNIST(root="./data", train=False, download=True, transform=transform)

    model = SimpleLeNet(num_classes=10).to(DEVICE)
    model.load_state_dict(torch.load("simple_lenet.pth", map_location=DEVICE))
    model.eval()

    print("Sample predictions (predicted vs actual):")
    correct = 0
    with torch.no_grad():
        for i in range(10):
            image, label = test_dataset[i]
            image_batch = image.unsqueeze(0).to(DEVICE)  # add batch dimension: [1,1,28,28]
            output = model(image_batch)
            predicted = output.argmax(dim=1).item()
            status = "OK" if predicted == label else "WRONG"
            correct += (predicted == label)
            print(f"  Sample {i}: predicted={predicted}, actual={label}  [{status}]")

    print(f"\n{correct}/10 correct on this small sample.")


if __name__ == "__main__":
    main()