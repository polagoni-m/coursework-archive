# Mayank Polagoni
# CS 5330 - Project 5: Recognition using Deep Networks
# Extension: Replace first conv layer with Gabor filters, freeze it, retrain the rest

# import statements
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt

from mnist_train import MyNetwork


# Generates a single Gabor filter kernel as a numpy array
def make_gabor_kernel(ksize, sigma, theta, lambd, gamma, psi=0):
    half = ksize // 2
    y, x = np.mgrid[-half:half+1, -half:half+1].astype(np.float32)

    x_theta = x * np.cos(theta) + y * np.sin(theta)
    y_theta = -x * np.sin(theta) + y * np.cos(theta)

    gb = np.exp(-0.5 * (x_theta**2 + gamma**2 * y_theta**2) / sigma**2)
    gb *= np.cos(2 * np.pi * x_theta / lambd + psi)

    return gb


# Creates a bank of 10 Gabor filters with different orientations and frequencies
def create_gabor_bank(ksize=5):
    filters = []
    # 5 orientations x 2 frequencies = 10 filters
    orientations = [0, np.pi/5, 2*np.pi/5, 3*np.pi/5, 4*np.pi/5]
    frequencies = [3.0, 5.0]

    for lambd in frequencies:
        for theta in orientations:
            kernel = make_gabor_kernel(
                ksize=ksize, sigma=1.5, theta=theta,
                lambd=lambd, gamma=0.5
            )
            # normalize to zero mean, unit variance
            kernel = (kernel - kernel.mean()) / (kernel.std() + 1e-8)
            filters.append(kernel)

    return np.array(filters)


# Trains the network for one epoch, returns avg loss and accuracy
def train_network(model, device, train_loader, optimizer, epoch):
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss = F.nll_loss(output, target)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * data.size(0)
        pred = output.argmax(dim=1)
        correct += pred.eq(target).sum().item()
        total += data.size(0)

    return total_loss / total, 100. * correct / total


# Evaluates the network, returns avg loss and accuracy
def test_network(model, device, test_loader):
    model.eval()
    total_loss = 0
    correct = 0

    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            total_loss += F.nll_loss(output, target, reduction='sum').item()
            pred = output.argmax(dim=1)
            correct += pred.eq(target).sum().item()

    n = len(test_loader.dataset)
    return total_loss / n, 100. * correct / n


# Main function: creates Gabor bank, replaces conv1, freezes it, trains rest of network
def main(argv):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # create Gabor filter bank
    gabor_filters = create_gabor_bank(ksize=5)
    print(f"Created {len(gabor_filters)} Gabor filters")

    # visualize the Gabor filters
    fig, axes = plt.subplots(2, 5, figsize=(12, 5))
    for i, ax in enumerate(axes.flatten()):
        ax.imshow(gabor_filters[i], cmap='gray')
        ax.set_title(f"Gabor {i}")
        ax.set_xticks([])
        ax.set_yticks([])
    plt.suptitle("Gabor Filter Bank (5 orientations x 2 frequencies)")
    plt.tight_layout()
    plt.savefig("plot_gabor_filters.png")
    plt.show()

    # build the network
    model = MyNetwork().to(device)

    # replace conv1 weights with Gabor filters and freeze
    with torch.no_grad():
        gabor_tensor = torch.tensor(gabor_filters, dtype=torch.float32)
        gabor_tensor = gabor_tensor.unsqueeze(1)  # shape: (10, 1, 5, 5)
        model.conv1.weight.copy_(gabor_tensor)

    # freeze conv1 — only train the rest
    model.conv1.weight.requires_grad = False
    model.conv1.bias.requires_grad = False

    print("\nNetwork with Gabor first layer (frozen):")
    print(model)
    print(f"\nTrainable params: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    print(f"Frozen params: {sum(p.numel() for p in model.parameters() if not p.requires_grad):,}")

    # load MNIST data
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    train_dataset = torchvision.datasets.MNIST(root='./data', train=True, download=True, transform=transform)
    test_dataset = torchvision.datasets.MNIST(root='./data', train=False, download=True, transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=1000, shuffle=False)

    # train only the non-frozen parameters
    optimizer = optim.SGD(filter(lambda p: p.requires_grad, model.parameters()),
                          lr=0.01, momentum=0.5)

    n_epochs = 5
    train_losses, test_losses = [], []
    train_accs, test_accs = [], []

    for epoch in range(1, n_epochs + 1):
        train_loss, train_acc = train_network(model, device, train_loader, optimizer, epoch)
        test_loss, test_acc = test_network(model, device, test_loader)
        train_losses.append(train_loss)
        test_losses.append(test_loss)
        train_accs.append(train_acc)
        test_accs.append(test_acc)
        print(f"Epoch {epoch}: Train={train_acc:.2f}%, Test={test_acc:.2f}%")

    # plot training curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    ax1.plot(range(1, n_epochs+1), train_losses, 'b-o', label='Train Loss')
    ax1.plot(range(1, n_epochs+1), test_losses, 'r-o', label='Test Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Gabor Network: Training Error')
    ax1.legend()
    ax1.grid(True)

    ax2.plot(range(1, n_epochs+1), train_accs, 'b-o', label='Train Accuracy')
    ax2.plot(range(1, n_epochs+1), test_accs, 'r-o', label='Test Accuracy')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_title('Gabor Network: Accuracy')
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    plt.savefig("plot_gabor_training.png")
    plt.show()

    print(f"\nFinal: Train={train_accs[-1]:.2f}%, Test={test_accs[-1]:.2f}%")
    print("Compare with original CNN: ~98.2% test accuracy after 5 epochs")

    # show effect of Gabor filters on a sample digit
    sample, label = test_dataset[0]
    fig, axes = plt.subplots(2, 5, figsize=(12, 5))
    with torch.no_grad():
        for i, ax in enumerate(axes.flatten()):
            filt = gabor_filters[i]
            import cv2
            filtered = cv2.filter2D(sample.squeeze().numpy(), -1, filt)
            ax.imshow(filtered, cmap='gray')
            ax.set_title(f"Gabor {i}")
            ax.set_xticks([])
            ax.set_yticks([])
    plt.suptitle(f"Gabor Filter Effects on Test Digit (label: {label})")
    plt.tight_layout()
    plt.savefig("plot_gabor_effects.png")
    plt.show()

    return


if __name__ == "__main__":
    main(sys.argv)
