# Mayank Polagoni
# CS 5330 - Project 5: Recognition using Deep Networks
# Training script: builds, trains, and saves a CNN for MNIST digit recognition

# import statements
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt


# CNN network class for MNIST digit recognition
class MyNetwork(nn.Module):
    # Initializes the network layers:
    # Conv(1->10, 5x5) -> MaxPool(2x2)+ReLU -> Conv(10->20, 5x5) -> Dropout(0.5)
    # -> MaxPool(2x2)+ReLU -> Flatten -> FC(320->50)+ReLU -> FC(50->10)+LogSoftmax
    def __init__(self):
        super(MyNetwork, self).__init__()
        self.conv1 = nn.Conv2d(1, 10, kernel_size=5)
        self.conv2 = nn.Conv2d(10, 20, kernel_size=5)
        self.conv2_drop = nn.Dropout2d(p=0.5)
        self.fc1 = nn.Linear(320, 50)
        self.fc2 = nn.Linear(50, 10)

    # Computes a forward pass through the network
    def forward(self, x):
        # Conv1 -> MaxPool -> ReLU
        x = F.relu(F.max_pool2d(self.conv1(x), 2))
        # Conv2 -> Dropout -> MaxPool -> ReLU
        x = F.relu(F.max_pool2d(self.conv2_drop(self.conv2(x)), 2))
        # Flatten: 20 channels * 4 * 4 = 320
        x = x.view(-1, 320)
        # FC1 -> ReLU
        x = F.relu(self.fc1(x))
        # FC2 -> LogSoftmax
        x = F.log_softmax(self.fc2(x), dim=1)
        return x


# Trains the network for one epoch, prints progress, returns avg loss and accuracy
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

        if batch_idx % 100 == 0:
            print(f"  Epoch {epoch} [{batch_idx * len(data)}/{len(train_loader.dataset)}"
                  f" ({100. * batch_idx / len(train_loader):.0f}%)]\tLoss: {loss.item():.6f}")

    avg_loss = total_loss / total
    accuracy = 100. * correct / total
    return avg_loss, accuracy


# Evaluates the network on a given data loader, returns avg loss and accuracy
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

    avg_loss = total_loss / len(test_loader.dataset)
    accuracy = 100. * correct / len(test_loader.dataset)
    return avg_loss, accuracy


# Plots the first six example digits from the test set as a 2x3 grid
def plot_first_six(test_dataset):
    fig, axes = plt.subplots(2, 3, figsize=(8, 5))
    for i, ax in enumerate(axes.flatten()):
        image, label = test_dataset[i]
        ax.imshow(image.squeeze(), cmap='gray')
        ax.set_title(f"Label: {label}")
        ax.axis('off')
    plt.suptitle("First 6 Test Set Examples")
    plt.tight_layout()
    plt.savefig("plot_first_six.png")
    plt.show()


# Plots training/testing loss and accuracy curves over epochs
def plot_training_curves(train_losses, test_losses, train_accs, test_accs):
    epochs = range(1, len(train_losses) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    ax1.plot(epochs, train_losses, 'b-o', label='Training Loss')
    ax1.plot(epochs, test_losses, 'r-o', label='Testing Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training and Testing Error')
    ax1.legend()
    ax1.grid(True)

    ax2.plot(epochs, train_accs, 'b-o', label='Training Accuracy')
    ax2.plot(epochs, test_accs, 'r-o', label='Testing Accuracy')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_title('Training and Testing Accuracy')
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    plt.savefig("plot_training_curves.png")
    plt.show()


# Main function: loads MNIST data, builds and trains the CNN, plots results, saves model
def main(argv):
    # hyperparameters
    n_epochs = 5
    batch_size = 64
    learning_rate = 0.01
    momentum = 0.5

    # device setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # data transforms - normalize to match MNIST distribution
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    # load MNIST training and test datasets
    train_dataset = torchvision.datasets.MNIST(
        root='./data', train=True, download=True, transform=transform
    )
    test_dataset = torchvision.datasets.MNIST(
        root='./data', train=False, download=True, transform=transform
    )

    # data loaders (test set is NOT shuffled so first six are always the same)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=1000, shuffle=False)

    # --- Task 1: Plot first six test examples ---
    # use un-normalized dataset so pixel values display correctly
    display_dataset = torchvision.datasets.MNIST(
        root='./data', train=False, download=True,
        transform=transforms.ToTensor()
    )
    plot_first_six(display_dataset)

    # --- Task 2: Build the network ---
    model = MyNetwork().to(device)
    optimizer = optim.SGD(model.parameters(), lr=learning_rate, momentum=momentum)
    print("\nNetwork architecture:")
    print(model)

    # --- Task 3: Train the model epoch by epoch ---
    train_losses, test_losses = [], []
    train_accs, test_accs = [], []

    for epoch in range(1, n_epochs + 1):
        print(f"\n--- Epoch {epoch}/{n_epochs} ---")
        train_loss, train_acc = train_network(model, device, train_loader, optimizer, epoch)
        test_loss, test_acc = test_network(model, device, test_loader)

        train_losses.append(train_loss)
        test_losses.append(test_loss)
        train_accs.append(train_acc)
        test_accs.append(test_acc)

        print(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        print(f"  Test  Loss: {test_loss:.4f}, Test  Acc: {test_acc:.2f}%")

    # plot training curves
    plot_training_curves(train_losses, test_losses, train_accs, test_accs)

    # --- Task 4: Save the trained model ---
    torch.save(model.state_dict(), 'mnist_model.pth')
    print("\nModel saved to mnist_model.pth")

    return


if __name__ == "__main__":
    main(sys.argv)
