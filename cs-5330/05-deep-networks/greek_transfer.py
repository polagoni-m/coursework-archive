# Mayank Polagoni
# CS 5330 - Project 5: Recognition using Deep Networks
# Transfer learning: retrain MNIST network to classify Greek letters (alpha, beta, gamma)

# import statements
import sys
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
import torchvision.transforms
import torchvision.transforms.functional
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

# import the network class from the training file
from mnist_train import MyNetwork


# Greek data set transform: RGB -> grayscale, scale, crop to 28x28, invert
class GreekTransform:
    def __init__(self):
        pass

    def __call__(self, x):
        x = torchvision.transforms.functional.rgb_to_grayscale(x)
        x = torchvision.transforms.functional.affine(x, 0, (0, 0), 36/128, 0)
        x = torchvision.transforms.functional.center_crop(x, (28, 28))
        return torchvision.transforms.functional.invert(x)


# Loads the pre-trained MNIST model, freezes weights, replaces last layer with 3 outputs
def setup_transfer_model(model_path, device):
    model = MyNetwork().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))

    # freeze all parameters
    for param in model.parameters():
        param.requires_grad = False

    # replace the last layer with a new one for 3 classes (alpha, beta, gamma)
    model.fc2 = nn.Linear(50, 3).to(device)

    print("Modified network for Greek letters:")
    print(model)
    print()

    return model


# Trains the model on Greek letters for one epoch, returns average loss
def train_greek(model, device, train_loader, optimizer):
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for data, target in train_loader:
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

    avg_loss = total_loss / total
    accuracy = 100. * correct / total
    return avg_loss, accuracy


# Tests custom Greek letter images against the trained model
def test_custom_greek(model, device, image_dir):
    # class names matching ImageFolder ordering (alphabetical)
    class_names = ['alpha', 'beta', 'gamma']

    transform = torchvision.transforms.Compose([
        torchvision.transforms.ToTensor(),
        GreekTransform(),
        torchvision.transforms.Normalize((0.1307,), (0.3081,))
    ])

    results = []

    # look for images in the directory
    for filename in sorted(os.listdir(image_dir)):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
            filepath = os.path.join(image_dir, filename)
            img = Image.open(filepath).convert('RGB')
            img_tensor = transform(img)

            with torch.no_grad():
                output = model(img_tensor.unsqueeze(0).to(device))
                pred = output.argmax(dim=1).item()
                probs = torch.exp(output).squeeze().cpu().numpy()

            results.append((filename, class_names[pred], probs, img_tensor))
            print(f"{filename}: Predicted = {class_names[pred]} "
                  f"(alpha={probs[0]:.3f}, beta={probs[1]:.3f}, gamma={probs[2]:.3f})")

    # plot results
    if results:
        n = len(results)
        cols = min(4, n)
        rows = (n + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3.5 * rows))
        if rows == 1 and cols == 1:
            axes = np.array([axes])
        axes = np.array(axes).flatten()

        for i, (fname, pred_name, probs, tensor) in enumerate(results):
            display_img = tensor.squeeze() * 0.3081 + 0.1307
            axes[i].imshow(display_img, cmap='gray')
            axes[i].set_title(f"Pred: {pred_name}")
            axes[i].set_xticks([])
            axes[i].set_yticks([])

        for j in range(len(results), len(axes)):
            axes[j].axis('off')

        plt.suptitle("Custom Greek Letter Predictions")
        plt.tight_layout()
        plt.savefig("plot_custom_greek.png", bbox_inches='tight')
        plt.show()


# Main function: sets up transfer learning, trains on Greek letters, tests custom images
def main(argv):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_path = 'mnist_model.pth'
    training_set_path = 'greek_train'  # folder containing alpha/, beta/, gamma/ subfolders

    # set random seed for reproducibility
    torch.manual_seed(42)

    greek_model_path = 'greek_model.pth'

    # if a custom image directory is provided AND a saved model exists, just test
    if len(argv) > 1 and os.path.exists(greek_model_path):
        model = MyNetwork().to(device)
        model.fc2 = nn.Linear(50, 3).to(device)
        model.load_state_dict(torch.load(greek_model_path, map_location=device))
        model.eval()
        print("Loaded saved Greek model from greek_model.pth\n")

        image_dir = argv[1]
        if os.path.isdir(image_dir):
            print(f"Testing custom Greek letters from: {image_dir}")
            test_custom_greek(model, device, image_dir)
        else:
            print(f"Error: directory '{image_dir}' not found")
        return

    # otherwise, train the model
    model = setup_transfer_model(model_path, device)

    # create Greek letter data loader
    greek_train = DataLoader(
        torchvision.datasets.ImageFolder(
            training_set_path,
            transform=torchvision.transforms.Compose([
                torchvision.transforms.ToTensor(),
                GreekTransform(),
                torchvision.transforms.Normalize((0.1307,), (0.3081,))
            ])
        ),
        batch_size=5,
        shuffle=True
    )

    # train only the last layer
    optimizer = optim.SGD(model.fc2.parameters(), lr=0.01, momentum=0.5)

    # train for multiple epochs
    n_epochs = 50
    losses = []
    accuracies = []

    for epoch in range(1, n_epochs + 1):
        loss, acc = train_greek(model, device, greek_train, optimizer)
        losses.append(loss)
        accuracies.append(acc)
        if epoch % 5 == 0 or acc == 100.0:
            print(f"Epoch {epoch}: Loss = {loss:.4f}, Accuracy = {acc:.1f}%")
        if acc == 100.0 and loss < 0.01:
            print(f"Reached perfect accuracy at epoch {epoch}")
            break

    # plot training error
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    ax1.plot(range(1, len(losses) + 1), losses, 'b-o', markersize=3)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training Error')
    ax1.grid(True)

    ax2.plot(range(1, len(accuracies) + 1), accuracies, 'r-o', markersize=3)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_title('Training Accuracy')
    ax2.grid(True)

    plt.tight_layout()
    plt.savefig("plot_greek_training.png")
    plt.show()

    # save the Greek letter model
    torch.save(model.state_dict(), 'greek_model.pth')
    print("\nGreek model saved to greek_model.pth")

    print("\nTo test custom Greek letters, run: python greek_transfer.py <image_directory>")

    return


if __name__ == "__main__":
    main(sys.argv)