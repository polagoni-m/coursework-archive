# Mayank Polagoni
# CS 5330 - Project 5: Recognition using Deep Networks
# Analysis script: examines network structure, visualizes filters and feature maps

# import statements
import sys
import torch
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np

# import the network class from the training file
from mnist_train import MyNetwork
import cv2


# Loads the saved model from file and sets it to eval mode
def load_model(model_path, device):
    model = MyNetwork().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    return model


# Prints the model structure and analyzes the first conv layer filters
def analyze_first_layer(model):
    # print model structure
    print("Model structure:")
    print(model)
    print()

    # get first layer weights
    weights = model.conv1.weight
    print(f"First layer weight shape: {weights.shape}")
    print(f"  10 filters, 1 input channel, 5x5 filter size\n")

    # print each filter's weights
    for i in range(10):
        print(f"Filter {i}:")
        print(weights[i, 0].detach().numpy().round(4))
        print()

    # visualize the 10 filters in a 3x4 grid (2 empty spots)
    fig, axes = plt.subplots(3, 4, figsize=(10, 7))
    for i in range(10):
        row = i // 4
        col = i % 4
        ax = axes[row, col]
        filter_data = weights[i, 0].detach().numpy()
        ax.imshow(filter_data)
        ax.set_title(f"Filter {i}")
        ax.set_xticks([])
        ax.set_yticks([])

    # hide the two empty subplots
    axes[2, 2].axis('off')
    axes[2, 3].axis('off')

    plt.suptitle("First Layer Conv1 Filters (5x5)")
    plt.tight_layout()
    plt.savefig("plot_filters.png")
    plt.show()


# Applies each of the 10 conv1 filters to the first training image using cv2.filter2D
def show_filter_effects(model):
    # load first training example (un-normalized for display)
    train_dataset = torchvision.datasets.MNIST(
        root='./data', train=True, download=True,
        transform=transforms.ToTensor()
    )
    image, label = train_dataset[0]
    img_np = image.squeeze().numpy()

    # get filter weights
    with torch.no_grad():
        weights = model.conv1.weight

    # apply each filter using cv2.filter2D and plot in 5x4 grid
    # columns: filter | filtered image (alternating)
    fig, axes = plt.subplots(5, 4, figsize=(12, 14))
    for i in range(10):
        row = i // 2
        col = (i % 2) * 2  # 0 or 2

        # get filter as numpy array
        filt = weights[i, 0].detach().numpy()

        # show the filter
        ax_filter = axes[row, col]
        ax_filter.imshow(filt, cmap='gray')
        ax_filter.set_title(f"Filter {i}")
        ax_filter.set_xticks([])
        ax_filter.set_yticks([])

        # apply filter using cv2.filter2D
        filtered = cv2.filter2D(img_np, -1, filt)

        # show the filtered image
        ax_result = axes[row, col + 1]
        ax_result.imshow(filtered, cmap='gray')
        ax_result.set_title(f"Filtered {i}")
        ax_result.set_xticks([])
        ax_result.set_yticks([])

    plt.suptitle(f"Conv1 Filters Applied to First Training Image (label: {label})", y=1.01)
    plt.tight_layout()
    plt.subplots_adjust(hspace=0.4, wspace=0.3)
    plt.savefig("plot_filter_effects.png", bbox_inches='tight')
    plt.show()


# Main function: loads model and runs analysis tasks
def main(argv):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_path = 'mnist_model.pth'

    model = load_model(model_path, device)

    # Task 2A: Analyze first layer filters
    analyze_first_layer(model)

    # Task 2B: Show effect of filters on first training example
    show_filter_effects(model)

    return


if __name__ == "__main__":
    main(sys.argv)