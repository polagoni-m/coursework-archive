# Mayank Polagoni
# CS 5330 - Project 5: Recognition using Deep Networks
# Extension: Load a pre-trained network and analyze its first two conv layers

# import statements
import sys
import torch
import torchvision
import torchvision.models as models
import matplotlib.pyplot as plt
import numpy as np


# Visualizes filters from a given conv layer weight tensor
def visualize_filters(weights, layer_name, max_filters=16):
    n_filters = min(weights.shape[0], max_filters)
    n_channels = weights.shape[1]

    cols = 4
    rows = (n_filters + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3 * rows))
    axes = np.array(axes).flatten()

    for i in range(n_filters):
        filt = weights[i].detach().cpu().numpy()
        # if multi-channel, average across channels for visualization
        if n_channels > 1:
            filt = filt.mean(axis=0)
        else:
            filt = filt.squeeze()

        axes[i].imshow(filt, cmap='viridis')
        axes[i].set_title(f"Filter {i}")
        axes[i].set_xticks([])
        axes[i].set_yticks([])

    for j in range(n_filters, len(axes)):
        axes[j].axis('off')

    plt.suptitle(f"{layer_name} Filters ({weights.shape})")
    plt.tight_layout()
    plt.savefig(f"plot_pretrained_{layer_name}.png", bbox_inches='tight')
    plt.show()


# Main function: loads ResNet18 and visualizes first two conv layers
def main(argv):
    print("Loading pre-trained ResNet18...")
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.eval()

    print("\nResNet18 structure (first few layers):")
    for name, module in list(model.named_children())[:5]:
        print(f"  {name}: {module}")

    # Layer 1: conv1 (7x7, 3 input channels -> 64 filters)
    conv1_weights = model.conv1.weight
    print(f"\nconv1 weight shape: {conv1_weights.shape}")
    print("  64 filters, 3 input channels (RGB), 7x7 filter size")
    visualize_filters(conv1_weights, "conv1_resnet18", max_filters=16)

    # Layer 2: first conv in layer1[0] (3x3, 64 -> 64)
    conv2_weights = model.layer1[0].conv1.weight
    print(f"\nlayer1[0].conv1 weight shape: {conv2_weights.shape}")
    print("  64 filters, 64 input channels, 3x3 filter size")
    visualize_filters(conv2_weights, "layer1_conv1_resnet18", max_filters=16)

    # compare with our MNIST network
    print("\n--- Comparison with MNIST CNN ---")
    print("MNIST conv1: 10 filters, 1 channel, 5x5")
    print("ResNet conv1: 64 filters, 3 channels, 7x7")
    print("\nResNet's first layer learns oriented edge detectors, color blob")
    print("detectors, and gradient filters — similar patterns to classical")
    print("computer vision filters like Gabor and Sobel, but learned from data.")
    print("Our MNIST filters are simpler because the task is simpler (grayscale,")
    print("28x28 digits vs full color natural images).")

    return


if __name__ == "__main__":
    main(sys.argv)
