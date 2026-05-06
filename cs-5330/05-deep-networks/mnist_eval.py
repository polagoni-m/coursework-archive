# Mayank Polagoni
# CS 5330 - Project 5: Recognition using Deep Networks
# Evaluation script: loads trained model, tests on MNIST and custom handwritten digits

# import statements
import sys
import os
import torch
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
from PIL import Image
import matplotlib.pyplot as plt

# import the network class from the training file
from mnist_train import MyNetwork


# Loads the saved model from file and sets it to eval mode
def load_model(model_path, device):
    model = MyNetwork().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    return model


# Runs the model on the first 10 test examples, prints outputs, and plots first 9
def evaluate_test_set(model, device):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    test_dataset = torchvision.datasets.MNIST(
        root='./data', train=False, download=True, transform=transform
    )
    # un-normalized copy for display
    display_dataset = torchvision.datasets.MNIST(
        root='./data', train=False, download=True,
        transform=transforms.ToTensor()
    )

    print("First 10 test examples:")
    print("-" * 80)
    print(f"{'Index':<6} {'Output Values':<65} {'Pred':<5} {'Label':<5}")
    print("-" * 80)

    predictions = []

    with torch.no_grad():
        for i in range(10):
            image, label = test_dataset[i]
            image = image.unsqueeze(0).to(device)
            output = model(image)
            # convert log_softmax output to readable values
            values = output.squeeze().cpu().numpy()
            pred = values.argmax()
            predictions.append(pred)

            # format output values to 2 decimal places
            vals_str = " ".join([f"{v:6.2f}" for v in values])
            print(f"{i:<6} {vals_str}  {pred:<5} {label:<5}")

    print("-" * 80)

    # plot first 9 digits as 3x3 grid with predictions
    fig, axes = plt.subplots(3, 3, figsize=(8, 8))
    for i, ax in enumerate(axes.flatten()):
        image, label = display_dataset[i]
        ax.imshow(image.squeeze(), cmap='gray')
        ax.set_title(f"Pred: {predictions[i]}")
        ax.axis('off')
    plt.suptitle("First 9 Test Digits with Predictions")
    plt.tight_layout()
    plt.savefig("plot_predictions.png")
    plt.show()


# Preprocesses a single digit image to match MNIST style:
# grayscale, invert, threshold, center, resize to 28x28, normalize
def preprocess_digit(filepath):
    import numpy as np

    # load and convert to grayscale
    img = Image.open(filepath).convert('L')

    # convert to numpy array
    img_np = np.array(img, dtype=np.float32)

    # separate digit (dark ink) from background (light paper + dark table edges)
    # the digit ink is the darkest thing on the paper, but the table can also be dark
    # strategy: the paper is the brightest large region; ink is much darker than paper

    # use adaptive approach: find paper brightness (high end of histogram)
    # sort pixel values - the top 50% are likely paper
    sorted_vals = np.sort(img_np.flatten())
    paper_level = sorted_vals[int(len(sorted_vals) * 0.75)]  # 75th percentile = paper

    # anything darker than 60% of paper brightness could be ink or table
    # but table edges tend to be at the borders, ink tends to be in the center
    # simple approach: treat anything brighter than ink_threshold as background
    ink_threshold = paper_level * 0.55

    # create binary mask: True = likely ink (dark pixels well below paper level)
    ink_mask = img_np < ink_threshold

    # clean borders: zero out a 5% border to remove table edges
    h, w = img_np.shape
    border = max(int(min(h, w) * 0.05), 2)
    border_mask = np.ones_like(ink_mask)
    border_mask[:border, :] = False
    border_mask[-border:, :] = False
    border_mask[:, :border] = False
    border_mask[:, -border:] = False
    ink_mask = ink_mask & border_mask

    # invert: MNIST is white digit on black background
    img_np = 255.0 - img_np

    # zero out everything that's not ink
    img_np[~ink_mask] = 0

    # boost contrast: stretch remaining values to full 0-255 range
    if img_np.max() > 0:
        img_np = img_np / img_np.max() * 255.0

    # find bounding box of the digit (non-zero pixels)
    rows = np.any(img_np > 0, axis=1)
    cols = np.any(img_np > 0, axis=0)
    if rows.any() and cols.any():
        rmin, rmax = np.where(rows)[0][[0, -1]]
        cmin, cmax = np.where(cols)[0][[0, -1]]

        # crop to bounding box
        digit_crop = img_np[rmin:rmax+1, cmin:cmax+1]
    else:
        digit_crop = img_np

    # make it square by padding the shorter side
    h, w = digit_crop.shape
    if h > w:
        pad = (h - w) // 2
        digit_crop = np.pad(digit_crop, ((0, 0), (pad, h - w - pad)), mode='constant')
    elif w > h:
        pad = (w - h) // 2
        digit_crop = np.pad(digit_crop, ((pad, w - h - pad), (0, 0)), mode='constant')

    # add padding around the digit (MNIST digits have ~4px margin)
    pad_size = max(digit_crop.shape) // 4
    digit_crop = np.pad(digit_crop, pad_size, mode='constant')

    # resize to 28x28 using PIL for good interpolation
    digit_img = Image.fromarray(digit_crop.astype(np.uint8))
    digit_img = digit_img.resize((28, 28), Image.LANCZOS)

    # convert to tensor and normalize to 0-1
    img_tensor = transforms.ToTensor()(digit_img)

    # normalize with MNIST mean and std
    img_tensor = transforms.Normalize((0.1307,), (0.3081,))(img_tensor)

    return img_tensor


# Loads custom handwritten digit images, preprocesses them, and runs through network
def test_custom_digits(model, device, image_dir):
    results = []

    # look for files named 0.png through 9.png (or .jpg)
    for digit in range(10):
        filepath = None
        for ext in ['png', 'jpg', 'jpeg', 'bmp']:
            candidate = os.path.join(image_dir, f"{digit}.{ext}")
            if os.path.exists(candidate):
                filepath = candidate
                break

        if filepath is None:
            print(f"Warning: no image found for digit {digit}")
            continue

        # preprocess to match MNIST style
        img_tensor = preprocess_digit(filepath)

        with torch.no_grad():
            output = model(img_tensor.unsqueeze(0).to(device))
            pred = output.argmax(dim=1).item()

        results.append((digit, pred, img_tensor))
        print(f"Digit {digit}: Predicted = {pred} {'✓' if pred == digit else '✗'}")

    # plot all custom digits with predictions
    if results:
        n = len(results)
        cols = min(5, n)
        rows = (n + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(2.5 * cols, 3 * rows))
        if rows == 1:
            axes = [axes] if cols == 1 else axes
        else:
            axes = axes.flatten()

        for i, (digit, pred, tensor) in enumerate(results):
            ax = axes[i] if isinstance(axes, list) else axes[i]
            # undo normalization for display
            display_img = tensor.squeeze() * 0.3081 + 0.1307
            ax.imshow(display_img, cmap='gray')
            ax.set_title(f"True: {digit}, Pred: {pred}")
            ax.axis('off')

        # hide unused subplots
        for j in range(len(results), len(axes) if hasattr(axes, '__len__') else 0):
            axes[j].axis('off')

        plt.suptitle("Custom Handwritten Digits")
        plt.tight_layout()
        plt.savefig("plot_custom_digits.png")
        plt.show()

    correct = sum(1 for d, p, _ in results if d == p)
    print(f"\nCustom digits accuracy: {correct}/{len(results)}")


# Main function: loads model and runs evaluation tasks
def main(argv):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_path = 'mnist_model.pth'

    if not os.path.exists(model_path):
        print(f"Error: model file '{model_path}' not found. Run train_mnist.py first.")
        sys.exit(1)

    model = load_model(model_path, device)
    print(f"Model loaded from {model_path}\n")

    # Task 1: evaluate on first 10 test examples
    evaluate_test_set(model, device)

    # Task 2: test on custom handwritten digits (if directory provided)
    if len(argv) > 1:
        image_dir = argv[1]
        if os.path.isdir(image_dir):
            print(f"\nTesting custom digits from: {image_dir}")
            test_custom_digits(model, device, image_dir)
        else:
            print(f"Error: directory '{image_dir}' not found")
    else:
        print("\nTo test custom digits, run: python evaluate_mnist.py <image_directory>")
        print("  Images should be named 0.png, 1.png, ..., 9.png")

    return


if __name__ == "__main__":
    main(sys.argv)