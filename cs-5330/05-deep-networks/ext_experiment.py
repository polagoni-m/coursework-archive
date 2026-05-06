# Mayank Polagoni
# CS 5330 - Project 5: Recognition using Deep Networks
# Extension: Evaluate 2 more dimensions — dropout rate and patch size/stride

# import statements
import sys
import time
import csv
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np

from mnist_transformer import NetConfig, NetTransformer


# Trains for one epoch, returns avg loss and accuracy
def train_one_epoch(model, device, train_loader, optimizer):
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

    return total_loss / total, 100. * correct / total


# Evaluates the model, returns avg loss and accuracy
def evaluate(model, device, test_loader):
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


# Runs a single experiment, returns best test accuracy and training time
def run_experiment(config, train_loader, test_loader, device):
    torch.manual_seed(config.seed)
    model = NetTransformer(config).to(device)
    model._init_parameters()
    optimizer = optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)

    best_acc = 0
    best_epoch = 0
    start_time = time.time()

    for epoch in range(1, config.epochs + 1):
        train_loss, train_acc = train_one_epoch(model, device, train_loader, optimizer)
        test_loss, test_acc = evaluate(model, device, test_loader)
        if test_acc > best_acc:
            best_acc = test_acc
            best_epoch = epoch
        print(f"    Epoch {epoch}/{config.epochs}: "
              f"Train={train_acc:.1f}%, Test={test_acc:.1f}% (best={best_acc:.1f}%)")

    elapsed = time.time() - start_time
    return best_acc, best_epoch, elapsed


# Main function: runs experiments on dropout and patch_size/stride
def main(argv):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}\n")

    # load Fashion MNIST
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.2860,), (0.3530,))
    ])
    train_dataset = torchvision.datasets.FashionMNIST(root='./data', train=True, download=True, transform=transform)
    test_dataset = torchvision.datasets.FashionMNIST(root='./data', train=False, download=True, transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=1000, shuffle=False)

    results = []
    epochs_per_run = 10

    # use best config from previous experiment as baseline
    best_depth = 4
    best_embed = 96
    best_heads = 16

    # --- Dimension 4: Dropout rate ---
    print("=" * 60)
    print("DIMENSION 4: Varying dropout rate")
    print(f"  Fixed: depth={best_depth}, embed_dim={best_embed}, num_heads={best_heads}")
    print("=" * 60)

    dropout_values = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5]
    best_dropout = 0.1
    best_dropout_acc = 0

    for dropout in dropout_values:
        config = NetConfig(
            name=f'dropout_{dropout}',
            dataset='fashion_mnist',
            depth=best_depth,
            embed_dim=best_embed,
            num_heads=best_heads,
            mlp_dim=best_embed * 2,
            dropout=dropout,
            epochs=epochs_per_run,
            device=str(device),
        )
        print(f"\n  dropout={dropout}")
        acc, ep, elapsed = run_experiment(config, train_loader, test_loader, device)
        results.append({
            'phase': 'dropout', 'value': dropout,
            'best_acc': acc, 'best_epoch': ep, 'time': elapsed
        })
        if acc > best_dropout_acc:
            best_dropout_acc = acc
            best_dropout = dropout

    print(f"\n  Best dropout: {best_dropout} ({best_dropout_acc:.2f}%)")

    # --- Dimension 5: Patch size and stride ---
    print("\n" + "=" * 60)
    print("DIMENSION 5: Varying patch_size and stride")
    print(f"  Fixed: depth={best_depth}, embed_dim={best_embed}, num_heads={best_heads}, dropout={best_dropout}")
    print("=" * 60)

    # (patch_size, stride) pairs
    patch_configs = [
        (4, 4),   # non-overlapping small patches
        (4, 2),   # overlapping small patches (default)
        (7, 7),   # non-overlapping large patches
        (7, 4),   # overlapping large patches
        (7, 2),   # heavily overlapping large patches
        (3, 1),   # very small, very overlapping
    ]
    best_patch = (4, 2)
    best_patch_acc = 0

    for patch_size, stride in patch_configs:
        config = NetConfig(
            name=f'patch_{patch_size}_stride_{stride}',
            dataset='fashion_mnist',
            depth=best_depth,
            embed_dim=best_embed,
            num_heads=best_heads,
            mlp_dim=best_embed * 2,
            dropout=best_dropout,
            patch_size=patch_size,
            stride=stride,
            epochs=epochs_per_run,
            device=str(device),
        )
        print(f"\n  patch_size={patch_size}, stride={stride}")
        acc, ep, elapsed = run_experiment(config, train_loader, test_loader, device)
        results.append({
            'phase': 'patch', 'value': f"{patch_size}/{stride}",
            'best_acc': acc, 'best_epoch': ep, 'time': elapsed
        })
        if acc > best_patch_acc:
            best_patch_acc = acc
            best_patch = (patch_size, stride)

    print(f"\n  Best patch config: size={best_patch[0]}, stride={best_patch[1]} ({best_patch_acc:.2f}%)")

    # --- Save results ---
    with open('experiment_ext_results.csv', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['phase', 'value', 'best_acc', 'best_epoch', 'time'])
        writer.writeheader()
        writer.writerows(results)
    print("\nResults saved to experiment_ext_results.csv")

    # --- Plot results ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Dropout
    d4 = [r for r in results if r['phase'] == 'dropout']
    ax1.plot([r['value'] for r in d4], [r['best_acc'] for r in d4], 'm-o')
    ax1.set_xlabel('Dropout Rate')
    ax1.set_ylabel('Best Test Accuracy (%)')
    ax1.set_title('Effect of Dropout Rate')
    ax1.grid(True)

    # Patch size/stride
    d5 = [r for r in results if r['phase'] == 'patch']
    x_labels = [r['value'] for r in d5]
    ax2.bar(x_labels, [r['best_acc'] for r in d5], color='teal')
    ax2.set_xlabel('Patch Size / Stride')
    ax2.set_ylabel('Best Test Accuracy (%)')
    ax2.set_title('Effect of Patch Size & Stride')
    ax2.grid(True, axis='y')

    plt.suptitle('Fashion MNIST Transformer: Additional Dimensions')
    plt.tight_layout()
    plt.savefig("plot_experiment_ext.png", bbox_inches='tight')
    plt.show()

    # Summary
    print("\n" + "=" * 60)
    print("ADDITIONAL EXPERIMENT SUMMARY")
    print("=" * 60)
    print(f"Best dropout: {best_dropout} ({best_dropout_acc:.2f}%)")
    print(f"Best patch: size={best_patch[0]}, stride={best_patch[1]} ({best_patch_acc:.2f}%)")
    print(f"Total additional experiments: {len(results)}")

    return


if __name__ == "__main__":
    main(sys.argv)
