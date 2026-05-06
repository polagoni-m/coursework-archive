# Mayank Polagoni
# CS 5330 - Project 5: Recognition using Deep Networks
# Experiment: evaluate transformer performance on Fashion MNIST across 3 dimensions
# Dimensions: (1) depth (num transformer layers), (2) embed_dim, (3) num_heads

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

# import transformer classes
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


# Runs a single experiment with given config, returns best test accuracy and training time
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


# Counts total trainable parameters in the model
def count_params(config, device):
    torch.manual_seed(0)
    model = NetTransformer(config).to(device)
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# Main function: runs the full experiment grid
def main(argv):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}\n")

    # load Fashion MNIST
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.2860,), (0.3530,))
    ])

    train_dataset = torchvision.datasets.FashionMNIST(
        root='./data', train=True, download=True, transform=transform
    )
    test_dataset = torchvision.datasets.FashionMNIST(
        root='./data', train=False, download=True, transform=transform
    )

    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=1000, shuffle=False)

    # ========================================================
    # Experiment dimensions (linear search strategy):
    #
    # Dimension 1: depth (number of transformer layers)
    #   Values: [1, 2, 4, 6, 8]
    #   Hold: embed_dim=48, num_heads=8
    #
    # Dimension 2: embed_dim (embedding dimension)
    #   Values: [16, 32, 48, 64, 96]
    #   Hold: depth=best_from_dim1, num_heads=8
    #   Note: embed_dim must be divisible by num_heads
    #
    # Dimension 3: num_heads (attention heads)
    #   Values: [1, 2, 4, 8, 16]
    #   Hold: depth=best_from_dim1, embed_dim=best_from_dim2
    #   Note: embed_dim must be divisible by num_heads
    # ========================================================

    results = []
    epochs_per_run = 10  # enough to see trends, keeps total time reasonable

    # --- Phase 1: Vary depth ---
    print("=" * 60)
    print("PHASE 1: Varying depth (num transformer layers)")
    print("  Fixed: embed_dim=48, num_heads=8")
    print("=" * 60)

    depth_values = [1, 2, 4, 6, 8]
    best_depth = 4
    best_depth_acc = 0

    for depth in depth_values:
        config = NetConfig(
            name=f'depth_{depth}',
            dataset='fashion_mnist',
            depth=depth,
            embed_dim=48,
            num_heads=8,
            epochs=epochs_per_run,
            device=str(device),
        )
        params = count_params(config, device)
        print(f"\n  depth={depth}, params={params:,}")

        acc, ep, elapsed = run_experiment(config, train_loader, test_loader, device)
        results.append({
            'phase': 'depth', 'depth': depth, 'embed_dim': 48,
            'num_heads': 8, 'best_acc': acc, 'best_epoch': ep,
            'time': elapsed, 'params': params
        })

        if acc > best_depth_acc:
            best_depth_acc = acc
            best_depth = depth

    print(f"\n  Best depth: {best_depth} ({best_depth_acc:.2f}%)")

    # --- Phase 2: Vary embed_dim ---
    print("\n" + "=" * 60)
    print(f"PHASE 2: Varying embed_dim")
    print(f"  Fixed: depth={best_depth}, num_heads=8")
    print("=" * 60)

    embed_values = [16, 32, 48, 64, 96]
    best_embed = 48
    best_embed_acc = 0

    for embed_dim in embed_values:
        config = NetConfig(
            name=f'embed_{embed_dim}',
            dataset='fashion_mnist',
            depth=best_depth,
            embed_dim=embed_dim,
            num_heads=8,
            mlp_dim=embed_dim * 2,  # scale MLP proportionally
            epochs=epochs_per_run,
            device=str(device),
        )
        params = count_params(config, device)
        print(f"\n  embed_dim={embed_dim}, mlp_dim={embed_dim * 2}, params={params:,}")

        acc, ep, elapsed = run_experiment(config, train_loader, test_loader, device)
        results.append({
            'phase': 'embed_dim', 'depth': best_depth, 'embed_dim': embed_dim,
            'num_heads': 8, 'best_acc': acc, 'best_epoch': ep,
            'time': elapsed, 'params': params
        })

        if acc > best_embed_acc:
            best_embed_acc = acc
            best_embed = embed_dim

    print(f"\n  Best embed_dim: {best_embed} ({best_embed_acc:.2f}%)")

    # --- Phase 3: Vary num_heads ---
    # filter to values that divide best_embed evenly
    print("\n" + "=" * 60)
    print(f"PHASE 3: Varying num_heads")
    print(f"  Fixed: depth={best_depth}, embed_dim={best_embed}")
    print("=" * 60)

    head_candidates = [1, 2, 4, 8, 16]
    head_values = [h for h in head_candidates if best_embed % h == 0]
    best_heads = 8
    best_heads_acc = 0

    for num_heads in head_values:
        config = NetConfig(
            name=f'heads_{num_heads}',
            dataset='fashion_mnist',
            depth=best_depth,
            embed_dim=best_embed,
            num_heads=num_heads,
            mlp_dim=best_embed * 2,
            epochs=epochs_per_run,
            device=str(device),
        )
        params = count_params(config, device)
        print(f"\n  num_heads={num_heads}, params={params:,}")

        acc, ep, elapsed = run_experiment(config, train_loader, test_loader, device)
        results.append({
            'phase': 'num_heads', 'depth': best_depth, 'embed_dim': best_embed,
            'num_heads': num_heads, 'best_acc': acc, 'best_epoch': ep,
            'time': elapsed, 'params': params
        })

        if acc > best_heads_acc:
            best_heads_acc = acc
            best_heads = num_heads

    print(f"\n  Best num_heads: {best_heads} ({best_heads_acc:.2f}%)")

    # --- Save results to CSV ---
    with open('experiment_results.csv', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['phase', 'depth', 'embed_dim',
                                                'num_heads', 'best_acc', 'best_epoch',
                                                'time', 'params'])
        writer.writeheader()
        writer.writerows(results)
    print("\nResults saved to experiment_results.csv")

    # --- Plot results ---
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # Phase 1: depth
    d1 = [r for r in results if r['phase'] == 'depth']
    axes[0].plot([r['depth'] for r in d1], [r['best_acc'] for r in d1], 'b-o')
    axes[0].set_xlabel('Depth (num layers)')
    axes[0].set_ylabel('Best Test Accuracy (%)')
    axes[0].set_title('Effect of Transformer Depth')
    axes[0].grid(True)

    # Phase 2: embed_dim
    d2 = [r for r in results if r['phase'] == 'embed_dim']
    axes[1].plot([r['embed_dim'] for r in d2], [r['best_acc'] for r in d2], 'r-o')
    axes[1].set_xlabel('Embedding Dimension')
    axes[1].set_ylabel('Best Test Accuracy (%)')
    axes[1].set_title('Effect of Embedding Dimension')
    axes[1].grid(True)

    # Phase 3: num_heads
    d3 = [r for r in results if r['phase'] == 'num_heads']
    axes[2].plot([r['num_heads'] for r in d3], [r['best_acc'] for r in d3], 'g-o')
    axes[2].set_xlabel('Number of Attention Heads')
    axes[2].set_ylabel('Best Test Accuracy (%)')
    axes[2].set_title('Effect of Attention Heads')
    axes[2].grid(True)

    plt.suptitle('Fashion MNIST Transformer Experiment Results')
    plt.tight_layout()
    plt.savefig("plot_experiment_results.png", bbox_inches='tight')
    plt.show()

    # --- Summary ---
    print("\n" + "=" * 60)
    print("EXPERIMENT SUMMARY")
    print("=" * 60)
    print(f"Best configuration found:")
    print(f"  Depth:     {best_depth}")
    print(f"  Embed dim: {best_embed}")
    print(f"  Num heads: {best_heads}")
    print(f"  Best accuracy: {best_heads_acc:.2f}%")
    print(f"\nTotal experiments run: {len(results)}")

    return


if __name__ == "__main__":
    main(sys.argv)
