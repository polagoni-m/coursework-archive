# Mayank Polagoni
# CS 5330 - Project 5: Recognition using Deep Networks
# Transformer-based network for MNIST digit recognition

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


# Configuration class for the transformer network hyperparameters
class NetConfig:
    def __init__(self,
                 name='vit_base',
                 dataset='mnist',
                 patch_size=4,
                 stride=2,
                 embed_dim=48,
                 depth=4,
                 num_heads=8,
                 mlp_dim=128,
                 dropout=0.1,
                 use_cls_token=False,
                 epochs=15,
                 batch_size=64,
                 lr=1e-3,
                 weight_decay=1e-4,
                 seed=0,
                 optimizer='adamw',
                 device='cpu',
                 ):
        # data set fixed attributes
        self.image_size = 28
        self.in_channels = 1
        self.num_classes = 10

        # variable things
        self.name = name
        self.dataset = dataset
        self.patch_size = patch_size
        self.stride = stride
        self.embed_dim = embed_dim
        self.depth = depth
        self.num_heads = num_heads
        self.mlp_dim = mlp_dim
        self.dropout = dropout
        self.use_cls_token = use_cls_token
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.seed = seed
        self.optimizer = optimizer
        self.device = device

        s = "Name,Dataset,PatchSize,Stride,Dim,Depth,Heads,MLPDim,Dropout,CLS,Epochs,Batch,LR,Decay,Seed,Optimizer,TestAcc,BestEpoch\n"
        s += "%s,%s,%d,%d,%d,%d,%d,%d,%0.2f,%s,%d,%d,%f,%f,%d,%s," % (
            self.name, self.dataset, self.patch_size, self.stride,
            self.embed_dim, self.depth, self.num_heads, self.mlp_dim,
            self.dropout, self.use_cls_token, self.epochs, self.batch_size,
            self.lr, self.weight_decay, self.seed, self.optimizer
        )
        self.config_string = s
        return


# Patch Embedding class: converts an image into a sequence of patch embeddings
class PatchEmbedding(nn.Module):
    """
    Converts an image into a sequence of patch embeddings.
    Input: x of shape (B, C, H, W)
    Output: tokens of shape (B, N, D)
    """
    def __init__(self, image_size, patch_size, stride, in_channels, embed_dim):
        super().__init__()
        self.image_size = image_size
        self.patch_size = patch_size
        self.stride = stride
        self.in_channels = in_channels
        self.embed_dim = embed_dim

        self.unfold = nn.Unfold(kernel_size=patch_size, stride=stride)
        self.patch_dim = in_channels * patch_size * patch_size
        self.proj = nn.Linear(self.patch_dim, self.embed_dim)
        self.num_patches = self._compute_num_patches()

    # Computes total number of patches extracted from the image
    def _compute_num_patches(self):
        positions_per_dim = ((self.image_size - self.patch_size) // self.stride) + 1
        return positions_per_dim * positions_per_dim

    # Extracts patches and projects them into embedding space
    def forward(self, x):
        x = self.unfold(x)           # (B, patch_dim, N)
        x = x.transpose(1, 2)        # (B, N, patch_dim)
        x = self.proj(x)             # (B, N, embed_dim)
        return x


# Transformer network class for MNIST digit recognition
class NetTransformer(nn.Module):
    # Initializes patch embedding, positional embedding, transformer encoder, and classifier
    def __init__(self, config):
        super(NetTransformer, self).__init__()

        # patch embedding layer
        self.patch_embed = PatchEmbedding(
            image_size=config.image_size,
            patch_size=config.patch_size,
            stride=config.stride,
            in_channels=config.in_channels,
            embed_dim=config.embed_dim,
        )

        num_tokens = self.patch_embed.num_patches
        print("Number of tokens: %d" % (num_tokens))

        # CLS token setup
        self.use_cls_token = config.use_cls_token
        if self.use_cls_token:
            self.cls_token = nn.Parameter(torch.zeros(1, 1, config.embed_dim))
            total_tokens = num_tokens + 1
        else:
            self.cls_token = None
            total_tokens = num_tokens

        # learned positional embedding
        self.pos_embed = nn.Parameter(torch.zeros(1, total_tokens, config.embed_dim))
        self.pos_dropout = nn.Dropout(config.dropout)

        # transformer encoder layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.embed_dim,
            nhead=config.num_heads,
            dim_feedforward=config.mlp_dim,
            dropout=config.dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer=encoder_layer,
            num_layers=config.depth,
        )

        # final normalization before classification
        self.norm = nn.LayerNorm(config.embed_dim)

        # classification head
        self.classifier = nn.Sequential(
            nn.Linear(config.embed_dim, config.mlp_dim),
            nn.GELU(),
            nn.Linear(config.mlp_dim, config.num_classes)
        )

        return

    # Initializes positional embedding and optional CLS token parameters
    def _init_parameters(self):
        nn.init.trunc_normal_(self.pos_embed, std=.02)
        if self.cls_token is not None:
            nn.init.trunc_normal_(self.cls_token, std=0.02)

    # Executes a forward pass: patch embed -> positional embed -> transformer -> classify
    def forward(self, x):
        # execute the patch embedding layer
        x = self.patch_embed(x)

        # get the batch size
        batch_size = x.size(0)

        # add the optional CLS token to the set
        if self.use_cls_token:
            cls_token = self.cls_token.expand(batch_size, -1, -1)
            x = torch.cat([cls_token, x], dim=1)

        # add the learnable positional embedding to each token
        x = x + self.pos_embed

        # run the dropout layer right after the patch embedding
        x = self.pos_dropout(x)

        # run the transformer encoder
        x = self.encoder(x)

        # either pool the tokens or use the cls token (first token)
        if self.use_cls_token:
            x = x[:, 0]           # classify based on the cls token
        else:
            x = x.mean(dim=1)    # classify using the mean token vector

        # final normalization of the token to classify
        x = self.norm(x)

        # call the classification MLP
        x = self.classifier(x)

        # return the softmax of the output layer
        return F.log_softmax(x, dim=1)


# Trains the transformer for one epoch, returns average loss and accuracy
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


# Evaluates the transformer on a data loader, returns average loss and accuracy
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


# Plots training/testing loss and accuracy curves
def plot_training_curves(train_losses, test_losses, train_accs, test_accs):
    epochs = range(1, len(train_losses) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    ax1.plot(epochs, train_losses, 'b-o', label='Training Loss', markersize=3)
    ax1.plot(epochs, test_losses, 'r-o', label='Testing Loss', markersize=3)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Transformer Training and Testing Error')
    ax1.legend()
    ax1.grid(True)

    ax2.plot(epochs, train_accs, 'b-o', label='Training Accuracy', markersize=3)
    ax2.plot(epochs, test_accs, 'r-o', label='Testing Accuracy', markersize=3)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_title('Transformer Training and Testing Accuracy')
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    plt.savefig("plot_transformer_training.png")
    plt.show()


# Main function: builds transformer, trains on MNIST, evaluates, saves model
def main(argv):
    # use default config
    config = NetConfig()

    # set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config.device = str(device)
    print(f"Using device: {device}")

    # set seed for reproducibility
    torch.manual_seed(config.seed)

    # data transforms
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    # load MNIST datasets
    train_dataset = torchvision.datasets.MNIST(
        root='./data', train=True, download=True, transform=transform
    )
    test_dataset = torchvision.datasets.MNIST(
        root='./data', train=False, download=True, transform=transform
    )

    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=1000, shuffle=False)

    # build the transformer network
    model = NetTransformer(config).to(device)
    model._init_parameters()
    print("\nTransformer network:")
    print(model)
    print()

    # print config
    print(config.config_string)
    print()

    # optimizer
    if config.optimizer == 'adamw':
        optimizer = optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    else:
        optimizer = optim.SGD(model.parameters(), lr=config.lr, momentum=0.9)

    # train and evaluate
    train_losses, test_losses = [], []
    train_accs, test_accs = [], []
    best_acc = 0

    for epoch in range(1, config.epochs + 1):
        print(f"\n--- Epoch {epoch}/{config.epochs} ---")
        train_loss, train_acc = train_network(model, device, train_loader, optimizer, epoch)
        test_loss, test_acc = test_network(model, device, test_loader)

        train_losses.append(train_loss)
        test_losses.append(test_loss)
        train_accs.append(train_acc)
        test_accs.append(test_acc)

        if test_acc > best_acc:
            best_acc = test_acc
            best_epoch = epoch

        print(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        print(f"  Test  Loss: {test_loss:.4f}, Test  Acc: {test_acc:.2f}%")

    print(f"\nBest test accuracy: {best_acc:.2f}% at epoch {best_epoch}")

    # plot training curves
    plot_training_curves(train_losses, test_losses, train_accs, test_accs)

    # save the model
    torch.save(model.state_dict(), 'mnist_transformer.pth')
    print("Transformer model saved to mnist_transformer.pth")

    return


if __name__ == "__main__":
    main(sys.argv)
