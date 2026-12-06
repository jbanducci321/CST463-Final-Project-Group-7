"""Shared code for the CAPTCHA project: data loading, the baseline model,
training, and evaluation.

Import what you need in a notebook, for example:

    from captcha import load_data, FiveHeadCNN, train, evaluate
"""

from pathlib import Path

import kagglehub
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

DATA_DIR = Path(__file__).parent / "data" / "captcha"
SPLIT_SEED = 42   # fixed so everyone gets the same train / val / test split
N_POSITIONS = 5   # characters per CAPTCHA


def set_seed(seed):
    """Seed NumPy and PyTorch so a run can be repeated."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_data(batch_size=64, seed=0):
    """Download (first time only) and load the dataset.

    Returns train, validation, and test DataLoaders plus the list of 19
    characters. Images are tensors of shape (1, 50, 200) with pixels in [0, 1].
    Labels are tensors of 5 character indices. The split is always the same
    70/15/15 split; `seed` only changes the order training batches are shuffled.
    """
    path = kagglehub.dataset_download("fournierp/captcha-version-2-images", output_dir=str(DATA_DIR))

    # The download also has an exact copy of every file in samples/samples/,
    # so only read the top samples/ folder.
    files = sorted(p for p in (Path(path) / "samples").iterdir() if p.suffix.lower() in (".png", ".jpg"))

    X = np.stack([np.asarray(Image.open(p).convert("L"), dtype=np.float32) / 255.0 for p in files])
    labels = [p.stem for p in files]

    chars = sorted(set("".join(labels)))
    char_to_index = {c: i for i, c in enumerate(chars)}
    y = np.array([[char_to_index[c] for c in label] for label in labels])

    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.30, random_state=SPLIT_SEED)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.50, random_state=SPLIT_SEED)

    def make_loader(X_part, y_part, shuffle):
        dataset = TensorDataset(torch.tensor(X_part).unsqueeze(1), torch.tensor(y_part))
        generator = torch.Generator().manual_seed(seed)
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=generator)

    train_loader = make_loader(X_train, y_train, shuffle=True)
    val_loader = make_loader(X_val, y_val, shuffle=False)
    test_loader = make_loader(X_test, y_test, shuffle=False)
    return train_loader, val_loader, test_loader, chars


def decode(indices, chars):
    """Turn a row of 5 character indices back into a string, e.g. [0, 0, 4, 13, 9] -> '226md'."""
    return "".join(chars[i] for i in indices)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

def conv_block(c_in, c_out):
    """3x3 convolution, BatchNorm, ReLU, then 2x2 max pooling (halves height and width)."""
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel_size=3, padding=1),
        nn.BatchNorm2d(c_out),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )


class FiveHeadCNN(nn.Module):
    """Baseline: a shared CNN encoder reads the whole image, and 5 linear heads
    each predict one character position from the same features."""

    def __init__(self, n_chars=19):
        super().__init__()
        # (1, 50, 200) -> (32, 25, 100) -> (64, 12, 50) -> (128, 6, 25) -> (128, 3, 12)
        self.encoder = nn.Sequential(
            conv_block(1, 32),
            conv_block(32, 64),
            conv_block(64, 128),
            conv_block(128, 128),
            nn.Flatten(),
        )
        self.shared = nn.Sequential(nn.Linear(128 * 3 * 12, 256), nn.ReLU())
        self.heads = nn.ModuleList([nn.Linear(256, n_chars) for _ in range(N_POSITIONS)])

    def forward(self, x):
        features = self.shared(self.encoder(x))
        # one set of logits per position: shape (batch, 5, n_chars)
        return torch.stack([head(features) for head in self.heads], dim=1)

class SharedHeadCNN(nn.Module):
    def __init__(self, n_chars=19, features_per_position=64):
        super().__init__()
        self.features_per_position = features_per_position

        self.encoder = nn.Sequential(
            conv_block(1, 32),
            conv_block(32, 64),
            conv_block(64, 128),
            conv_block(128, 128),
            nn.Flatten(),
        )
        self.position_features = nn.Sequential(
            nn.Linear(128 * 3 * 12, N_POSITIONS * features_per_position), 
            nn.ReLU(),
        )
        self.classifier = nn.Linear(features_per_position, n_chars)
        
    def forward(self, x):
        features = self.encoder(x) # (batch, 4608)
        features = self.position_features(features) # (batch, 320)
        features = features.reshape(x.size(0), N_POSITIONS, self.features_per_position)  # (batch, 5, 64)
        return self.classifier(features) # (batch, 5, n_chars)




def loss_fn(logits, y):
    """Sum of the 5 per-position cross-entropy losses."""
    return sum(F.cross_entropy(logits[:, i], y[:, i]) for i in range(N_POSITIONS))


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# Training and evaluation
# ---------------------------------------------------------------------------

def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def evaluate(model, loader, device=None):
    """Return loss, per-character accuracy, whole-CAPTCHA accuracy, and
    accuracy at each of the 5 positions."""
    device = device or get_device()
    model.eval()
    total_loss, n = 0.0, 0
    position_correct = torch.zeros(N_POSITIONS)
    captcha_correct = 0
    for X, y in loader:
        X, y = X.to(device), y.to(device)
        logits = model(X)
        total_loss += loss_fn(logits, y).item() * len(y)
        correct = (logits.argmax(dim=2) == y).cpu()   # (batch, 5) of True/False
        position_correct += correct.sum(dim=0)
        captcha_correct += correct.all(dim=1).sum().item()
        n += len(y)
    position_acc = (position_correct / n).tolist()
    return {
        "loss": total_loss / n,
        "char_acc": sum(position_acc) / N_POSITIONS,
        "captcha_acc": captcha_correct / n,
        "position_acc": position_acc,
    }


def train(model, train_loader, val_loader, epochs=50, lr=1e-3, optimizer=None, device=None, verbose=True):
    """Train with the standard loop from class and return the history.

    Uses Adam with learning rate `lr` unless you pass your own `optimizer`.
    After every epoch, both the training and validation sets are evaluated
    (in eval mode), so the curves can be compared directly.
    """
    device = device or get_device()
    model.to(device)
    if optimizer is None:
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    history = {key: [] for key in ["train_loss", "train_char_acc", "train_captcha_acc",
                                   "val_loss", "val_char_acc", "val_captcha_acc", "val_position_acc"]}

    for epoch in range(1, epochs + 1):
        model.train()
        for X, y in train_loader:
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(X), y)
            loss.backward()
            optimizer.step()

        train_metrics = evaluate(model, train_loader, device)
        val_metrics = evaluate(model, val_loader, device)
        for name in ["loss", "char_acc", "captcha_acc"]:
            history[f"train_{name}"].append(train_metrics[name])
            history[f"val_{name}"].append(val_metrics[name])
        history["val_position_acc"].append(val_metrics["position_acc"])

        if verbose and (epoch % 10 == 0 or epoch == 1):
            print(f"epoch {epoch:3d} | train loss {train_metrics['loss']:.3f} | val loss {val_metrics['loss']:.3f} | "
                  f"val char acc {val_metrics['char_acc']:.3f} | val captcha acc {val_metrics['captcha_acc']:.3f}")
    return history
