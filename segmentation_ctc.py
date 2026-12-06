"""Spatial encoder-decoder model for the five-character CAPTCHA.

Inputs have shape (batch, 1, 50, 200). The forward pass produces 50
left-to-right steps with n_chars + 1 logits at each step. The final class,
at index n_chars, is reserved for the CTC blank.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def double_conv(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, 3, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


class UpBlock(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, out_channels, 2, stride=2)
        self.fuse = double_conv(out_channels + skip_channels, out_channels)

    def forward(self, x, skip):
        x = self.up(x)
        # Height 50 becomes 25 -> 12 -> 6 during pooling, so one
        # transposed convolution returns 24 rather than 25 pixels.
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.fuse(torch.cat((skip, x), dim=1))


class SpatialCTCCNN(nn.Module):
    """Small U-Net-like model; logits at each image location become 50 CTC steps.

    `pixel_logits` returns (batch, n_chars+1, 50, 200) for inspection.
    `forward` averages over height, then groups four horizontal pixels per
    step, returning (batch, 50, n_chars+1). Pixel logits are NOT trained
    with segmentation masks, so they need not represent true pixel labels.
    """

    def __init__(self, n_chars=19):
        super().__init__()
        self.n_chars = n_chars
        self.stem = double_conv(1, 16)
        self.down1 = double_conv(16, 32)
        self.down2 = double_conv(32, 64)
        self.bottleneck = double_conv(64, 96)
        self.pool = nn.MaxPool2d(2)
        self.up2 = UpBlock(96, 64, 64)
        self.up1 = UpBlock(64, 32, 32)
        self.up0 = UpBlock(32, 16, 16)
        self.classifier = nn.Conv2d(16, n_chars + 1, kernel_size=1)

    def pixel_logits(self, x):
        skip0 = self.stem(x)                         # (B, 16, 50, 200)
        skip1 = self.down1(self.pool(skip0))        # (B, 32, 25, 100)
        skip2 = self.down2(self.pool(skip1))        # (B, 64, 12, 50)
        x = self.bottleneck(self.pool(skip2))       # (B, 96, 6, 25)
        x = self.up2(x, skip2)
        x = self.up1(x, skip1)
        x = self.up0(x, skip0)
        return self.classifier(x)

    def forward(self, x):
        logits = self.pixel_logits(x).mean(dim=2)   # (B, classes, 200)
        logits = F.avg_pool1d(logits, kernel_size=10, stride=10)
        return logits.transpose(1, 2)              # (B, 20, classes)


def spatial_ctc_loss(logits, y, blank):
    """CTC loss for unaligned strings of character indices (excluding blank).

    logits: (batch, time_steps, n_chars + 1); y: (batch, 5).
    The model's final class, index `blank`, represents the CTC blank.
    """
    batch_size, steps, classes = logits.shape
    if classes != blank + 1:
        raise ValueError("blank must be the final class in the model output")
    if y.ndim != 2 or y.shape[0] != batch_size:
        raise ValueError("y must have shape (batch, string_length)")

    log_probs = logits.float().log_softmax(dim=2).transpose(0, 1).contiguous()
    input_lengths = torch.full((batch_size,), steps, dtype=torch.long)
    target_lengths = torch.full((batch_size,), y.shape[1], dtype=torch.long)

    return F.ctc_loss(
        log_probs, y.long().contiguous(), input_lengths, target_lengths,
        blank=blank, reduction="mean", zero_infinity=False,
    )


def greedy_ctc_decode(logits, chars):
    """Turn (batch, time_steps, classes) logits into a list of strings."""
    blank = len(chars)
    paths = logits.argmax(dim=2).detach().cpu().tolist()
    strings = []
    for path in paths:
        result = []
        previous = blank
        for index in path:
            if index != blank and index != previous:
                result.append(chars[index])
            previous = index  # A blank separates genuinely repeated characters.
        strings.append("".join(result))
    return strings


@torch.no_grad()
def evaluate_spatial(model, loader, chars, device=None):
    """Evaluate CTC loss, exact strings, and strict five-position accuracy.

    Predictions of lengths other than five get zero position matches. This
    avoids giving full position credit to a prediction with extra characters.
    """
    device = device or next(model.parameters()).device
    model.eval()
    total_loss = 0.0
    total_examples = 0
    correct_captchas = 0
    correct_positions = [0] * 5
    total_predicted_length = 0

    for X, y in loader:
        X, y = X.to(device), y.to(device)
        logits = model(X)
        batch_size = len(y)
        total_loss += spatial_ctc_loss(logits, y, len(chars)).item() * batch_size
        predictions = greedy_ctc_decode(logits, chars)
        targets = ["".join(chars[index] for index in row)
                   for row in y.cpu().tolist()]

        for prediction, target in zip(predictions, targets):
            correct_captchas += prediction == target
            total_predicted_length += len(prediction)
            if len(prediction) == 5:
                for position in range(5):
                    correct_positions[position] += (
                        prediction[position] == target[position]
                    )
        total_examples += batch_size

    position_acc = [count / total_examples for count in correct_positions]
    return {
        "loss": total_loss / total_examples,
        "char_acc": sum(position_acc) / 5,
        "captcha_acc": correct_captchas / total_examples,
        "position_acc": position_acc,
        "mean_predicted_length": total_predicted_length / total_examples,
    }


def train_spatial(model, train_loader, val_loader, chars, epochs=50, lr=1e-3,
                  optimizer=None, device=None, verbose=True):
    """Train with Adam and record training/validation metrics every epoch."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    if optimizer is None:
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    history = {key: [] for key in [
        "train_loss", "train_char_acc", "train_captcha_acc",
        "val_loss", "val_char_acc", "val_captcha_acc",
        "val_position_acc", "val_mean_predicted_length",
    ]}

    for epoch in range(1, epochs + 1):
        model.train()
        for X, y in train_loader:
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad()
            loss = spatial_ctc_loss(model(X), y, len(chars))
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite CTC loss at epoch {epoch}")
            loss.backward()
            optimizer.step()

        train_metrics = evaluate_spatial(model, train_loader, chars, device)
        val_metrics = evaluate_spatial(model, val_loader, chars, device)
        for metric in ("loss", "char_acc", "captcha_acc"):
            history[f"train_{metric}"].append(train_metrics[metric])
            history[f"val_{metric}"].append(val_metrics[metric])
        history["val_position_acc"].append(val_metrics["position_acc"])
        history["val_mean_predicted_length"].append(
            val_metrics["mean_predicted_length"]
        )

        if verbose and (epoch == 1 or epoch % 10 == 0 or epoch == epochs):
            print(f"epoch {epoch:3d} | "
                  f"train loss {train_metrics['loss']:.3f} | "
                  f"val loss {val_metrics['loss']:.3f} | "
                  f"val char acc {val_metrics['char_acc']:.3f} | "
                  f"val captcha acc {val_metrics['captcha_acc']:.3f} | "
                  f"mean predicted length {val_metrics['mean_predicted_length']:.2f}")
    return history
