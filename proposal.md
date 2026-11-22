# Project Proposal: Reading CAPTCHAs with a Multi-Head CNN

**Team 7:** Jacob Banducci (submitting), Maximilian Marshall, Shannyn Cabi, Timothy Felde

## 1. Team and Idea

### Problem

Our input is a CAPTCHA image of about 200×50 pixels, and our output is the
5-character string it contains. Every character comes from a fixed set of 19
lowercase letters and digits. CAPTCHAs are designed to be easy for people and
hard for machines: the characters are warped, overlap their neighbors, and are
crossed by a noise line. This makes the task a good test of whether a CNN can
learn to read deliberately obscured text from a small dataset (1,070 labeled
images), and of how strong this style of text CAPTCHA really is as a security
measure.

### Baseline Goal

Our baseline is a small CNN encoder (convolution and pooling layers) shared
across all positions, followed by 5 separate linear heads. Each head outputs
logits over the 19 characters for one position, and softmax turns them into
predictions. We train with the sum of the 5 cross-entropy losses.

Our main metric is **whole-CAPTCHA accuracy** on the test set: the share of
images where all 5 characters are correct. We also report **per-character
accuracy** to show where errors come from. We aim for **at least 80%
whole-CAPTCHA accuracy**.

### Stretch Goal

We will test whether reading the CAPTCHA as a *sequence* helps. The CNN
encoder's summary becomes the starting state of an RNN decoder, which predicts
one character at a time and feeds each prediction back in as the next input
(sequence to sequence). The 5-head baseline predicts every position
independently, while the decoder can use the characters it has already read.

**Question: Does the seq2seq model beat the 5-head model on whole-CAPTCHA
accuracy, and is any gain concentrated in the middle positions, where
characters overlap their neighbors the most?** We will train both models on
the same split and compare overall and per-position accuracy.

## 2. Dataset

**Name and link:** CAPTCHA Images (version 2) by fournierp on Kaggle,
<https://www.kaggle.com/datasets/fournierp/captcha-version-2-images>

**Size and examples:** 1,070 images (1,040 PNG and 30 JPG, about 9 MB). Each
is a 200×50 image of a distorted 5-character string crossed by a noise line,
which we convert to grayscale with pixels in [0, 1]. The label is the file name
(`2b827.png` is `2b827`), always 5 characters from the same 19 symbols.

![Six training images with their labels](figures/sample_captchas.png)

**Split:** 70/15/15 with a fixed seed (42), giving 749 training, 160
validation, and 161 test images. Labels are unique, so no image is in two
splits. The download repeats every file in a nested `samples/samples/` folder,
so we load only the top `samples/` folder.

**Proof it loads:**

```python
import kagglehub, numpy as np
from pathlib import Path
from PIL import Image
from sklearn.model_selection import train_test_split

path = kagglehub.dataset_download("fournierp/captcha-version-2-images", output_dir="data/captcha")
files = sorted(p for p in (Path(path) / "samples").iterdir() if p.suffix.lower() in (".png", ".jpg"))
X = np.stack([np.asarray(Image.open(p).convert("L"), dtype=np.float32) / 255 for p in files])
y = np.array([p.stem for p in files])
X_train, X_tmp, y_train, y_tmp = train_test_split(X, y, test_size=0.30, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_tmp, y_tmp, test_size=0.50, random_state=42)

print("Examples:", len(X), "| shape:", X.shape, "| first labels:", y[:3].tolist())
print("Train / Val / Test:", len(X_train), len(X_val), len(X_test))
```

```text
Examples: 1070 | shape: (1070, 50, 200) | first labels: ['226md', '22d5n', '2356g']
Train / Val / Test: 749 160 161
```

**Licensing and ethics:** Kaggle lists the license as "Other" and credits the
original source (Wilhelmy and Rosas, 2013). We use it only for coursework and
do not redistribute it. The images are generated and contain no personal data.
Breaking CAPTCHAs is dual use, but this style of text CAPTCHA has already been
replaced because models can read it, so we are measuring a known weakness.

## 3. Techniques

**Models:** we use PyTorch, as in class, and no pretrained models, since small
grayscale text looks nothing like the photos common pretrained models learn
from. The baseline is 4 blocks of 3×3 convolution, BatchNorm, ReLU, and 2×2
max pooling (32, 64, 128, 128 channels), a fully connected layer, and 5 linear
heads with 19 outputs each, trained on the summed cross-entropy. The stretch
model reuses the encoder as the starting state of a GRU decoder, with teacher
forcing during training and argmax decoding at test time.

**Training and comparisons:** Adam (learning rate 1e-3, batch size 64),
checked with a log-scale learning-rate sweep. With only 749 training images,
overfitting is the main risk, so we will use small shifts, rotations, and
scaling as augmentation (no flips), weight decay, early stopping, and training
and validation curves every epoch. We compare against chance (1/19 per
character), an MLP on raw pixels, and 5 heads versus seq2seq, overall and per
position.

**Techniques from class:** CNN blocks with BatchNorm, multi-output models with
a summed loss, cross-entropy, Adam, diagnosing and reducing overfitting, and
RNN sequence-to-sequence models. Attention is a follow-up if seq2seq struggles.

## 4. Compute

**Hardware:** all training runs on Jacob's desktop: AMD Ryzen 7 9800X3D, 32 GB
of RAM, and an NVIDIA RTX 5070 Ti (16 GB), using PyTorch 2.11 with CUDA.

**Measured time:** we timed a rough version of the baseline (1.45M parameters,
12 batches of 64 per epoch) on the full training split:

```text
GPU average epoch after warm-up: 0.41 s
Estimated 50-epoch run on GPU: 21 s
Sanity check after 30 epochs (val): per-character 39.9%, whole-CAPTCHA 0.6%
CPU average epoch: 1.99 s
Estimated 50-epoch run on CPU: 1.7 min
```

**Why it is enough:** a full run takes under a minute on the GPU and under two
minutes on the CPU alone, so we can afford many runs. The prototype already
learns but overfits, so the challenge is the small dataset, not compute. If it
is ever too slow, we will use a smaller encoder, fewer epochs, or fewer
repeated runs.
