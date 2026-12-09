# Gravitational Lens Substructure Classification

Multi-class classification of strong gravitational lensing images using a custom CNN built in PyTorch and trained from scratch.

> **Note:** This is a past project: Common Test I (Multi-Class Classification) of the **ML4Sci GSoC 2026 DeepLense** project.

## Task

Classify simulated strong lensing images into three classes:

| Class | Description |
|---|---|
| `no` | Lens with no substructure |
| `sphere` | Lens with subhalo substructure |
| `vort` | Lens with vortex substructure |

**Evaluation metrics:** ROC curve and AUC (one-vs-rest, macro-averaged).

## Dataset

| Split | Images per class | Total |
|---|---|---|
| Train | 10,000 | 30,000 |
| Val | 2,500 | 7,500 |

- Format: `.npy`, shape `(1, 150, 150)`, `float64`, min-max normalized per image
- Classes are perfectly balanced
- All three classes look alike by eye (a ring or arcs on a dark background). The differences are faint distortions of the ring, which is why the task needs a learned model.

## Approach

### Data pipeline
- Custom PyTorch `Dataset` that loads `.npy` files and returns a `float32` tensor and an integer label
- Training augmentation: random horizontal flip, random vertical flip, and random rotation by a multiple of 90°. Together these give the 8 symmetries of a square, with no interpolation and no empty corners.
- Validation: no augmentation
- Batch size 64, shuffled training loader

### Model (`LensCNN`)
A custom CNN trained from scratch (no pretrained weights).

```
Input [B, 1, 150, 150]
Block 1: 2 x (Conv3x3 -> BN -> ReLU), 1 -> 32     no pooling   (150x150)
Block 2: 2 x (Conv3x3 -> BN -> ReLU), 32 -> 64    + MaxPool    (75x75)
Block 3: 2 x (Conv3x3 -> BN -> ReLU), 64 -> 128   + MaxPool    (37x37)
Block 4: 2 x (Conv3x3 -> BN -> ReLU), 128 -> 256  + MaxPool    (18x18)
Global Average Pooling -> Flatten -> Dropout(0.3) -> Linear(256 -> 3)
Output: 3 logits
```

Design choices:
- **No pooling in the first block.** The class differences are faint, so the network keeps full resolution while extracting its first features. An earlier version that pooled right after the first convolution stayed at chance level.
- **Two convolutions per block** for more feature extraction at each scale.
- **BatchNorm after every convolution**, with convolution bias disabled since BatchNorm provides the shift.
- **Global average pooling** instead of a large fully connected layer, which keeps the parameter count low (about 1.2M parameters).

### Training

| Setting | Value |
|---|---|
| Loss | CrossEntropyLoss |
| Optimizer | AdamW, lr 2e-4, weight decay 1e-4 |
| Scheduler | 2-epoch linear warmup, then cosine decay |
| Gradient clipping | max norm 1.0 |
| Epochs | 35 |
| Hardware | Colab T4 GPU |

The best checkpoint is selected by validation macro AUC (best at epoch 33).

## Results

| Metric | Value |
|---|---|
| **Macro AUC (OvR)** | **0.988** |
| AUC: `no` vs rest | 0.991 |
| AUC: `sphere` vs rest | 0.982 |
| AUC: `vort` vs rest | 0.992 |
| Accuracy (argmax) | 0.938 |
| Validation loss | 0.184 |

### Confusion matrix (validation, 2,500 images per class)

| True \ Predicted | no | sphere | vort |
|---|---|---|---|
| **no** | 2462 | 28 | 10 |
| **sphere** | 168 | 2247 | 85 |
| **vort** | 66 | 105 | 2329 |

`sphere` is the hardest class: 168 sphere images were predicted as `no` and 85 as `vort`. The next largest confusion is `vort` predicted as `sphere` (105).

### Training behaviour
- Macro AUC rose from 0.546 (epoch 1) to 0.950 by epoch 10 and 0.988 by epoch 33.
- Train and validation loss end close together (0.170 vs 0.186), so there is no sign of overfitting.
- Validation loss was noisy during the high-learning-rate phase (spikes around epochs 12 and 16) while AUC kept improving. It settled as the learning rate decayed.

## Outputs

### ROC curves (one-vs-rest)

<img width="919" height="817" alt="roc_curves" src="https://github.com/user-attachments/assets/ff7f5248-776a-481c-b3d2-43d13937a1ac" />


Per-class AUC: `no` 0.991, `sphere` 0.982, `vort` 0.992. Macro AUC 0.988. All three curves hug the top-left corner. `sphere` is the lowest, matching the confusion matrix.

### Confusion matrix

<img width="725" height="586" alt="confusion_matrix" src="https://github.com/user-attachments/assets/dca5f64c-d7c9-479f-a281-6497466d43cb" />


Evaluated on the validation set (2,500 images per class). The diagonal holds the correct predictions: 2462 (`no`), 2247 (`sphere`), 2329 (`vort`). The largest error is `sphere` predicted as `no` (168).

### Training curves

<img width="1474" height="586" alt="training_curves" src="https://github.com/user-attachments/assets/b43c0e84-f68e-4fe8-a31a-ea9af8f77500" />


Left: train and validation loss. Right: validation macro AUC per epoch. Validation loss spikes during the high learning rate phase while AUC keeps rising, then both settle as the learning rate decays.

## Experiment log

| Run | Setup | Result |
|---|---|---|
| CNN v1 | One conv per block, pooling after every conv, lr 1e-3, flips + 180° rotation | Stuck at chance (loss 1.0986, AUC about 0.51) |
| ResNet18 (pretrained) | Modified 1-channel stem, lr 3e-4 | AUC 0.78 after epoch 1, then collapsed to chance |
| LensCNN, flips only | No early pooling, two convs per block, lr 2e-4 with warmup, gradient clipping, 10 epochs | Macro AUC 0.982 |
| LensCNN, flips + 180° rotation | Same model, 35 epochs | Stopped after 3 epochs at chance level (AUC about 0.52) |
| **LensCNN, flips + 90° rotations (final)** | Same model, 35 epochs | **Macro AUC 0.988**, accuracy 0.938 |

The flips-only and final runs differ in both augmentation and training length (10 vs 35 epochs), so the gain from 0.982 to 0.988 cannot be attributed to rotation alone.

## Notes on evaluation

- AUC is computed on the full validation set at once from softmax probabilities, because ranking-based metrics cannot be averaged across batches.
- The best epoch was chosen on the same validation set that the final numbers are reported on, so the reported AUC is slightly optimistic. The dataset provides no separate test split.

## Repository structure

```
.
├── README.md
├── lens_classification.ipynb      # data, model, training, evaluation
├── requirements.txt
└── outputs/
    ├── roc_curves.png
    ├── confusion_matrix.png
    └── training_curves.png
```

The dataset is not included in this repository.

## How to run

1. Open the notebook in Google Colab and select a GPU runtime.
2. Put `dataset.zip` in Google Drive and mount it.
3. Run all cells from top to bottom. The notebook unzips the data, trains the model, and produces the ROC curves, confusion matrix and training curves.

## Requirements

```
torch
torchvision
numpy
matplotlib
scikit-learn
```
