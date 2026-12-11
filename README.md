<div align="center">

# CIFAR-10 Image Classifier: Build vs. Buy

**Custom CNN reaches 69.64% on CIFAR-10, within half a point of a 70% vendor benchmark**

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![Tests](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)
![Context](https://img.shields.io/badge/built-2026-555555)

</div>

My custom CNN reached 69.64% test accuracy on CIFAR-10, within half a point of the 70% benchmark set by the vendor model we could have bought instead. I trained three PyTorch models on the same data (a feedforward baseline, the CNN and a frozen ResNet-18) and wrote a build-vs-buy recommendation: build on the CNN, but don't call it production-ready yet. This repo is a clean rewrite of that project, checked against my original weights and outputs.

## At a glance
| | |
|---|---|
| **Problem** | Buy a vendor's image classifier, benchmarked at 70% accuracy on CIFAR-10, or build one? Anything under 45% fails. |
| **Approach** | Trained three PyTorch models on one seeded 40,000 / 10,000 / 10,000 train/validation/test split with augmentation: a feedforward baseline, a custom CNN, and an ImageNet ResNet-18 with a frozen backbone and a new head. Scored all three on the 10,000-image test set. |
| **Result** | Custom CNN 69.64% (feedforward 45.02%, ResNet-18 41.05%), so I recommended building on the CNN. A later re-check with a separate evaluation transform puts the same weights at 72.14%. |
| **Stack** | Python, PyTorch, torchvision, pytest |
| **Context** | Built in 2026 during Udacity's "Introduction to Machine Learning with PyTorch" program. The 70% vendor benchmark and the 45% pass bar come from the project brief. Rewritten from scratch from my project notebook; no course starter code or notebook is included. My trained feedforward and CNN weights are included, and CIFAR-10 downloads on first run. |

## How it works
```mermaid
flowchart LR
    A["CIFAR-10<br/>60,000 images"] --> B["Seeded split 40k / 10k / 10k<br/>crop + flip augmentation"]
    B --> C["Feedforward baseline<br/>3072-512-128-10"]
    B --> D["Custom CNN<br/>32 / 64 / 128 filters"]
    B --> E["Frozen ResNet-18<br/>new 10-class head"]
    C --> F["Test accuracy<br/>10,000 images"]
    D --> F
    E --> F
    F --> G{"Close to the<br/>70% benchmark?"}
    G --> H["Build on the CNN"]
```
1. Split CIFAR-10's 50,000 training images into 40,000 for training and 10,000 for validation with a fixed seed, and hold out the official 10,000 test images. Training images get a random crop (4-pixel padding) and a random horizontal flip. Every image is scaled to the range -1 to 1.
2. Train three models with Adam at a learning rate of 0.001 and a batch size of 64. The feedforward baseline flattens each image into 3,072 numbers (5 epochs). The custom CNN stacks three conv/pool blocks, then two fully connected layers with dropout (5 epochs). The ResNet-18 starts from torchvision's ImageNet weights, which stay frozen while only a new 10-class head trains (3 epochs). All three share one typed `Classifier` interface: `forward` returns class scores and `predict` returns labels.
3. Score each model on the 10,000 test images.
4. Compare the scores with the 45% pass bar and the 70% vendor benchmark, and write the recommendation: [docs/build-vs-buy.md](docs/build-vs-buy.md).

## Results
**Original run (2026).** Accuracy on the 10,000 CIFAR-10 test images. The original run also applied the training augmentation (random crop and flip) to the test images.

| Model | Parameters trained | Epochs | Training loss, first to last epoch | Test accuracy |
|---|---:|---:|---|---:|
| Feedforward baseline | 1,640,330 | 5 | 1.8283 to 1.5268 | 45.02% |
| Custom CNN | 1,147,466 | 5 | 1.6166 to 0.9060 | **69.64%** |
| Frozen ResNet-18 | 5,130 of 11,181,642 | 3 | 1.8554 to 1.7229 | 41.05% |

The pass bar was 45% and the vendor benchmark 70%, both from the project brief.

**How I checked these numbers in this repo**
- The rewritten models load my original weight files unchanged and reproduce the original code's outputs bit for bit. The training loop makes the same weight updates as the original, also bit for bit.
- Scoring the saved weights the original way with 20 different random seeds gives 44.46% to 45.75% for the feedforward baseline, 69.38% to 70.26% for the CNN, and 39.75% to 41.47% for ResNet-18. Each range contains the original figure. For the CNN's range, run `python -m src.evaluate --model cnn --transform train --seed N` with N from 0 to 19.
- Retraining from scratch with `src.train` on three seeds, scored the same way, gives 44.98% to 46.16% for the feedforward baseline and 67.47% to 69.59% for the CNN.

**Re-check: a separate evaluation transform.** My original recommendation listed separating the training and test transforms as a next step. Here it's applied to the same saved weights with no retraining: the test images are only converted and normalized. This is a re-check, not the submitted result.

| Model | Original run | Re-check with a fixed evaluation transform | 95% interval |
|---|---:|---:|---|
| Feedforward baseline | 45.02% | 42.46% | 41.49% to 43.43% |
| Custom CNN | 69.64% | **72.14%** | 71.25% to 73.01% |
| Frozen ResNet-18 | 41.05% | 39.54% | 38.59% to 40.50% |

The CNN gains 2.5 points, and its whole 95% interval clears the 70% benchmark. The other two models lose 1.5 to 2.6 points, so the ranking and the recommendation stay the same. The three retrained CNNs gained 1.6 to 2.2 points from the same change. The intervals are Wilson score intervals over the 10,000 test images.

## Quick start
```bash
git clone https://github.com/Shane-Lester100/cv-build-vs-buy.git
cd cv-build-vs-buy
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

pytest                                                # 33 tests in a few seconds, no dataset needed

python -m src.evaluate --model cnn --download         # first run downloads CIFAR-10 (about 170 MB) to data/; prints 72.14%
python -m src.evaluate --model cnn --transform train  # original scoring with augmented test images: 69.85% with the default seed
python -m src.evaluate --model feedforward            # prints 42.46%
```

Training takes longer. Each command writes to `runs/` and never overwrites `weights/`.
```bash
python -m src.train --model cnn                       # 5 epochs, 2 to 3 minutes on a 4-core CPU
python -m src.train --model resnet18                  # downloads torchvision's ImageNet ResNet-18 (about 45 MB) first
python -m src.evaluate --model resnet18 --weights runs/cifar10_resnet18.pth
```

## Project structure
```text
cv-build-vs-buy/
├── src/
│   ├── data.py              # transforms, seeded 40k/10k split, data loaders
│   ├── models.py            # Classifier interface and the three models
│   ├── train.py             # training command, original settings by default
│   └── evaluate.py          # test-set scoring command
├── tests/                   # pytest suite, runs without the dataset
│   └── fixtures/
│       └── reference_outputs.pt   # outputs recorded from the original model code
├── weights/
│   ├── cifar10_baseline_ff.pth    # feedforward baseline from the original run (6.6 MB)
│   └── cifar10_custom_cnn.pth     # custom CNN from the original run (4.6 MB)
├── docs/
│   └── build-vs-buy.md      # the recommendation memo
├── requirements.txt
└── pyproject.toml           # pytest settings
```

## Design decisions
- I kept a feedforward baseline to measure what convolutions add. With the same data, optimizer and number of epochs, it reached 45.02% against the CNN's 69.64%.
- I froze the ResNet-18 backbone and trained only a new 10-class head (5,130 parameters), the cheapest form of transfer learning. On 32x32 CIFAR-10 images it reached 41.05%, below the custom CNN.
- All three models share one typed `Classifier` interface, so the same training and scoring code runs all of them.
- The split, shuffling, augmentation and weight initialization are seeded, so a run can be repeated. The training script also reports validation accuracy after every epoch, which the original run didn't track.
- The original run applied the training augmentation to the test images too, so its scores change slightly each time the test set is scored. I kept those as the headline results because they're what I submitted, and `--transform train` reproduces them. Scoring now defaults to a fixed evaluation transform.
- I included my two trained weight files so the results can be checked without training. The ResNet-18 file is 44.8 MB, and nearly all of it is torchvision's pretrained ImageNet backbone, which torchvision downloads on its own, so I left it out. `python -m src.train --model resnet18` retrains the head in under 2 minutes on a 4-core CPU, after the download.

## What I'd do next
- Train longer and tune the learning rate, batch size and dropout. The CNN's training loss was still falling when it stopped at five epochs (0.9767 to 0.9060 in the last epoch).
- Pick the number of epochs and the settings on the validation split, which is now tracked every epoch, and use the test set only once at the end.
- Revisit transfer learning and deeper architectures. My ResNet-18 saw 32x32 images, much smaller than the 224x224 images its ImageNet weights were trained on, so resizing the inputs and fine-tuning the last block would be my first test.
- Look at the weak classes before any production use. In the re-check the CNN gets 42.8% of birds and 62.3% of cats right, against 88.1% of trucks.

---
<sub>Built by <b>Shane Lester</b>, data analytics director building AI products for pricing, billing and data quality. <a href="https://www.linkedin.com/in/shane-l">LinkedIn</a> · <a href="https://github.com/Shane-Lester100">GitHub</a></sub>
