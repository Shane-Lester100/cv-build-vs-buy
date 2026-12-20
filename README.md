<div align="center">

# Build vs. Buy for Image Classification

**Three PyTorch models on CIFAR-10 and a build-or-buy decision: a pretrained ResNet-18 reaches 85.9%, well past the vendor's 70% benchmark**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Dataset](https://img.shields.io/badge/data-CIFAR--10-555555)
![Topic](https://img.shields.io/badge/topic-transfer%20learning-555555)

</div>

A company can license a vendor's image classifier, rated at 70% on CIFAR-10, or build its own. This project answers that question with evidence: a feedforward baseline, a custom CNN, and a pretrained ResNet-18, all trained and tested on the same data, followed by a recommendation. It also shows how much a pretrained model's setup matters. The same ResNet-18 scored 41% with the wrong input pipeline and 86% with the right one.

## At a glance
| | |
|---|---|
| **Problem** | Decide whether to build an image classifier in-house or buy a vendor's 70%-accurate model. |
| **Approach** | Train three models on one seeded 40,000 / 10,000 / 10,000 split with augmentation: a feedforward baseline, a custom CNN, and an ImageNet-pretrained ResNet-18 with a frozen backbone and a new head. Compare test accuracy against the vendor benchmark. |
| **Result** | Pretrained ResNet-18 **85.92%**, custom CNN 69.64%, feedforward 45.02%. Building on a pretrained model beats buying. |
| **Stack** | Python, PyTorch, torchvision, Jupyter, Apple MPS |

## How it works
- **Data:** CIFAR-10 (60,000 32x32 color images in 10 classes), split into training, validation and test sets with a fixed seed. Training images get random crops and flips.
- **Feedforward baseline:** a three-layer fully connected network, to measure what convolutions add.
- **Custom CNN:** three convolution and max-pooling blocks (32, 64 and 128 filters), then two fully connected layers with dropout, trained from scratch (1.1 million parameters).
- **Pretrained ResNet-18:** ImageNet weights with the backbone frozen and a new 10-class head, the cheapest form of transfer learning.

## Results
| Model | Test accuracy |
|---|---:|
| Feedforward baseline | 45.02% |
| Custom CNN | 69.64% |
| **Pretrained ResNet-18** | **85.92%** |

The custom CNN comes within half a point of the vendor's 70%. The pretrained ResNet-18 clears it by 16 points while training only its final layer, so the recommendation is to build on a pretrained model rather than buy.

## Getting the pretrained model right
The first ResNet-18 setup scored only 41.05%, below the feedforward baseline, which would have made transfer learning look useless. Four setup choices caused it:
- **Input size:** it was fed 32x32 images, though its weights were trained on 224x224.
- **Normalization:** inputs were scaled to -1 to 1 instead of ImageNet's mean and standard deviation.
- **BatchNorm mode:** the frozen backbone's BatchNorm layers stayed in training mode, so their pretrained statistics were overwritten.
- **Training length:** only 3 epochs.

Upsampling inside the model, switching to ImageNet normalization, keeping the frozen layers in eval mode and training for 8 epochs brought it to 85.92%.

## What I'd do next
- Fine-tune the last ResNet block as well as the head.
- Repeat the runs on several seeds to put error bars on each number.
- Test on images from the business's own domain, since CIFAR-10 is a benchmark, not production data.

## Files
| File | What it is |
|---|---|
| `cifar10_build_vs_buy.ipynb` | All three models, training, evaluation and the recommendation, with outputs |
| `cifar10_custom_cnn.pth`, `cifar10_baseline_ff.pth` | Trained weights for the CNN and the feedforward model |

Originally a Udacity course project (Introduction to Machine Learning with PyTorch, 2026); Udacity provided the base notebook. I wrote this README in collaboration with Claude.

---
<sub>Built by <b>Shane Lester</b>. <a href="https://www.linkedin.com/in/shane-l">LinkedIn</a> · <a href="https://github.com/Shane-Lester100">GitHub</a></sub>
