# Build vs. buy: CIFAR-10 image classifier

**Recommendation:** build on our custom CNN rather than buying the vendor's model right away, and give it more tuning and validation before it goes into production.

## The decision

We can license a vendor's image classifier, benchmarked at 70% accuracy on CIFAR-10, or build our own. The project brief set 45% as the minimum acceptable accuracy and the vendor's 70% as the number to match.

## What I compared

I trained three PyTorch models on the same 40,000 training images and scored each one on the 10,000-image CIFAR-10 test set.

| Model | Approach | Test accuracy |
|---|---|---|
| Feedforward baseline | Flattened pixels, layers of 3072, 512, 128 and 10 units | 45.02% |
| Custom CNN | Three conv/pool blocks (32, 64 and 128 filters), dropout 0.25, two fully connected layers | **69.64%** |
| Frozen ResNet-18 | ImageNet-pretrained backbone, frozen, with a new 10-class head | 41.05% |

All three used random-crop and horizontal-flip augmentation and the Adam optimizer at a learning rate of 0.001, for 5, 5 and 3 epochs.

## Why build

Our best model, the custom CNN, reached 69.64% test accuracy, very close to the vendor's 70% benchmark.

## Why it isn't production-ready

The CNN is still far below the strongest published CIFAR-10 results. It shouldn't be considered production-ready without more tuning and validation.

## How I'd improve it

- Train longer. Training stopped after five epochs while the loss was still falling.
- Tune the hyperparameters.
- Separate the training and test transforms.
- Consider transfer learning or a deeper architecture.

## When buying is the better call

If the business needs a reliable solution immediately, buying may still be the safer choice. If cost and learning are the priorities, continuing to build is reasonable.

---

### Re-check added when this repository was published

One of the improvements above, separating the training and test transforms, can be tested on the saved weights without retraining. When the test images are only converted and normalized, with no random crop or flip, the same CNN scores 72.14% (95% interval 71.25% to 73.01%). The feedforward and ResNet-18 models score lower that way, at 42.46% and 39.54%. The submitted result stays 69.64%, and the recommendation doesn't change: the CNN is still the model to build on, and the other improvements still apply before production. The [README](../README.md#results) explains how each number was produced.
