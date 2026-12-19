# CNN from Scratch: Fashion-MNIST and CIFAR-10

Image classification with convolutional neural networks that I designed and trained from scratch in PyTorch (no pretrained weights). The project starts with a first model on Fashion-MNIST, then uses CIFAR-10 to work through the typical improvement steps one at a time: regularization, learning-rate scheduling and depth. Everything was trained on a laptop GPU (GTX 1050 Ti, 4 GB).

**Result:** on CIFAR-10 the test accuracy went from **70.4 % (first model) to 86.2 % (final model, 0.55M parameters)**. An earlier version without convolutional dropout reached 88.6 %, but it overfitted (see [Findings](#findings)).

## Results

### CIFAR-10

CIFAR-10 has 50,000 training and 10,000 test images (10 classes, 32x32 RGB). I split the training set 80/20 (stratified) into 40,000 training and 10,000 validation images. The test accuracy is measured once per run, on the checkpoint with the best validation accuracy. Seed 42, Adam (lr 1e-3), batch size 128.

| Run | Model | Added in this step | Epochs | Val acc | Test acc | Test loss | Params | Time |
|---|---|---|---|---|---|---|---|---|
| `baseline` | 2 conv layers | nothing (reference) | 10 | 0.7064 | 0.7041 | 0.887 | 545,098 | 1.2 min |
| `final` | 2 conv layers | augmentation, BatchNorm, dropout after `fc1` | 50 | 0.7653 | 0.7627 | 0.683 | 545,290 | 10.3 min |
| `final_cosine` | 2 conv layers | cosine learning-rate schedule | 50 | 0.7722 | 0.7733 | 0.666 | 545,290 | 9.2 min |
| 3-conv* | 3 conv layers | one more conv block | 50 | 0.8437 | 0.8368 | 0.483 | 357,258 | 8.4 min |
| 6-conv* | 6 conv layers | two convs per block | 50 | 0.8874 | 0.8860 | 0.391 | 551,466 | 9.7 min |
| `final_cosine_deep` | 6 conv layers | channel dropout after each block | 50 | 0.8658 | **0.8617** | 0.414 | 551,466 | 9.8 min |

\* The output folders of these two runs were overwritten by the next experiment under the same name, so their numbers come from my console logs. `outputs/cifar10_final_cosine_deep/` now holds the last row.

Learning curves and confusion matrices of the final model:

![Learning curves of the final model](outputs/cifar10_final_cosine_deep/learning_curves.png)
![Confusion matrix of the final model](outputs/cifar10_final_cosine_deep/confusion_matrix.png)

Per-class results of the final model (`classification_report.txt`): automobile (F1 0.94), ship and truck (0.92) are the easiest classes, and cat (0.72), dog (0.79) and bird (0.81) the hardest. In the baseline run, cats were mostly confused with dogs.

### Fashion-MNIST (first notebook)

`CNN_From_Scratch.ipynb` builds the first pipeline on Fashion-MNIST (10 classes, 28x28 grayscale, 10% of the training set held out for validation).

| Model | Epochs | Test acc | Test loss |
|---|---|---|---|
| 2-conv CNN | 10 | 0.9173 | 0.243 |
| same, with BatchNorm and dropout 0.2 | 5 | 0.9119 | 0.243 |

The regularization gave no improvement here (and ran for only 5 epochs, so it is not a clean comparison). Both models struggled most with the "Shirt" class (F1 0.72-0.76), which is confused with T-shirt, pullover, dress and coat. Fashion-MNIST is too easy to show the benefit of these techniques, which is why I moved to CIFAR-10.

## What I did

### Data pipeline (`data.py`)
- Datasets come from the Hugging Face Hub (`uoft-cs/cifar10`, `zalando-datasets/fashion_mnist`).
- All images are decoded once into uint8 tensors held in RAM, so an epoch takes only about 11 s on this GPU.
- Normalization with per-channel mean and standard deviation computed from the training split.
- Training augmentation (CIFAR-10): random crop with 4 px padding and random horizontal flip. Validation and test data are not augmented.

### Model (`model.py`)
- **Baseline:** two conv layers (32 and 64 channels, 3x3, each followed by 2x2 max-pooling), then a 128-unit hidden layer and a 10-class output. Almost all of its 545k parameters sit in the first fully connected layer.
- **Regularized version:** BatchNorm after each conv layer and dropout (p = 0.2) after the hidden layer.
- **Deeper versions:** conv blocks of `conv - BN - ReLU - max-pool`. The final model has three blocks (32, 64, 128 channels) with **two convs each** (6 conv layers in total), and `Dropout2d` (p = 0.2) after each block. `Dropout2d` drops whole feature channels, which suits conv features better than dropping single activations.

### Training (`engine.py`, `train.py`)
- Cross-entropy loss, Adam, optional cosine learning-rate schedule, best checkpoint by validation accuracy, test evaluation once at the end.
- Each experiment is a named entry in the `RUNS` dictionary in `config.py`, so a run is reproducible from one command. Each run saves `results.json`, a classification report, learning curves and a confusion matrix.

## Findings

Each step changed one thing:

1. **The baseline overfits clearly.** In the notebook run the validation loss stops improving after about 5 epochs while the training loss keeps falling, and training accuracy reaches about 0.91 against 0.71 on validation.
2. **Augmentation, BatchNorm and dropout improved test accuracy by 5.9 points** (70.4 % to 76.3 %). Afterwards the train accuracy (about 0.71) was *below* the validation accuracy (about 0.76), which means the model had stopped overfitting and was now limited by its capacity and training length, so I trained for 50 epochs.
3. **The cosine schedule gave about 1 point** (76.3 % to 77.3 %). It is a small gain, close to the noise level, but it is free.
4. **Depth was the biggest lever.** Adding a third conv block gave +6.4 points (83.7 %), and two convs per block gave another +4.9 (88.6 %). A likely reason is the receptive field: with 3x3 convs, 2 conv layers see only about 10x10 pixels of a 32x32 image, 3 layers about 22x22, and 6 layers about 36x36. The deeper models can therefore combine information from the whole object.
5. **The 6-conv model started to overfit.** Training accuracy reached about 0.95 against about 0.89 on validation. Adding channel dropout after each block closed the gap, but it cost 2.4 points of peak test accuracy (88.6 % to 86.2 %). I kept this version as the final model because its training and validation curves agree, but if only accuracy mattered the earlier one is better. I did not tune the dropout rate.

## Limitations

- **Single seed.** With 10,000 test images the standard error of an accuracy around 86 % is about 0.35 points, so differences below roughly 1 point (for example the cosine schedule) should be treated as noise.
- **Numbers from the scripts and from the notebooks differ slightly** (for example the baseline test accuracy is 70.4 % in `train.py` and 71.5 % in the first notebook) because the epochs and the training-validation split were not identical. The tables above use the script runs.
- The 3-conv and 6-conv rows come from console logs, not from saved files (see the note under the results table).
- The Fashion-MNIST comparison uses different epoch counts (10 vs 5).

## Possible Improvements

- Tune the channel-dropout rate, add weight decay and stronger augmentation (for example Cutout or MixUp) to keep the 88 % level without the overfitting.
- Replace the flatten layer by global average pooling and add skip connections (ResNet-style).
- Repeat the best runs with several seeds to put error bars on the comparison.
- **Done in the next project:** transfer learning with pretrained models on a harder dataset ([TransferLearning_Cars](../TransferLearning_Cars)).

## Reproduce

Requirements: Python with PyTorch, torchvision, `datasets`, scikit-learn and matplotlib.

```bash
python train.py --dataset cifar10 --run baseline
python train.py --dataset cifar10 --run final
python train.py --dataset cifar10 --run final_cosine
python train.py --dataset cifar10 --run final_cosine_deep
python train.py --dataset fashion_mnist --run baseline
```

Results are written to `outputs/<dataset>_<run>/`. Model weights (`best_model.pt`) are not committed.

## Project structure

```
config.py                 dataset settings and run definitions
data.py                   dataset loading, tensors in RAM, transforms, loaders
model.py                  CNN definitions
engine.py                 train / evaluate / fit loops
train.py                  entry point: python train.py --dataset <name> --run <name>
plots.py, utils.py        learning curves, confusion matrix, seed, device, helpers
CNN_From_Scratch.ipynb    first notebook: Fashion-MNIST
02_cifar10.ipynb          second notebook: CIFAR-10 baseline and first improvements
outputs/<dataset>_<run>/  results.json, classification_report.txt, plots
```
