# Transfer Learning on Stanford Cars (196 classes)

Fine-grained car classification (make, model and year) with pretrained models from the Hugging Face Hub, compared against a CNN trained from scratch. Everything was trained on a laptop GPU (GTX 1050 Ti, 4 GB VRAM), so part of the project was working within that budget.

**Result:** fine-tuning a pretrained ResNet-50 at 288 px reaches **86.2 % top-1 test accuracy** (196 classes, about 33 training images per class). Training only the classification head of a frozen ResNet-18 reaches 28.6 %. My own 6-conv CNN from Project 1 did not learn on this dataset at all.

## Results

All runs use the same data split and seed (42). Accuracy is top-1. The test accuracy is measured once per run, on the checkpoint with the best validation accuracy.

| Run | Model | Trained layers | Image size | Epochs | Val acc | Test acc | Test loss | Time |
|---|---|---|---|---|---|---|---|---|
| `head_only` | ResNet-18 | head only (100,548 of 11.3M params) | 244 | 20 | 0.2873 | 0.2862 | 3.430 | 14.7 min |
| `finetune` | ResNet-18 | all | 244 | 30 | 0.7815 | 0.7831 | 0.803 | 27.2 min |
| `finetune_288` | ResNet-18 | all | 288 | 20 | 0.8226 | 0.8157 | 0.683 | 28.4 min |
| `resnet50_288` | ResNet-50 | all (23.9M params) | 288 | 10 | 0.8717 | **0.8616** | 0.477 | 44.0 min |
| `scratch` | own 6-conv CNN (4.5M params) | all, random init | 128 | 20 | 0.0086 | 0.0085 | 5.278 | 12.5 min |

Chance level for 196 classes is 0.51 %. The `scratch` loss of 5.278 equals ln(196), which is exactly the loss of a model that outputs uniform probabilities, so it never learned (see [From-scratch CNN](#from-scratch-cnn-a-negative-result)).

Learning curves are in `outputs/<run>/learning_curves.png`. Each run folder also holds `results.json`, `classification_report.txt` and `top_confusions.txt`.

### Development Log

Each step changed one thing. The early output folders were overwritten when I re-ran under the same name, so these numbers come from my console logs. Since then every experiment gets its own run name.

| Step | Change | Val acc | Test acc | Verdict |
|---|---|---|---|---|
| 1 | Fine-tune ResNet-18, 20 epochs, 224 px, mild augmentation, backbone lr 1e-4 | 0.6538 | 0.6629 | Overfits: train accuracy about 0.90 |
| 2 | Wider random crop (scale 0.5-1) and label smoothing 0.1 | 0.6415 | 0.6534 | Within noise, no gain |
| 3 | Add `TrivialAugmentWide` | 0.6219 | 0.6377 | Train accuracy fell to about 0.72 (gap closed), but 20 epochs is too short for strong augmentation |
| 4 | Backbone lr 3e-4, 30 epochs (final `finetune` config) | 0.7815 | 0.7831 | Large gain: the backbone had been learning too slowly |
| 5 | 288 px instead of 244 px, batch 64 | 0.8226 | 0.8157 | +3.3 test points, and only 20 epochs needed |
| 6 | ResNet-50 instead of ResNet-18 | 0.8717 | 0.8616 | +4.6 test points at half the epochs |

Label smoothing is not used in the final runs (plain cross-entropy). Its loss values are not comparable with the others, so steps 2 and 3 were judged on accuracy only.

## What I did

### 1. Data

- Dataset: [`tanganke/stanford_cars`](https://huggingface.co/datasets/tanganke/stanford_cars) from the Hugging Face Hub, with 196 classes, 8,144 training images and 8,041 test images.
- Exploration in `dataset_explore.ipynb`:
  - Train classes are fairly balanced: 41.6 images per class on average, minimum 24, maximum 68.
  - Image sizes vary from 112x84 to 3264x2448 (median about 630x404), and all images are RGB.
  - Aspect ratios cluster around 1.33 and 1.5.
  - A sample grid showed rotated cars, cars in the background, objects on the cars and some poor-quality images.
- Split: a stratified 80/20 split of the training set gives 6,515 training and 1,629 validation images. The official test set is only used for the final number of each run.
- The dataset also ships seven corrupted test-only splits (noise, blur, JPEG, and so on). I did not use them for training or validation. They are reserved for a robustness evaluation.

### 2. Input pipeline (`data.py`)

- Resize to a square (images are squashed to the target size), then augmentation on the resized image, then conversion to a tensor and ImageNet mean/std normalization. Resizing first keeps the augmentation cheap on large JPEGs.
- Training augmentation: `RandomResizedCrop` (scale 0.5-1, ratio 0.9-1.1), horizontal flip and `TrivialAugmentWide`. Validation and test only resize and normalize.
- The Hugging Face dataset is decoded one row at a time in `__getitem__` instead of loading a whole image column into memory.
- `num_workers=2` on Windows needs the `if __name__ == "__main__":` guard, because workers are started with spawn.

### 3. Models and training (`model.py`, `engine.py`, `train.py`)

- Pretrained ResNets come from the Hub through `timm` (`resnet18.a1_in1k`, `resnet50.a1_in1k`). The classifier is replaced by a new 196-class layer.
- **Head only:** the backbone is frozen and its BatchNorm layers are put back into eval mode every epoch. Calling `model.train()` would otherwise keep updating the running statistics of the frozen layers.
- **Fine-tuning:** all layers are trained with discriminative learning rates, 1e-3 for the new head and 3e-4 for the pretrained backbone, through optimizer parameter groups.
- AdamW (weight decay 0.01 for the head-only run, 0.1 for fine-tuning), cosine learning-rate schedule, cross-entropy loss. The best checkpoint on validation accuracy is kept.
- Every run is defined in the `RUNS` dictionary of `config.py`: model, image size, batch size, epochs and learning rates. Running a new experiment means adding a new entry with a new name.

## Findings

**1. Fine-tuning beats a frozen backbone by a wide margin.** With the backbone frozen, a linear head on ImageNet features reaches 28.6 %. Cars differ from each other in small details that the generic features do not separate. Updating the whole network reaches 78 % with the same model.

**2. The backbone learning rate mattered more than regularization.** Steps 2 and 3 (stronger crop, label smoothing, `TrivialAugmentWide`) did not help or lowered accuracy, because the model was undertrained at 20 epochs. Raising the backbone lr from 1e-4 to 3e-4 (and training for 30 epochs) gave about 15 points over step 3. These two changes were made together, so I cannot say how much each contributed.

**3. Resolution matters for fine-grained classes.** Going from 244 to 288 px improved test accuracy by 3.3 points with fewer epochs (20 instead of 30). Details such as grilles and headlights are lost at lower resolution.

**4. A bigger backbone helps further.** ResNet-50 at 288 px beat ResNet-18 by 4.6 test points with half the epochs, at about 1.5x the training time (44 vs 28 min). Its curves are still improving at epoch 10 (train about 0.93, val about 0.87), so more epochs would probably help. The comparison is not perfectly fair because ResNet-50 had fewer epochs, which makes its advantage a lower bound.

**5. The remaining errors are mostly near-identical variants.** The most frequent confusions in the two best runs are the same pairs of vehicles that differ by trim, body style or model year:
- BMW 6 Series Convertible 2007 and BMW M6 Convertible 2010 (14-15 errors)
- Dodge Sprinter Cargo Van 2009 and Mercedes-Benz Sprinter Van 2012 (13-15)
- Ferrari 458 Italia Coupe and Convertible 2012 (10-14)
- Audi TT Hatchback 2011 and Audi TTS Coupe 2012 (11-12)
- Audi S5 and A5 Coupe 2012, and the Chevrolet Express Van and Cargo Van 2007

These are hard even for a person, so the remaining gap to 100 % is largely this ambiguity. Top-5 accuracy would show how often the right model is at least among the candidates, but I did not compute it.

### From-scratch CNN: a negative result

The `scratch` run uses the 6-conv CNN from my [CIFAR-10 project](../CNN_From_Scratch) (three blocks of two conv + BatchNorm + ReLU layers, channel dropout, flatten, one hidden layer), trained from random weights on the same pipeline.

- **What happened:** the training and validation loss stay at ln(196) = 5.278 from the second epoch on, and the accuracy stays at the same 0.83-0.86 %. The model predicts the same class for every image.
- **Two attempts:** 244 px with lr 1e-3 (interrupted after 11 epochs) and 128 px with lr 3e-4 (20 epochs) behaved identically.
- **Possible causes, not confirmed:**
  - The flatten layer feeds a very large hidden layer (32,768 inputs at 128 px, 115,200 at 244 px), which can blow up or kill the ReLUs early in training with Adam.
  - The network is small and its units only see about 36x36 px patches, too little for car models.
  - There are about 33 images per class for 196 classes, plus strong augmentation, so the learning signal is weak.
- **Not done:** I stopped here. The next diagnostic would be to overfit a single batch (the loss should fall towards zero), then try global average pooling instead of the flatten layer, and a run without augmentation.

The takeaway for the comparison is that on a small fine-grained dataset, pretrained features are not just a speed-up: the pretrained ResNets reach 78-86 % where my from-scratch CNN did not get off the ground.

## Limitations

- **Single seed (42).** On 1,629 validation images the standard error of an accuracy near 80 % is about 1 point, so I treat validation differences below roughly 1.5 points as noise. The test set (8,041 images) is less noisy, about 0.4 points.
- **The runs differ in more than one setting.** Image size, epochs and batch size changed along with the model in several rows, so the table gives the effect of each step, not a controlled ablation of every factor.
- **Image size of `head_only` and `finetune` is 244 px** (the value in `config.py`), not the more common 224. Both numbers are in the same range, but be careful when comparing them with 224 px results elsewhere.
- Test accuracy was recorded for every run, but runs were compared on the validation set.

## Possible Improvements

- Diagnose the from-scratch CNN (single-batch test, global average pooling, no augmentation), or replace the flatten layer and add a fourth block.
- Compare ConvNeXt-Tiny (`convnext_tiny.in12k_ft_in1k`), which has similar cost to ResNet-50 but was pretrained on more data.
- Train ResNet-50 for more epochs, and compute top-5 accuracy and flip test-time augmentation.
- Evaluate robustness on the seven corrupted test splits.
- Project 3: fine-tune a vision transformer (for example EVA02-Tiny) on the same data for a CNN vs transformer comparison.

## Reproduce

Requirements: Python with PyTorch, torchvision, `timm`, `datasets`, scikit-learn and matplotlib. The first run downloads the dataset (about 2 GB) from the Hugging Face Hub. Setting an `HF_TOKEN` (`hf auth login`) gives faster, authenticated downloads.

```bash
python train.py --run head_only
python train.py --run finetune
python train.py --run finetune_288
python train.py --run resnet50_288
python train.py --run scratch
```

Each run writes its results to `outputs/<run>/`. Model weights (`best_model.pt`) are not committed.

## Project structure

```
config.py              run definitions (RUNS), dataset constants, seed
data.py                dataset wrapper, transforms, train/val/test loaders
model.py               scratch CNN, timm model builder, optimizer builder
engine.py              train / evaluate / fit loops
train.py               entry point: python train.py --run <name>
plots.py, utils.py     learning curves, seed, device, helpers
test.py                sanity checks for the loaders
dataset_explore.ipynb  dataset exploration
outputs/<run>/         results.json, learning_curves.png, classification_report.txt, top_confusions.txt
```
