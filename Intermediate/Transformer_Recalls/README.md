# Classifying NHTSA vehicle recalls with transformers

Given the text of a vehicle recall, predict which component category it belongs to (20 classes).

The project compares four approaches on the same data split:

1. A majority-class baseline
2. TF-IDF with logistic regression
3. A transformer encoder written from scratch in PyTorch
4. A fine-tuned DistilBERT

The main goal was to build and understand a transformer, then measure it honestly against a simple baseline and a pretrained model.

## Data

Source: recall flat files from the US National Highway Traffic Safety Administration (NHTSA).

- [FLAT_RCL_PRE_2010.zip](https://static.nhtsa.gov/odi/ffdd/rcl/FLAT_RCL_PRE_2010.zip)
- [FLAT_RCL_POST_2010.zip](https://static.nhtsa.gov/odi/ffdd/rcl/FLAT_RCL_POST_2010.zip)

The files are tab-delimited and have no header. `data_prep.py` reads the 29 column names from NHTSA's data dictionary, `RCL.txt`.

**Input text:** `DESC_DEFECT`, `CONEQUENCE_DEFECT` (spelled this way in the source) and `CORRECTIVE_ACTION`, joined together.

**Label:** the part of `COMPNAME` before the first `:`.

### Preparation

The raw files have many rows per recall campaign (one per make, model, year and component), so they are first reduced to one row per campaign.

| Step | Campaigns removed | Campaigns left |
|---|---|---|
| Vehicle recalls only (`RCLTYPECD = V`) | | 26,568 |
| Several top-level components | 1,516 | 25,052 |
| Fewer than 20 words of text | 2,169 | 22,883 |
| Identical text with different labels | 23 | 22,860 |
| Classes with fewer than 300 campaigns (22 classes) | 1,748 | **21,112** |

### Split

80/10/10, stratified by class. Campaigns with identical text (ignoring case and spacing) are kept in the same split, so the same text cannot appear in both training and evaluation.

| Split | Campaigns |
|---|---|
| Train | 16,889 |
| Validation | 2,111 |
| Test | 2,112 |

The classes are imbalanced: the largest, `EQUIPMENT`, has about ten times as many examples as the smallest, `PARKING BRAKE`. For this reason **macro-F1** is the main metric.

## Models

**Majority class.** Always predicts `EQUIPMENT`.

**TF-IDF + logistic regression.** Unigrams and bigrams (98,628 features), sublinear term frequency, balanced class weights, `C=10`.

**Transformer from scratch.** An encoder-only classifier; attention, multi-head attention, feed-forward, encoder block and embeddings are written by hand in `transformer.py`.

- 4 layers, 4 heads, `d_model` 256, feed-forward width 1024
- Pre-LayerNorm blocks, learned positional embeddings, mean pooling over real tokens
- 11.0 million parameters, weights initialised randomly
- Uses the DistilBERT **tokenizer** only, none of its weights
- AdamW, learning rate 3e-4, weight decay 0.01, 500 warmup steps then linear decay, gradient clipping 1.0, batch size 32, dropout 0.3

**DistilBERT.** `distilbert-base-uncased` with a new 20-class head, all layers fine-tuned. 67.0 million parameters, learning rate 3e-5, batch size 16, 3 epochs.

Both neural models use a maximum of 256 tokens. The checkpoint with the best validation macro-F1 is kept.

## How to run

Install the dependencies:

```
pip install torch transformers scikit-learn pandas pyarrow numpy matplotlib
```

Download and unzip both data files and `RCL.txt` into a `data/` folder, then set `DATA_DIR` in `config.py` to that folder.

```
python data_prep.py                            # build train/val/test splits
python baselines.py --run baseline_majority
python baselines.py --run baseline_tfidf
python train.py --run tf_base                  # transformer from scratch
python train.py --run distilbert_ft            # fine-tuned DistilBERT
python models_benchmark.py                     # score the test set
```

Each training run writes to `outputs/<run name>/` and will not overwrite an existing run.

## Project structure

| File | Purpose |
|---|---|
| `config.py` | Paths, seed and the settings of every run |
| `data_prep.py` | Cleaning, labelling and splitting |
| `data_exploration.ipynb` | Exploration of the raw data |
| `data.py` | Tokenization, dataset and data loaders |
| `baselines.py` | Baselines, metrics and output saving |
| `transformer.py` | The transformer written from scratch |
| `engine.py` | Training and evaluation loops, early stopping |
| `train.py` | Runs one neural experiment |
| `models_benchmark.py` | Final comparison on the test set |

## Results

### Test set

The test set was scored once, after all models were final.

| Model | Accuracy | Macro-F1 | Weighted F1 | Training time |
|---|---|---|---|---|
| TF-IDF + logistic regression | 0.886 | 0.892 | 0.886 | 40 s |
| Transformer from scratch | 0.866 | 0.872 | 0.865 | 13 min |
| DistilBERT, fine-tuned | **0.891** | **0.896** | **0.891** | 70 min |

Hardware: Intel i5-8300H, 8 GB RAM, NVIDIA GTX 1050 Ti (4 GB).

**DistilBERT ranks first, but its lead over TF-IDF is too small to matter.** The difference is 0.005 in accuracy (about 11 texts), while the standard error of an accuracy measured on 2,112 texts is about 0.007. TF-IDF trains roughly 100 times faster and is the practical choice for this task.

The transformer built from scratch is about 0.02 behind TF-IDF. It has to learn what words mean from fewer than 17,000 texts, whereas DistilBERT starts from pretrained weights.

### Validation set

| Model | Accuracy | Macro-F1 |
|---|---|---|
| Majority class | 0.149 | 0.013 |
| Transformer from scratch, dropout 0.1 | 0.839 | 0.853 |
| Transformer from scratch, dropout 0.3 | 0.846 | 0.854 |
| TF-IDF + logistic regression | 0.872 | 0.880 |
| DistilBERT, fine-tuned | 0.878 | 0.883 |

The ranking is the same as on the test set. The dropout 0.1 figures come from the training log; the saved `tf_base` outputs are from the dropout 0.3 run.

### Overfitting

The scratch transformer overfits quickly. With dropout 0.3, its best epoch is the third; training accuracy then keeps rising to 0.99 while validation loss climbs from 0.58 to 1.07. Raising dropout from 0.1 to 0.3 did not change the best score in any meaningful way.

![Learning curves of the scratch transformer](outputs/tf_base/learning_curves.png)

### Per-class F1 on the test set

| Class | Test examples | TF-IDF | Scratch | DistilBERT |
|---|---|---|---|---|
| AIR BAGS | 94 | 0.954 | 0.958 | 0.953 |
| ELECTRICAL SYSTEM | 211 | 0.860 | 0.817 | 0.865 |
| ENGINE AND ENGINE COOLING | 101 | 0.840 | 0.804 | 0.876 |
| EQUIPMENT | 315 | 0.874 | 0.875 | 0.894 |
| EQUIPMENT ADAPTIVE/MOBILITY | 49 | 0.970 | 0.960 | 0.990 |
| EXTERIOR LIGHTING | 92 | 0.926 | 0.913 | 0.912 |
| FUEL SYSTEM, GASOLINE | 125 | 0.931 | 0.905 | 0.924 |
| LATCHES/LOCKS/LINKAGES | 34 | 0.873 | 0.853 | 0.817 |
| PARKING BRAKE | 31 | 0.867 | 0.833 | 0.885 |
| POWER TRAIN | 119 | 0.893 | 0.845 | 0.857 |
| SEAT BELTS | 89 | 0.955 | 0.946 | 0.950 |
| SEATS | 67 | 0.947 | 0.931 | 0.931 |
| SERVICE BRAKES, AIR | 88 | 0.874 | 0.845 | 0.888 |
| SERVICE BRAKES, HYDRAULIC | 129 | 0.900 | 0.880 | 0.890 |
| STEERING | 148 | 0.925 | 0.888 | 0.923 |
| STRUCTURE | 128 | 0.749 | 0.760 | 0.784 |
| SUSPENSION | 127 | 0.855 | 0.797 | 0.864 |
| VEHICLE SPEED CONTROL | 44 | 0.894 | 0.901 | 0.915 |
| VISIBILITY | 76 | 0.889 | 0.872 | 0.883 |
| WHEELS | 45 | 0.860 | 0.851 | 0.911 |

### Where the models fail

- **`STRUCTURE` is the hardest class** for all three models (F1 0.75 to 0.78). It is often confused with `EQUIPMENT`.
- **Air and hydraulic brakes** are confused about equally often by all three, which suggests that the texts or labels overlap.
- **The scratch transformer** often predicts `ELECTRICAL SYSTEM` for `EQUIPMENT` texts (22 cases).

### Limitations

- The 20 classes do not cover all recalls: small classes and campaigns with several components were removed.
- Only identical texts are grouped before splitting. Very similar recalls may still appear in different splits, which would make the scores optimistic.
- The split is random, so it does not show how well a model handles recalls written after its training data.
- Each neural configuration was trained with a single random seed.

## Possible improvements

**Evaluation**
- Add bootstrap confidence intervals and a paired comparison between TF-IDF and DistilBERT.
- Split by date (train on older recalls, test on newer ones).
- Check for near-duplicate texts across splits.
- Train with several seeds and report the spread.

**Data**
- Merge labels that are renamed versions of the same component, to recover some of the removed classes.
- Treat the task as multi-label, so that campaigns with several components can be kept.
- Measure how much each text field contributes, for example by using the defect description alone. The corrective action may name the faulty part and make the task easier.

**Models**
- Tune the regularisation strength `C` of the logistic regression.
- Pretrain the scratch transformer on the recall texts (masked language modelling), including those removed from the classification task.
- Try a smaller scratch model, and plot macro-F1 against training set size.
- Check how many texts are cut at 256 tokens and whether a longer limit helps.

**Code**
- Use a path relative to the project for `DATA_DIR`.
- Add a `requirements.txt` with pinned versions.
