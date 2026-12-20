# Detecting AI-Generated Text: Truth or Machine

A binary classifier that labels an essay as **human-written (0)** or **AI-generated (1)**.
It fine-tunes DistilBERT from KerasNLP on the Kaggle *LLM - Detect AI Generated Text* competition data, plus the extra labelled DAIGT essays.

## Results

On the held-out 33% test split (15,043 essays), the model gets **about 89.6% accuracy** (13,472 correct).

| Split | Accuracy | Loss |
|---|---|---|
| Train (final epoch) | 92.66% | 0.1779 |
| Validation | 89.56% | 0.2725 |

![Confusion matrix on the held-out split](docs/confusion_matrix.png)

Most errors are human essays flagged as AI. Of 10,239 human essays in the test split, 1,548 were misclassified. Only 23 of 4,804 AI essays were missed.

## Repository contents

| File | Purpose |
|---|---|
| `detecting-ai-generated-text-truth-or-machine.ipynb` | Full pipeline: data exploration, preprocessing, model, training, evaluation |
| `requirements.txt` | Pinned TensorFlow 2.18 and KerasNLP 0.18.1 |
| `.gitignore` | Ignores caches, virtual environments and generated submissions |

## Dataset

- **`llm-detect-ai-generated-text`** (Kaggle): `train_essays.csv` has 1,378 essays across two prompts. `test_essays.csv` and `train_prompts.csv` are also used.
- **`daigt-proper-train-dataset`** (Kaggle): `train_drcat_04.csv` adds 44,206 labelled essays to training.
- The original training set is heavily imbalanced: the notebook reports 1,375 human essays and only 3 AI essays.

## Method

1. Concatenate the original and DAIGT training essays (45,584 in total).
2. Split 67% train / 33% test with `random_state=42`.
3. Load DistilBERT base (uncased) from KerasNLP, with 512-token sequences and a 2-class head.
4. Freeze the backbone, so only the classification head is trained.
5. Compile with Adam (learning rate 5e-4) and sparse categorical cross-entropy from logits.
6. Train for one epoch with batch size 64.

## Quick start

The notebook was written for Kaggle with a GPU. To run it elsewhere:

1. Download both Kaggle datasets and point `DATA_DIR` and the DAIGT CSV path in the notebook to your local copies.
2. Install the dependencies and open the notebook:

```bash
pip install -r requirements.txt
jupyter notebook detecting-ai-generated-text-truth-or-machine.ipynb
```

## Limitations

- Training ran for a single epoch, so the model is an early baseline.
- About 15% of human essays in the test split were flagged as AI.
- The notebook's image attachment is not included in this repository, so that image will not render.

## Future work

- Train for more than one epoch, with early stopping on validation loss.
- Unfreeze the DistilBERT backbone and fine-tune it with a lower learning rate.
- Reduce false positives on human essays, the main source of error.
- Balance the original imbalanced source with class weights or resampling.
- Compare against a simple TF-IDF and logistic regression baseline.
- Report accuracy per prompt, since the data uses two different prompts.
- Add a small inference script that scores new essays from a file.
