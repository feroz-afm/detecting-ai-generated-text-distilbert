# Detecting AI-Generated Text: Truth or Machine

DistilBERT fine-tuned with KerasNLP to classify essays as human-written or AI-generated.

## Dataset

- `llm-detect-ai-generated-text` (Kaggle): `train_essays.csv` (1,378 essays across two prompts), `test_essays.csv`, and `train_prompts.csv`.
- `daigt-proper-train-dataset` (Kaggle): `train_drcat_04.csv`, 44,206 extra labelled essays added to training.
- The original training set is heavily imbalanced: the notebook reports 1,375 human essays and 3 AI essays.

## Method

- Concatenate the original and DAIGT training essays (45,584 in total).
- Split 67% train / 33% test with `random_state=42`.
- DistilBERT base (uncased) from KerasNLP, 512-token sequences, a 2-class head, Adam with learning rate 5e-4.
- The backbone is frozen, so only the classification head is trained.
- One epoch, batch size 64.

## Results

| Split | Accuracy | Loss |
|---|---|---|
| Train (final epoch) | 92.66% | 0.1779 |
| Validation | 89.56% | 0.2725 |

Held-out confusion matrix (15,043 samples), accuracy about 89.6%:

| True \ Predicted | Human | AI |
|---|---|---|
| Human | 8,691 | 1,548 |
| AI | 23 | 4,781 |

## How to run

The notebook was written for Kaggle with a GPU. To run it elsewhere, point `DATA_DIR` and the DAIGT CSV path at local copies of the datasets, then:

```bash
pip install -r requirements.txt
jupyter notebook detecting-ai-generated-text-truth-or-machine.ipynb
```

## Limitations

- Training ran for a single epoch.
- About 15% of human essays in the held-out split were flagged as AI (1,548 of 10,239).
- The notebook's image attachment is not included in the repository, so that image will not render.
