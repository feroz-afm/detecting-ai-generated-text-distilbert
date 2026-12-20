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
