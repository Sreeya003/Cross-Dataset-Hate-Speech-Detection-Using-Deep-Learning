# Cross-Dataset Hate Speech Detection Using Deep Learning

**Comparing TextCNN and DistilBERT on in-dataset performance and cross-dataset generalization.**

## Overview

A hate speech classifier can perform well on a held-out sample from its training dataset yet struggle with posts collected and labeled elsewhere. This project investigates that gap by training two neural networks on the **Measuring Hate Speech (MHS)** corpus and evaluating them on both unseen MHS comments and the independently annotated **HateXplain** dataset.

The project also includes exploratory analysis of annotation patterns, model error analysis, and a proof-of-concept inference experiment using newly published public Bluesky posts.

## Research Questions

- **RQ1 — In-dataset performance:** How do TextCNN and fine-tuned DistilBERT compare when evaluated on held-out MHS comments?
- **RQ2 — Cross-dataset generalization:** How does each model's performance change on HateXplain, which uses different annotation guidelines and source distributions?

## Datasets

| Dataset | Role | Description |
| --- | --- | --- |
| [Measuring Hate Speech (MHS)](https://huggingface.co/datasets/ucberkeley-dlab/measuring-hate-speech) | Training, validation, internal testing | 135,556 annotation records representing 39,565 unique comments; includes a continuous hate speech severity score. |
| [HateXplain](https://github.com/hate-alert/HateXplain) | External evaluation | 20,148 original posts with *hatespeech*, *offensive*, or *normal* annotations; 19,229 retained after excluding posts without a majority label. |
| [Bluesky Jetstream](https://github.com/bluesky-social/jetstream) | Live inference demonstration | Streams new public posts for model scoring. These posts do not have verified evaluation labels. |

### Label definitions

| Dataset | Hate (`1`) | Non-hate (`0`) |
| --- | --- | --- |
| MHS | `hate_speech_score > 0.5` | `hate_speech_score <= 0.5` |
| HateXplain | `hatespeech` | `offensive` and `normal` |

**Note:** The binary mappings make evaluation possible but do not make the two datasets' annotation frameworks equivalent. MHS derives a severity score using Rasch measurement theory; HateXplain uses majority voting over categorical annotations.

## Project Workflow

```mermaid
flowchart TD
    A[Measuring Hate Speech] --> B[Comment-level aggregation and text cleaning]
    B --> C[Stratified train / validation / test split]
    C --> D[TextCNN training]
    C --> E[DistilBERT fine-tuning]
    D --> F[Held-out MHS evaluation]
    E --> F
    D --> G[External HateXplain evaluation]
    E --> G
    F --> H[Performance comparison and error analysis]
    G --> H
    I[Public Bluesky posts via Jetstream] --> J[Inference demonstration]
```

## Data Preparation and Exploratory Analysis

- Reduced repeated annotation records to **one record per unique comment** before splitting.
- Replaced URLs and account mentions with consistent placeholders while preserving potentially meaningful language and punctuation.
- Created a **70% / 15% / 15% stratified split** for training, validation, and testing.
- Addressed the minority hate class (**26.2%** of MHS comments) with a positive-class loss weight of approximately **2.82**.
- Examined severity-score distributions, platform composition, annotation relationships, target identities, text lengths, and label-construction disagreement.
- Selected a maximum input length of **128 tokens/words** based on token-length analysis (using each model's own tokenizer).

## Models

| Component | TextCNN | DistilBERT |
| --- | --- | --- |
| Text representation | Trainable word embeddings (200 dimensions) | Pretrained WordPiece representations |
| Architecture | Three parallel 1D convolutions (kernel sizes 3, 4, 5), global max pooling | Six-layer transformer encoder with a classification head |
| Regularization | Dropout (0.5), early stopping | Validation-based early stopping |
| Maximum input length | 128 word tokens | 128 WordPiece tokens |
| Output | One binary-classification logit | One binary-classification logit |

Both models were trained with **class-weighted binary cross-entropy**, **AdamW**, a learning-rate warm-up and decay schedule, and validation-based model selection. Classification thresholds were chosen using **validation macro F1**, then kept fixed for both test datasets.

## Evaluation

**Primary metric:** Macro F1-score.  
**Additional metrics:** Precision, recall, accuracy, average precision (AP), confusion matrices, and precision–recall curves.

### Results

The following values come from the saved execution of the project notebook (seed `5305`):

| Model | MHS macro F1 | HateXplain macro F1 | Change | MHS AP | HateXplain AP |
| --- | ---: | ---: | ---: | ---: | ---: |
| TextCNN | 0.727 | 0.631 | −0.096 | 0.649 | 0.508 |
| DistilBERT | **0.770** | **0.681** | **−0.089** | **0.720** | **0.583** |

DistilBERT achieved higher macro F1 on both datasets. A **1,000-resample paired bootstrap**, applied to the fixed trained models' predictions, estimated its macro F1 advantage at approximately **0.042** on MHS (95% CI: **0.030–0.055**) and **0.050** on HateXplain (95% CI: **0.042–0.057**).

Both models performed worse on HateXplain. The observed performance change may reflect differences in language, sampling, class balance, and labeling conventions; this experiment does not isolate the causal contribution of each factor.

## Key Findings

- **Performance transfers imperfectly:** Strong results on held-out MHS comments did not fully carry over to independently annotated HateXplain posts.
- **The transformer performed better in this comparison:** Fine-tuned DistilBERT outperformed TextCNN, although pretraining, architecture, and model size differ between them.
- **Borderline comments are challenging:** Errors were more common near the MHS classification cutoff than at clear extremes of the severity scale.
- **Label definitions matter:** MHS estimates continuous hate-speech severity, whereas HateXplain distinguishes hate speech from other offensive language.
- **Live inference is not accuracy evaluation:** The Bluesky demonstration scores newly published public text without verified ground-truth labels.

## Running the Project

The experiment is implemented in a **Jupyter notebook**. The notebook downloads MHS through Hugging Face and retrieves HateXplain from its source repository when needed.

### Requirements

- Python 3
- PyTorch
- Hugging Face `datasets` and `transformers`
- pandas, NumPy, scikit-learn
- Matplotlib, Seaborn
- `websockets` (for the optional Jetstream demonstration)
- Jupyter Notebook or JupyterLab

```bash
pip install torch transformers datasets pandas numpy scikit-learn matplotlib seaborn websockets jupyterlab
jupyter lab
```

Open the project notebook and run its cells in order. A CUDA-capable GPU is recommended for DistilBERT fine-tuning. The notebook saves trained model weights and an evaluation results CSV; reusing the TextCNN outside the notebook also requires its fitted vocabulary and preprocessing configuration.

## Limitations and Future Work

The evaluation uses binary mappings of two different annotation systems, and model results can vary across training runs. The CNN learns embeddings from scratch, while DistilBERT benefits from pretraining, so this comparison does not isolate architecture alone.

Potential extensions include repeated training across more seeds, testing pretrained CNN embeddings, modeling continuous severity, exploring multiple annotation policies, and evaluating a manually labeled Bluesky sample.

## Research and Resources

- [The Measuring Hate Speech Corpus: Leveraging Rasch Measurement Theory for Data Perspectivism](https://aclanthology.org/2022.nlperspectives-1.11/)
- [HateXplain: A Benchmark Dataset for Explainable Hate Speech Detection](https://github.com/hate-alert/HateXplain)
- [Towards Generalisable Hate Speech Detection: A Review on Obstacles and Solutions](https://pmc.ncbi.nlm.nih.gov/articles/PMC8237316/)
- [Convolutional Neural Networks for Sentence Classification](https://aclanthology.org/D14-1181/)
- [DistilBERT: A Distilled Version of BERT](https://arxiv.org/abs/1910.01108)

---

**Core takeaway:** Evaluating a hate speech classifier on a different dataset can reveal limitations that its original benchmark does not capture. Cross-dataset testing should accompany in-dataset metrics when assessing generalization.
