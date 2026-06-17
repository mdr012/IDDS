# Information Disorder Detection System (IDDS)

A cascaded fake news detection system with 3 layers of classification.

## Architecture

- **Layer 1** — TF-IDF + Logistic Regression (binary: Fake/Real)
- **Layer 2** — GloVe + BiLSTM (6-class LIAR labels)
- **Layer 3** — RoBERTa via HuggingFace Inference API (remote)

## Setup

```bash
conda create -n idds_env python=3.12
conda activate idds_env
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and add your HuggingFace token:
```
HF_TOKEN=hf_yourtokenhere
```

## Run

```bash
streamlit run app.py
```

## Datasets

Datasets are not included in the repo. Download them from:
- [Fake and Real News Dataset](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset)
- [LIAR Dataset](https://www.cs.ucsb.edu/~william/data/liar_dataset.zip)
- [WELFake Dataset](https://www.kaggle.com/datasets/saurabhshahane/fake-news-classification)
- GloVe Embeddings: [glove.6B.100d.txt](https://nlp.stanford.edu/projects/glove/)
