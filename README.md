# Multilingual Fake News Detection using a CPU-friendly GNN (TextGCN-style)

This repository provides a modular pipeline to train a small TextGCN-style Graph Neural Network for fake-news detection across multiple Indian languages (Hindi, Marathi, Gujarati, Telugu). It's implemented to run on CPU-only machines.

Key components:
- `utils/` : text cleaning and dataset/graph building logic.
- `model/` : GCN implementation and training utilities.
- `main.py` : single entry point for training, evaluation, and prediction.
- `saved_models/` : will hold the `best_fake_news_gnn.pt` and the TF-IDF vectorizer.

Usage (example):

1. Install dependencies (recommended in a virtualenv):

```powershell
python -m pip install -r requirements.txt
```

2. Train the model:

```powershell
python main.py --mode train --data-dir ./data --save-dir ./saved_models --max-features 2000
```

3. Predict a single file:

```powershell
python main.py --mode predict --input-file data/gujarati/Gujarati_fake_news/Gujarati_fake_news\ (1).txt --load-model ./saved_models/best_fake_news_gnn.pt --load-vectorizer ./saved_models/tfidf_vectorizer.joblib
```

Notes & tips:
- The TF-IDF vocabulary is capped via `--max-features` to keep the graph small for CPU training.
- The graph is document+word nodes. Adjacency is normalized and stored as a sparse torch tensor for CPU graph multiplications.
- If your dataset is large, increase memory by lowering `--max-features` or train on a subset.

Potential extensions (not included): multilingual pretrained embeddings (IndicBERT/mBERT), Graph Attention layers, GPU acceleration.

If you want me to run a quick smoke test on a small subset of your dataset, tell me and I'll execute it.
