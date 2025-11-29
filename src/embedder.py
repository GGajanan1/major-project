import pandas as pd
import numpy as np
import os
import torch
from sentence_transformers import SentenceTransformer
from utils import load_config
from tqdm import tqdm

def main():
    config = load_config()
    if config is None:
        return

    # --- 1. Get paths and settings from config ---
    df_path = config['paths']['dataframe_path']
    embed_dir = config['paths']['embedding_dir']
    embed_path = config['paths']['embeddings_path']
    model_name = config['embedding']['model_name']
    batch_size = config['embedding']['batch_size']
    force_recompute = config['embedding']['force_recompute']

    # --- 2. Check if embeddings already exist ---
    if os.path.exists(embed_path) and not force_recompute:
        print(f"Embeddings file already found at {embed_path}.")
        print("Skipping embedding generation. Set 'force_recompute: true' in config.yaml to override.")
        return

    # --- 3. Load processed data ---
    if not os.path.exists(df_path):
        print(f"Error: Processed data file not found at {df_path}")
        print("Please run src/data_loader.py and src/preprocess.py first.")
        return

    print(f"Loading processed data from {df_path}...")
    df = pd.read_csv(df_path)
    
    # Ensure text column is string and handle potential NaNs from preprocessing
    df['text'] = df['text'].astype(str).fillna('')
    texts = df['text'].tolist()
    
    if not texts:
        print("No text data found to embed.")
        return

    print(f"Found {len(texts)} documents to embed.")

    # --- 4. Load the multilingual model ---
    # We explicitly set device to 'cpu' as requested
    device = 'cpu'
    print(f"Loading sentence transformer model '{model_name}' on {device}...")
    model = SentenceTransformer(model_name, device=device)
    print("Model loaded successfully.")

    # --- 5. Generate embeddings ---
    print(f"Generating embeddings in batches of {batch_size}...")
    # model.encode will show its own progress bar if show_progress_bar=True
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        device=device
    )

    print(f"\nGenerated embeddings with shape: {embeddings.shape}")

    # --- 6. Save embeddings ---
    # Create the output directory if it doesn't exist
    os.makedirs(embed_dir, exist_ok=True)
    
    print(f"Saving embeddings to {embed_path}...")
    np.save(embed_path, embeddings)
    
    print("Embedding generation complete.")

if __name__ == "__main__":
    main()