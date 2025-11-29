import pandas as pd
import numpy as np
import os
import torch
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize
from sklearn.model_selection import train_test_split
from torch_geometric.data import Data
from utils import load_config
from tqdm import tqdm

def main():
    config = load_config()
    if config is None:
        return

    # --- 1. Get paths and settings ---
    df_path = config['paths']['dataframe_path']
    embed_path = config['paths']['embeddings_path']
    graph_path = config['paths']['graph_path']
    force_recompute = config['graph']['force_recompute']
    threshold = config['graph']['similarity_threshold']

    if os.path.exists(graph_path) and not force_recompute:
        print(f"Graph file already found at {graph_path}.")
        print("Skipping graph building. Set 'force_recompute: true' in config.yaml to override.")
        return

    # --- 3. Load features (embeddings) and labels (from CSV) ---
    print("Loading embeddings and processed data...")
    if not os.path.exists(embed_path) or not os.path.exists(df_path):
        print(f"Error: Missing {embed_path} or {df_path}")
        print("Please run data_loader.py, preprocess.py, and embedder.py first.")
        return
        
    embeddings = np.load(embed_path)
    df = pd.read_csv(df_path)

    if len(df) != len(embeddings):
        print(f"Error: Mismatch in data. {len(df)} labels but {len(embeddings)} embeddings.")
        return
        
    num_nodes = len(df)
    print(f"Loaded {num_nodes} nodes.")

    x = torch.tensor(embeddings, dtype=torch.float)
    y = torch.tensor(df['label'].values, dtype=torch.long)

    # --- 4. Build graph edges (CHUNKED METHOD V2) ---
    print(f"Building graph edges with threshold {threshold} (in chunks)...")
    
    # Normalize embeddings for efficient dot product
    embeddings_norm = normalize(embeddings, norm='l2', axis=1)
    
    chunk_size = 1000  # Process 1000 nodes at a time
    
    # Store edge indices in Python lists of tensors
    all_rows = []
    all_cols = []

    for i in tqdm(range(0, num_nodes, chunk_size), desc="Building edges in chunks"):
        start_idx = i
        end_idx = min(i + chunk_size, num_nodes)
        chunk_embeddings = embeddings_norm[start_idx:end_idx]
        
        # (chunk_size, D) @ (D, num_nodes) -> (chunk_size, num_nodes)
        sim_chunk = np.dot(chunk_embeddings, embeddings_norm.T)
        
        adj_chunk_indices = np.where(sim_chunk > threshold)
        
        # Get global row and col indices
        row_indices = adj_chunk_indices[0] + start_idx
        col_indices = adj_chunk_indices[1]
        
        # Filter self-loops immediately
        self_loop_mask = row_indices != col_indices
        
        # Append filtered tensors to our lists
        all_rows.append(torch.tensor(row_indices[self_loop_mask], dtype=torch.long))
        all_cols.append(torch.tensor(col_indices[self_loop_mask], dtype=torch.long))

    # Concatenate all chunk tensors efficiently
    all_rows_tensor = torch.cat(all_rows)
    all_cols_tensor = torch.cat(all_cols)
    
    # Create the final (2, num_edges) edge_index
    edge_index = torch.stack([all_rows_tensor, all_cols_tensor])
    
    print(f"\nGraph built with {edge_index.shape[1]} edges.")
    
    # Clear memory
    del all_rows, all_cols, all_rows_tensor, all_cols_tensor
    del embeddings, embeddings_norm

    # --- 5. Create train/validation/test masks ---
    print("Creating train/val/test splits...")
    
    train_pct = config['training']['split']['train']
    val_pct = config['training']['split']['val']
    test_pct = config['training']['split']['test']
    
    indices = np.arange(num_nodes)
    
    train_val_indices, test_indices = train_test_split(
        indices,
        test_size=test_pct,
        random_state=42,
        stratify=y.numpy()
    )
    
    val_pct_relative = val_pct / (train_pct + val_pct)
    
    train_indices, val_indices = train_test_split(
        train_val_indices,
        test_size=val_pct_relative,
        random_state=42,
        stratify=y.numpy()[train_val_indices]
    )

    train_mask = torch.zeros(num_nodes, dtype=torch.bool)
    val_mask = torch.zeros(num_nodes, dtype=torch.bool)
    test_mask = torch.zeros(num_nodes, dtype=torch.bool)
    
    train_mask[train_indices] = True
    val_mask[val_indices] = True
    test_mask[test_indices] = True

    print(f"Train nodes: {train_mask.sum().item()}")
    print(f"Val nodes:   {val_mask.sum().item()}")
    print(f"Test nodes:  {test_mask.sum().item()}")

    # --- 6. Create PyTorch Geometric Data object ---
    data = Data(
        x=x,
        edge_index=edge_index,
        y=y,
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask
    )

    # --- 7. Save the Data object ---
    print(f"Saving graph data object to {graph_path}...")
    torch.save(data, graph_path)
    
    print("Graph building complete.")

if __name__ == "__main__":
    main()