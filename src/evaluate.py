import os
import torch
import torch.nn.functional as F
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from utils import load_config
from model import get_model
from torch_geometric.data import Data

@torch.no_grad() # We don't need gradients for evaluation
def final_evaluation(model, data, test_mask):
    """
    Runs the model on the test set and returns predictions and labels.
    """
    model.eval() # Set model to evaluation mode
    
    # Forward pass
    out = model(data.x, data.edge_index)
    
    # Get predictions only for the test nodes
    pred = out[test_mask].argmax(dim=1)
    
    # Get true labels for the test nodes
    labels = data.y[test_mask]
    
    return pred.cpu().numpy(), labels.cpu().numpy()

def plot_confusion_matrix(y_true, y_pred, save_path):
    """
    Calculates and saves a confusion matrix plot.
    """
    cm = confusion_matrix(y_true, y_pred)
    
    # Get class names from config (real=0, fake=1)
    # We need to be careful with the order
    class_names = ['Real (0)', 'Fake (1)']
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm, 
        annot=True, 
        fmt='d', 
        cmap='Blues', 
        xticklabels=class_names, 
        yticklabels=class_names
    )
    plt.title('Confusion Matrix - Test Set')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    
    # Ensure the results directory exists
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path)
    print(f"\nConfusion matrix saved to {save_path}")

def main():
    config = load_config()
    if config is None:
        return

    # --- 1. Setup device (CPU only) ---
    device = torch.device('cpu')
    print(f"Using device: {device}")

    # --- 2. Load graph data ---
    graph_path = config['paths']['graph_path']
    if not os.path.exists(graph_path):
        print(f"Error: Graph data file not found at {graph_path}")
        print("Please run src/graph_builder.py first.")
        return
        
    print(f"Loading graph data from {graph_path}...")
    data = torch.load(graph_path)
    data = data.to(device)

    # --- 3. Load the trained model ---
    model_save_path = config['paths']['model_path']
    if not os.path.exists(model_save_path):
        print(f"Error: Trained model file not found at {model_save_path}")
        print("Please run src/train.py first.")
        return
        
    print(f"Loading trained model from {model_save_path}...")
    
    # Re-initialize the model architecture
    in_channels = data.num_node_features
    num_classes = data.y.max().item() + 1
    model = get_model(config, in_channels, num_classes).to(device)
    
    # Load the saved weights (state_dict)
    model.load_state_dict(torch.load(model_save_path))

    # --- 4. Run Final Evaluation ---
    print("Running final evaluation on the test set...")
    y_pred, y_true = final_evaluation(model, data, data.test_mask)
    
    # --- 5. Print Metrics ---
    accuracy = accuracy_score(y_true, y_pred)
    report = classification_report(y_true, y_pred, target_names=['Real (0)', 'Fake (1)'])
    
    print("\n--- Test Set Results ---")
    print(f"Accuracy: {accuracy * 100:.2f}%")
    print("\nClassification Report:")
    print(report)

    # --- 6. Save Confusion Matrix ---
    cm_save_path = os.path.join(config['paths']['results_dir'], "confusion_matrix.png")
    plot_confusion_matrix(y_true, y_pred, cm_save_path)
    
    print("\nEvaluation complete.")

if __name__ == "__main__":
    main()