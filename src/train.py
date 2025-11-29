import os
import torch
import torch.nn.functional as F
import torch.optim as optim
from utils import load_config
from model import get_model
from torch_geometric.data import Data
from tqdm import tqdm  # <-- 1. IMPORT TQDM

def train(model, data, optimizer, criterion):
    """Performs a single training step."""
    model.train()  # Set model to training mode
    optimizer.zero_grad()  # Clear old gradients
    
    # Forward pass
    out = model(data.x, data.edge_index)
    
    # Calculate loss ONLY on the training nodes
    loss = criterion(out[data.train_mask], data.y[data.train_mask])
    
    # Backward pass and optimization
    loss.backward()
    optimizer.step()
    
    return loss.item()

@torch.no_grad() # Disable gradient calculation for evaluation
def evaluate(model, data):
    """Evaluates the model on validation and test sets."""
    model.eval()  # Set model to evaluation mode
    
    # Forward pass
    out = model(data.x, data.edge_index)
    
    # Get predictions by finding the class with the highest score
    pred = out.argmax(dim=1)
    
    # --- Validation Metrics ---
    val_loss_fn = torch.nn.CrossEntropyLoss()
    val_loss = val_loss_fn(out[data.val_mask], data.y[data.val_mask]).item()
    
    val_correct = pred[data.val_mask].eq(data.y[data.val_mask]).sum().item()
    val_acc = val_correct / data.val_mask.sum().item()
    
    # --- Test Metrics ---
    test_loss_fn = torch.nn.CrossEntropyLoss()
    test_loss = test_loss_fn(out[data.test_mask], data.y[data.test_mask]).item()
    
    test_correct = pred[data.test_mask].eq(data.y[data.test_mask]).sum().item()
    test_acc = test_correct / data.test_mask.sum().item()
    
    return val_loss, val_acc, test_loss, test_acc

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
    data = data.to(device) # Move our graph data to the CPU

    # --- 3. Initialize Model, Optimizer, and Loss ---
    
    in_channels = data.num_node_features
    num_classes = data.y.max().item() + 1
    
    print(f"Node features: {in_channels}, Num classes: {num_classes}")
    
    model = get_model(config, in_channels, num_classes).to(device)
    
    optimizer = optim.Adam(
        model.parameters(),
        lr=config['training']['learning_rate'],
        weight_decay=config['training']['weight_decay']
    )
    
    criterion = torch.nn.CrossEntropyLoss()

    # --- 4. Training Loop ---
    epochs = config['training']['epochs']
    model_save_path = config['paths']['model_path']
    
    best_val_acc = 0.0
    
    print("Starting model training...")
    
    # <-- 2. WRAP THE RANGE WITH TQDM -->
    # We also create a `pbar` object to control it
    pbar = tqdm(range(1, epochs + 1), desc="Training Progress")
    for epoch in pbar:
        train_loss = train(model, data, optimizer, criterion)
        
        val_loss, val_acc, test_loss, test_acc = evaluate(model, data)
        
        # <-- 3. (Optional) Update the progress bar with live metrics -->
        pbar.set_postfix(
            Train_Loss=f"{train_loss:.4f}",
            Val_Acc=f"{val_acc:.4f}",
            Test_Acc=f"{test_acc:.4f}"
        )
        
        # We can now remove the old print statement, as the info is on the bar
        # if epoch % 10 == 0:
        #     print(...) 
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
            torch.save(model.state_dict(), model_save_path)
            
            # <-- 4. (Optional) Use tqdm.write to print status -->
            if epoch > 0: # Avoid printing on first epoch
                 pbar.write(
                     f"--- New best model saved at Epoch {epoch:03d} "
                     f"with Val Acc: {best_val_acc:.4f} ---"
                 )

    print("\nTraining complete.")
    print(f"Best validation accuracy: {best_val_acc:.4f}")
    print(f"Model saved to {model_save_path}")

if __name__ == "__main__":
    main()