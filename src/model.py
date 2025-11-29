import torch
import torch.nn.functional as F
from torch.nn import Linear, Dropout
from torch_geometric.nn import GCNConv, SAGEConv

class GCN(torch.nn.Module):
    """
    A 2-layer Graph Convolutional Network (GCN) model.
    """
    def __init__(self, in_channels, hidden_channels, out_channels_gnn, num_classes, dropout=0.5):
        super(GCN, self).__init__()
        
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, out_channels_gnn)
        self.classifier = Linear(out_channels_gnn, num_classes)
        self.dropout = dropout

    def forward(self, x, edge_index):
        # x: Node features, edge_index: Graph connectivity
        
        # First GCN layer
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        
        # Second GCN layer
        x = self.conv2(x, edge_index)
        x = F.relu(x)
        
        # Final classifier
        x = self.classifier(x)
        
        # We return the raw scores (logits)
        # The loss function will handle the softmax
        return x

class GraphSAGE(torch.nn.Module):
    """
    A 2-layer GraphSAGE model.
    """
    def __init__(self, in_channels, hidden_channels, out_channels_gnn, num_classes, dropout=0.5):
        super(GraphSAGE, self).__init__()
        
        self.conv1 = SAGEConv(in_channels, hidden_channels)
        self.conv2 = SAGEConv(hidden_channels, out_channels_gnn)
        self.classifier = Linear(out_channels_gnn, num_classes)
        self.dropout = dropout

    def forward(self, x, edge_index):
        # x: Node features, edge_index: Graph connectivity
        
        # First GraphSAGE layer
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        
        # Second GraphSAGE layer
        x = self.conv2(x, edge_index)
        x = F.relu(x)
        
        # Final classifier
        x = self.classifier(x)
        
        # We return the raw scores (logits)
        return x

def get_model(config, in_channels, num_classes):
    """
    Factory function to build the model based on the config.
    """
    model_type = config['model']['type']
    hidden_channels = config['model']['hidden_channels']
    out_channels_gnn = config['model']['out_channels']
    dropout = config['training'].get('dropout', 0.5) # Add default dropout
    
    if model_type.lower() == 'gcn':
        print(f"Initializing GCN model...")
        model = GCN(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            out_channels_gnn=out_channels_gnn,
            num_classes=num_classes,
            dropout=dropout
        )
    elif model_type.lower() == 'graphsage':
        print(f"Initializing GraphSAGE model...")
        model = GraphSAGE(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            out_channels_gnn=out_channels_gnn,
            num_classes=num_classes,
            dropout=dropout
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}")
        
    return model