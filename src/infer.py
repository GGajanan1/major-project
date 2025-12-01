import os
import torch
import torch.nn.functional as F
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize
from preprocess import preprocess_text
from utils import load_config
from model import get_model
from torch_geometric.data import Data

class FakeNewsPredictor:
    """
    Class for making predictions on new articles using the trained GNN model.
    """

    def __init__(self):
        self.config = load_config()
        if self.config is None:
            raise ValueError("Could not load config")

        self.device = torch.device('cpu')
        self._load_model()
        self._load_embedding_model()
        self._load_graph_data()

    def _load_model(self):
        """Load the trained GNN model."""
        model_save_path = self.config['paths']['model_path']
        if not os.path.exists(model_save_path):
            raise FileNotFoundError(f"Trained model not found at {model_save_path}")

        # Re-initialize the model architecture
        graph_path = self.config['paths']['graph_path']
        if not os.path.exists(graph_path):
            raise FileNotFoundError(f"Graph data not found at {graph_path}")

        # Load graph to get dimensions
        graph_data = torch.load(graph_path, weights_only=False)
        in_channels = graph_data.num_node_features
        num_classes = graph_data.y.max().item() + 1

        self.model = get_model(self.config, in_channels, num_classes).to(self.device)

        # Load the saved weights
        self.model.load_state_dict(torch.load(model_save_path, weights_only=True))
        self.model.eval()

    def _load_embedding_model(self):
        """Load the sentence transformer for embedding new texts."""
        model_name = self.config['embedding']['model_name']
        self.embedding_model = SentenceTransformer(model_name, device='cpu')

    def _load_graph_data(self):
        """Load the existing graph data."""
        graph_path = self.config['paths']['graph_path']
        self.graph_data = torch.load(graph_path, weights_only=False).to(self.device)

        # Normalize existing embeddings for similarity computation
        self.existing_embeddings = self.graph_data.x.numpy()
        self.existing_embeddings_norm = normalize(self.existing_embeddings, norm='l2', axis=1)

    @torch.no_grad()
    def predict(self, text):
        """
        Predict if a news article is fake or real.

        Args:
            text (str): The news article text

        Returns:
            dict: Prediction results with probabilities and class
        """
        # Preprocess the text
        cleaned_text = preprocess_text(text)

        # Generate embedding
        new_embedding = self.embedding_model.encode([cleaned_text], device='cpu')[0]
        new_embedding_norm = normalize(new_embedding.reshape(1, -1), norm='l2', axis=1)[0]

        # Compute similarities with existing nodes
        similarities = np.dot(self.existing_embeddings_norm, new_embedding_norm)

        # Find nodes above similarity threshold (limit to prevent memory issues)
        threshold = self.config['graph']['similarity_threshold']
        similar_nodes = np.where(similarities > threshold)[0]

        # Limit similar nodes to prevent memory explosion
        max_similar_nodes = 50  # Limit to top 50 most similar nodes
        if len(similar_nodes) > max_similar_nodes:
            # Sort by similarity and take top N
            sorted_indices = np.argsort(similarities[similar_nodes])[::-1]
            similar_nodes = similar_nodes[sorted_indices[:max_similar_nodes]]

        # Create new graph with the additional node
        num_existing_nodes = self.graph_data.x.shape[0]

        # Add new node features
        new_x = torch.cat([self.graph_data.x, torch.tensor(new_embedding, dtype=torch.float).unsqueeze(0)], dim=0)

        # Create new edges - only include edges connected to similar nodes plus new connections
        new_edges = []

        # Get existing edges that connect to similar nodes
        if len(similar_nodes) > 0:
            # Find edges where either source or target is in similar_nodes
            edge_mask = torch.zeros(self.graph_data.edge_index.shape[1], dtype=torch.bool)
            for node_idx in similar_nodes:
                # Edges where this node is source or target
                edge_mask |= (self.graph_data.edge_index[0] == node_idx) | (self.graph_data.edge_index[1] == node_idx)

            # Add relevant existing edges
            relevant_edges = self.graph_data.edge_index[:, edge_mask]
            if relevant_edges.shape[1] > 0:
                new_edges.append(relevant_edges)

        # Add edges from new node to similar existing nodes (bidirectional)
        for node_idx in similar_nodes:
            # New node -> existing node
            new_edges.append(torch.tensor([[num_existing_nodes], [node_idx]], dtype=torch.long))
            # Existing node -> new node
            new_edges.append(torch.tensor([[node_idx], [num_existing_nodes]], dtype=torch.long))

        # Concatenate all edges (or create empty edge index if no edges)
        if new_edges:
            new_edge_index = torch.cat(new_edges, dim=1)
        else:
            # If no similar nodes, create a self-loop for the new node to avoid empty graph
            new_edge_index = torch.tensor([[num_existing_nodes], [num_existing_nodes]], dtype=torch.long)

        # Create new graph data
        new_graph_data = Data(
            x=new_x,
            edge_index=new_edge_index
        ).to(self.device)

        # Make prediction
        self.model.eval()
        out = self.model(new_graph_data.x, new_graph_data.edge_index)

        # Get prediction for the new node (last node)
        new_node_logits = out[-1]
        probabilities = F.softmax(new_node_logits, dim=0).cpu().numpy()

        # Get predicted class
        predicted_class = int(new_node_logits.argmax().item())

        # Map to labels
        class_names = ['Real', 'Fake']
        predicted_label = class_names[predicted_class]

        return {
            'prediction': predicted_label,
            'confidence': float(probabilities[predicted_class]),
            'probabilities': {
                'real': float(probabilities[0]),
                'fake': float(probabilities[1])
            },
            'similar_articles': len(similar_nodes)
        }

# Global predictor instance
_predictor = None

def get_predictor():
    """Get or create the global predictor instance."""
    global _predictor
    if _predictor is None:
        _predictor = FakeNewsPredictor()
    return _predictor

def predict_news(text):
    """
    Convenience function to predict news authenticity.

    Args:
        text (str): News article text

    Returns:
        dict: Prediction results
    """
    predictor = get_predictor()
    return predictor.predict(text)
