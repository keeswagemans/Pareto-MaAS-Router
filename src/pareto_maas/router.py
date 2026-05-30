import torch
import torch.nn as nn
import torch.nn.functional as F

class AgenticSupernetRouter(nn.Module):
    def __init__(self, state_dim: int, num_nodes: int, max_edges_per_node: int):
        """
        Policy network to generate probability distributions over Directed Acyclic Graphs (DAGs).
        
        Args:
            state_dim: Dimension of the input state (e.g., query embedding, task properties)
            num_nodes: Number of agentic nodes in the supernet.
            max_edges_per_node: Maximum routing choices per node.
        """
        super().__init__()
        self.num_nodes = num_nodes
        self.max_edges_per_node = max_edges_per_node
        
        self.embedding = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.LayerNorm(128),
            nn.ReLU()
        )
        
        # Predicts routing probabilities for each node in the supernet
        self.route_predictors = nn.ModuleList([
            nn.Sequential(
                nn.Linear(128, 64),
                nn.ReLU(),
                nn.Linear(64, max_edges_per_node)
            ) for _ in range(num_nodes)
        ])
        
    def forward(self, state: torch.Tensor, tau: float = 1.0, hard: bool = False):
        """
        Sample a subgraph architecture.
        
        Args:
            state: Context or task embedding [batch_size, state_dim]
            tau: Temperature for Gumbel-Softmax relaxation. Lower tau -> sharper distributions.
            hard: If True, returns discrete one-hot paths in the forward pass but 
                  maintains soft gradients in the backward pass.
        
        Returns:
            sampled_edges: Tensor of shape [batch, num_nodes, max_edges_per_node]
            log_probs: Log probabilities for computing the policy gradient loss.
        """
        x = self.embedding(state)
        
        adjacency_logits = []
        for predictor in self.route_predictors:
            logits = predictor(x)
            adjacency_logits.append(logits)
            
        adjacency_logits = torch.stack(adjacency_logits, dim=1) # [batch, num_nodes, max_edges_per_node]
        
        # Gumbel-Softmax relaxation for differentiable sampling of non-differentiable graph structures
        sampled_edges = F.gumbel_softmax(adjacency_logits, tau=tau, hard=hard, dim=-1)
        
        # Compute log probabilities of the actions
        log_probs = F.log_softmax(adjacency_logits, dim=-1)
        
        return sampled_edges, log_probs
