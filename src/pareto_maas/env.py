import torch

class MockAgenticSupernetEnv:
    """
    Simulated environment evaluating sampled DAG architectures.
    In reality, this would execute the graph logic on validation data.
    """
    def __init__(self, state_dim: int, num_nodes: int, max_edges_per_node: int):
        self.state_dim = state_dim
        self.num_nodes = num_nodes
        self.max_edges_per_node = max_edges_per_node
        
    def reset(self, batch_size: int = 32):
        """Returns mock context/state embeddings (e.g. task descriptors)"""
        return torch.randn(batch_size, self.state_dim)
        
    def step(self, sampled_edges: torch.Tensor):
        """
        Evaluates the generated multi-agent pipeline.
        
        Args:
            sampled_edges: Tensor [batch, num_nodes, max_edges_per_node] (one-hot graph structure)
            
        Returns:
            vector_rewards: Tensor [batch, 3] corresponding to [Accuracy, -Cost, -Latency]
        """
        batch_size = sampled_edges.shape[0]
        
        # Calculate how many edges are active
        # Hard routing -> one-hot vectors, so sum over nodes gives edges used per batch
        num_active_edges = sampled_edges.sum(dim=(1, 2)).float()
        
        # Simulated metrics:
        # 1. More edges typically mean higher accuracy (up to a point), but let's add some noise
        accuracy = (num_active_edges / (self.num_nodes)) + torch.randn(batch_size) * 0.1
        accuracy = torch.clamp(accuracy, 0.0, 1.0).unsqueeze(1)
        
        # 2. Cost strictly increases with more active nodes/edges -> Reward is negative
        cost = - (num_active_edges * 0.2 + torch.randn(batch_size) * 0.05).unsqueeze(1)
        
        # 3. Latency scales non-linearly with edges (simulating sequential bottlenecks)
        latency = - (num_active_edges ** 1.2 * 0.1 + torch.randn(batch_size) * 0.05).unsqueeze(1)
        
        # Vector-valued reward: [Accuracy, -Cost, -Latency]
        vector_rewards = torch.cat([accuracy, cost, latency], dim=1)
        return vector_rewards
