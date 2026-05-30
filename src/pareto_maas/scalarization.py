import torch

class ChebyshevScalarization:
    """
    Implements Dynamic Chebyshev Scalarization for Multi-Objective Reinforcement Learning.
    This resolves the issue of directly adding competing vector objectives by measuring 
    distance from a dynamically shifting 'ideal reference point'.
    """
    def __init__(self, ideal_reference_point: torch.Tensor = None):
        """
        Args:
            ideal_reference_point: Optional tensor of the best possible reward for each objective.
                                   If None, it dynamically tracks the maximum values observed.
        """
        self.ideal_reference_point = ideal_reference_point
        
    def update_ideal_point(self, reward_vector: torch.Tensor):
        """
        Tracks and updates the ideal reference point (z*) mid-training.
        
        Args:
            reward_vector: Tensor of shape [batch_size, num_objectives]
        """
        if self.ideal_reference_point is None:
            self.ideal_reference_point = reward_vector.max(dim=0)[0].clone()
        else:
            self.ideal_reference_point = torch.maximum(
                self.ideal_reference_point, 
                reward_vector.max(dim=0)[0]
            )
            
    def compute_scalar_reward(self, reward_vector: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """
        Computes the Chebyshev scalarization mapping a multi-objective reward 
        into a single scalar reward based on a preference vector.
        
        Math: max_theta E [ min_i ( w_i * (R_i - z*_i) ) ]
        
        Args:
            reward_vector: Tensor of shape [batch_size, num_objectives] 
                           e.g., [Accuracy, -Cost, -Latency]
            weights: Preference weights vector [num_objectives]. Must sum to 1.
            
        Returns:
            scalarized_reward: Shape [batch_size]
        """
        if self.ideal_reference_point is None:
            self.update_ideal_point(reward_vector)
            
        # Distance from the ideal reference point: R_i - z*_i
        # Note: Since R_i <= z*_i, this difference is <= 0.
        diff = reward_vector - self.ideal_reference_point
        
        # Apply preference weights: w_i * (R_i - z*_i)
        weighted_diff = weights.unsqueeze(0) * diff
        
        # Chebyshev aggregation evaluates the 'worst-case' deviation from the ideal point
        # Min operation over objectives ensures that no single objective is disproportionately ignored.
        scalarized_reward = torch.min(weighted_diff, dim=-1)[0]
        
        return scalarized_reward
