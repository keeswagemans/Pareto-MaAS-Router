import torch
import torch.optim as optim
from .router import AgenticSupernetRouter
from .scalarization import ChebyshevScalarization
from .env import MockAgenticSupernetEnv

def train_router(epochs: int = 1000, batch_size: int = 32):
    # Hyperparameters
    state_dim = 16
    num_nodes = 8
    max_edges_per_node = 4
    num_objectives = 3 # Accuracy, -Cost, -Latency
    
    # Components
    env = MockAgenticSupernetEnv(state_dim, num_nodes, max_edges_per_node)
    router = AgenticSupernetRouter(state_dim, num_nodes, max_edges_per_node)
    optimizer = optim.Adam(router.parameters(), lr=3e-4)
    scalarizer = ChebyshevScalarization()
    
    # Define preference vector: w_1 (Accuracy), w_2 (Cost), w_3 (Latency)
    # The sum of weights should equal 1.0. This can dynamically change per episode
    # in an advanced setting to map the entire Pareto Frontier.
    preference_weights = torch.tensor([0.7, 0.15, 0.15])
    
    print(f"Starting Multi-Objective DAG Routing Training...")
    print(f"Preference Vector: {preference_weights.tolist()}")
    
    for epoch in range(epochs):
        optimizer.zero_grad()
        
        # 1. Observe state
        states = env.reset(batch_size)
        
        # 2. Sample DAG architectures using Gumbel-Softmax
        # Anneal temperature to encourage exploration early and exploit later
        tau = max(0.5, 2.0 - epoch / (epochs * 0.5))
        
        sampled_edges, log_probs = router(states, tau=tau, hard=True)
        
        # 3. Evaluate DAGs to get Vector Rewards (Accuracy, Cost, Latency)
        vector_rewards = env.step(sampled_edges)
        
        # 4. Dynamic Chebyshev Scalarization
        scalarizer.update_ideal_point(vector_rewards)
        scalarized_rewards = scalarizer.compute_scalar_reward(vector_rewards, preference_weights)
        
        # 5. Policy Gradient Loss Computation
        # log_probs shape: [batch, num_nodes, max_edges_per_node]
        # sampled_edges is hard (one-hot), so we extract the log prob of the chosen path
        selected_edge_indices = sampled_edges.argmax(dim=-1, keepdim=True)
        selected_log_probs = torch.gather(log_probs, 2, selected_edge_indices).squeeze(-1)
        
        # Sum log probs across all nodes to get trajectory log probability
        trajectory_log_prob = selected_log_probs.sum(dim=-1) # shape: [batch]
        
        # Baseline subtraction (simple running mean for variance reduction)
        baseline = scalarized_rewards.mean()
        advantages = scalarized_rewards - baseline
        
        # Loss: - E[log(pi) * Advantage]
        loss = - (trajectory_log_prob * advantages.detach()).mean()
        
        loss.backward()
        optimizer.step()
        
        if epoch % 100 == 0:
            avg_acc = vector_rewards[:, 0].mean().item()
            avg_cost = -vector_rewards[:, 1].mean().item()
            avg_lat = -vector_rewards[:, 2].mean().item()
            z_star = scalarizer.ideal_reference_point.tolist()
            
            print(f"Epoch {epoch:4d} | Loss: {loss.item():7.4f} | "
                  f"Avg Acc: {avg_acc:.2f}, Cost: {avg_cost:.2f}, Lat: {avg_lat:.2f} | "
                  f"Ideal Z*: {[round(z, 2) for z in z_star]}")

if __name__ == '__main__':
    train_router(epochs=1000)
