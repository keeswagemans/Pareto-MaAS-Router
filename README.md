# Pareto-MaAS-Router

**Multi-Agent Architecture Search with Multi-Objective RL**

This project tackles the complex challenge of Neural Architecture Search (NAS) over an Agentic Supernet using Multi-Objective Reinforcement Learning (MORL).

## Mathematical Challenges Addressed

### 1. Vector-Valued Reward Function
Instead of standard RL where reward is a single scalar, this router optimizes over a Pareto-optimal MORL framework where the reward is a vector:
`R(s, a) = [Accuracy, -Cost, -Latency]`

### 2. Structural Graph Space (DAG)
The action space is a Directed Acyclic Graph (DAG) sampled from an Agentic Supernet. We use Gumbel-Softmax relaxations over the adjacency matrix probabilities to maintain differentiable backpropagation paths through non-differentiable discrete routing choices.

### 3. Dynamic Scalarization
To optimize the neural network using a vector reward, we implement **Chebyshev Scalarization**:
`max_theta E [ min_i ( w_i * (R_i - z*_i) ) ]`
where `z*` is a dynamically tracked ideal reference point.

## Project Structure
- `src/pareto_maas/router.py`: The DAG-based policy network.
- `src/pareto_maas/scalarization.py`: Chebyshev scalarization logic.
- `src/pareto_maas/env.py`: Mock environment simulating the execution of subgraphs.
- `src/pareto_maas/train.py`: Custom REINFORCE training loop.

## Setup & Running

```bash
uv sync
uv run python -m src.pareto_maas.train
```
