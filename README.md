# RL-Enhanced Research Agent System

A multi-agent research system that uses reinforcement learning to optimize information gathering and workflow orchestration. Built for the Take-Home Final: Reinforcement Learning for Agentic AI Systems.

## System Architecture

```
Orchestrator (PPO) ──> decides which agent to activate & workflow phase
    ├── Researcher (DQN) ──> selects which source/tool to query
    │       ├── SearchTool (8 simulated information sources)
    │       ├── DatabaseTool (structured data lookup)
    │       └── CitationAnalyzer (custom: PageRank citation graph analysis)
    ├── Evaluator ──> scores findings (rule-based quality assessment)
    │       ├── TextProcessor
    │       └── CitationAnalyzer
    └── Synthesizer ──> produces final research report
            └── TextProcessor
```

## RL Approaches Implemented

### 1. Deep Q-Network (DQN) — Value-Based Learning
- **Purpose**: Optimizes source/tool selection for the Researcher agent
- **Features**: Double DQN, experience replay (50K buffer), epsilon-greedy exploration
- **State**: 30-dim vector (task embedding, knowledge state, per-source features)
- **Actions**: 12 discrete (query 8 sources, text processor, citation analyzer, synthesize, stop)

### 2. Proximal Policy Optimization (PPO) — Policy Gradient
- **Purpose**: Optimizes workflow orchestration for the Orchestrator
- **Features**: Clipped surrogate objective, GAE (λ=0.95), entropy bonus
- **State**: 23-dim vector (task features, progress, quality signals, resources)
- **Actions**: 6 discrete (assign researcher/evaluator/synthesizer, revise, adjust, finalize)

## Setup

```bash
pip install -r requirements.txt
```

Requirements: Python 3.11+, PyTorch >= 2.0, Gymnasium >= 0.29

No API keys needed — the entire system runs locally with simulated environments.

## Quick Start

### Run Full Demo
```bash
python demo.py
```
This trains both RL agents and shows before/after performance comparison.

### Run Individual Experiments
```bash
# Train DQN (3 seeds)
python experiments/run_dqn.py

# Train PPO (3 seeds)
python experiments/run_ppo.py

# Combined DQN + PPO training
python experiments/run_combined.py

# Baseline comparisons (random, heuristic, greedy)
python experiments/run_baselines.py

# Ablation studies (DQN-only, PPO-only)
python experiments/ablation.py
```

### Generate Visualizations
```bash
python visualization/learning_curves.py
python visualization/comparison_plots.py
python visualization/agent_behavior.py
```

### Run Tests
```bash
pytest tests/ -v
```

## Project Structure

```
rl-research-agents/
├── config/settings.py              # Hyperparameters and configuration
├── environments/
│   ├── source_selection_env.py     # Gymnasium env for DQN
│   ├── workflow_planning_env.py    # Gymnasium env for PPO
│   ├── task_generator.py           # Simulated research tasks
│   └── reward.py                   # Modular reward functions
├── agents/
│   ├── base_agent.py               # Base class + message bus
│   ├── researcher.py               # Gathers info (DQN-controlled)
│   ├── evaluator.py                # Scores quality (rule-based)
│   ├── synthesizer.py              # Produces reports
│   └── orchestrator.py             # Coordinates workflow (PPO-controlled)
├── rl/
│   ├── dqn/                        # DQN implementation (PyTorch)
│   └── ppo/                        # PPO implementation (PyTorch)
├── tools/
│   ├── search_tool.py              # Multi-source search simulation
│   ├── database_tool.py            # Structured data lookup
│   ├── text_processor.py           # NLP: similarity, summarization
│   └── citation_analyzer.py        # CUSTOM: PageRank citation analysis
├── experiments/                    # Training and evaluation scripts
├── visualization/                  # Plot generation
├── tests/                          # Unit tests
└── outputs/                        # Models, plots, logs
```

## Custom Tool: Citation Analyzer

The Citation Analyzer is a novel tool that builds a citation/reference graph from collected research findings and provides:

- **PageRank Authority Scoring**: Ranks sources by citation importance
- **Cross-Reference Detection**: Identifies pairs of sources that corroborate each other
- **Conflict Identification**: Detects contradictory claims between sources
- **Consensus Analysis**: Finds widely-agreed-upon facts across sources

## Experimental Results

The system is evaluated with:
- **3 random seeds** per experiment for statistical reliability
- **Baselines**: Random, Heuristic (hand-coded rules), Greedy
- **Ablations**: DQN-only, PPO-only, Combined
- **Task difficulties**: Simple, Medium, Complex

Key metrics: episode reward, report quality score, source diversity, convergence speed.

## Mathematical Formulation

### DQN Update Rule
```
L(θ) = E[(r + γ max_a' Q_target(s', a') - Q_online(s, a))²]
```
With Double DQN: `a* = argmax_a Q_online(s', a)`, then evaluate with Q_target(s', a*)

### PPO Objective
```
L^CLIP(θ) = E[min(r_t(θ) * A_t, clip(r_t(θ), 1-ε, 1+ε) * A_t)]
```
Where `r_t(θ) = π_θ(a_t|s_t) / π_θ_old(a_t|s_t)`

### GAE Advantage Estimation
```
A_t = Σ_{l=0}^{∞} (γλ)^l * δ_{t+l}
δ_t = r_t + γ V(s_{t+1}) - V(s_t)
```
