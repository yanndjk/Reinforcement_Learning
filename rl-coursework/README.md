# Reinforcement Learning Coursework

Coursework from the MSCDSBA2030 Reinforcement Learning course: an individual assignment comparing Monte Carlo control and Sarsa(λ) on Text Flappy Bird, and a summary of the six course labs.

The course group project, a PPO agent for slalom skiing in a custom environment, is in [../rl-slalom-skiing](../rl-slalom-skiing/).

## Context

MSCDSBA2030 Reinforcement Learning course, MSc Data Sciences & Business Analytics, ESSEC Business School x CentraleSupélec, 2026.

## Author

- Yann Djouka ([@yanndjk](https://github.com/yanndjk))

## Individual assignment: Text Flappy Bird

### Problem and objective

Implement and compare two tabular agents on `TextFlappyBird-v0`, a text-based version of Flappy Bird whose observation is the distance `(dx, dy)` from the player to the centre of the next pipe gap and whose actions are flap or idle. The brief asked for a Monte Carlo agent of our choice and the Sarsa(λ) agent from section 12.7 of Sutton & Barto. It also asked for value-function plots, parameter sweeps, and a discussion of transfer to other level configurations and to the original Flappy Bird game.

### Approach

- **Agents:** on-policy first-visit Monte Carlo control, and tabular Sarsa(λ) with eligibility traces. Both use ε-greedy exploration with ε decaying from 1.0 to 0.01 (factor 0.9999 per episode) and are evaluated greedily.
- **Main training:** height 15, width 20, pipe gap 4, with 50,000 episodes and γ = 0.95. Sarsa(λ) uses α = 0.1 and λ = 0.9. The evaluation horizon is capped at 20,000 steps to limit ceiling effects. Seed 42.
- **Sweeps:** MC over γ ∈ {0.8, 0.9, 0.95, 1.0}, Sarsa(λ) over λ ∈ {0.0, 0.3, 0.6, 0.9} and α ∈ {0.01, 0.05, 0.1, 0.3, 0.5}. Each sweep model is trained for 30,000 episodes and evaluated over 200 episodes.
- **Generalization:** both main agents are evaluated greedily over 5,000 episodes per configuration on the training setting, a narrower and a wider gap, a smaller grid and a bigger grid. (The report text says 1,000 episodes; the notebook code uses 5,000.)

### Results

On the training configuration both agents reach the evaluation ceiling (mean reward 20,000.0 ± 0.0, mean score 1999.0 ± 0.0), so in-domain performance alone does not separate them. The differences show up in parameter sensitivity and transfer:

| Configuration | MC mean score | Sarsa(λ) mean score |
|---|---|---|
| 15×20, gap 4 (train) | 1999.0 ± 0.0 | 1999.0 ± 0.0 |
| 15×20, gap 3 (harder) | 446.8 ± 481.8 | 2.1 ± 3.6 |
| 15×20, gap 5 (easier) | 1999.0 ± 0.0 | 1999.0 ± 0.0 |
| 10×15, gap 4 (smaller) | 11.7 ± 11.2 | 2499.0 ± 0.0 |
| 20×25, gap 4 (bigger) | 0.0 ± 0.0 | 0.0 ± 0.0 |

- MC with γ ∈ {0.8, 0.9, 0.95} reaches the ceiling, while γ = 1.0 collapses to a much lower mean reward.
- Sarsa(λ) with λ ∈ {0.0, 0.3, 0.6} solves the task, while λ = 0.9 is much worse and has high variance. α = 0.01, 0.05 and 0.5 reach the ceiling; 0.1 and 0.3 are weaker.
- MC transfers better on average to the narrower gap but is unstable there. Sarsa(λ) transfers to the smaller grid. Neither handles the bigger grid.
- Tabular methods would not carry over to the original Flappy Bird, whose state is effectively continuous and would need function approximation.

**Limitation:** evaluation on the training configuration saturates easily, which makes the ranking between sweep settings hard to interpret.

Full write-up: [text-flappy-bird/report.pdf](text-flappy-bird/report.pdf). Figures: [text-flappy-bird/plots/](text-flappy-bird/plots/) (state-value functions and greedy policies, training curves, sweeps, generalization).

## Labs

Six lab notebooks were completed during the course. They are not included here because they are built on course-provided starter code. Topics:

1. Multi-armed bandits: greedy and ε-greedy agents, exploration vs exploitation
2. Dynamic programming on a gridworld: policy evaluation, policy iteration, value iteration
3. Monte Carlo and TD(0) prediction on Blackjack and the random walk, with an MC vs TD comparison
4. Monte Carlo control on Blackjack, Q-learning and Expected Sarsa on Cliff World
5. Function approximation and control: tile coding with a Sarsa agent
6. Policy gradient: average-reward softmax actor-critic on pendulum swing-up, and REINFORCE on CartPole

## Repository structure

```
rl-coursework/
├── README.md
├── requirements.txt
└── text-flappy-bird/
    ├── text_flappy_bird_mc_vs_sarsa_lambda.ipynb   agents, training, sweeps, generalization (with outputs)
    ├── report.pdf                                  4-page report
    └── plots/                                      figures used in the report
```

## Getting started

Python 3.12 was used.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook text-flappy-bird/text_flappy_bird_mc_vs_sarsa_lambda.ipynb
```

The environment is installed from the course's [Text Flappy Bird Gym repository](https://gitlab-research.centralesupelec.fr/stergios.christodoulidis/text-flappy-bird-gym). Running all cells retrains every agent: 2 × 50,000 episodes for the main agents plus 13 sweep runs of 30,000 episodes each.

## Acknowledgements and license

Text Flappy Bird environment by Stergios Christodoulidis (CentraleSupélec). Sarsa(λ) follows Sutton & Barto, *Reinforcement Learning: An Introduction*, section 12.7.

No license is provided. All rights are reserved by the author.
