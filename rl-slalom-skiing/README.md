# Reinforcement Learning for Slalom Skiing

A custom continuous-control slalom skiing environment built on Gymnasium, and a PPO agent implemented from scratch in PyTorch that learns to descend the slope, pass through gates and avoid crashes. Training uses curriculum learning over track difficulty, and a TD3 agent is included as a comparison.

![Curriculum training of the final V2 agent](v2/checkpoints/curriculum_focused_warm_seed_0/curriculum_progress.png)

## Goal

**Goal:** find out whether an RL agent can learn slalom skiing from scratch in a physics-inspired simulator: get down the slope without crashing, pass through the gates, and keep doing so as the course gets harder.

**Deliverables:** (1) a Gymnasium environment with steering, braking, carving and a crash model, (2) a PPO agent with curriculum training, evaluation and difficulty sweeps, (3) a TD3 trial on the same environment, (4) an 8-page report ([report/slalom_skiing_report.pdf](report/slalom_skiing_report.pdf)).

The original proposal ([report/project_proposal.pdf](report/project_proposal.pdf)) considered a 3D MuJoCo or PyBullet setup and listed a 2D custom environment as the fallback. The project went with the custom 2D environment.

## Context

- **Course:** MSCDSBA2030 Reinforcement Learning, MSc Data Sciences & Business Analytics, ESSEC Business School x CentraleSupélec
- **Period:** February to March 2026 <!-- TODO(Yann): confirm dates (inferred from the proposal and commit dates) -->

## Authors

- Enora Barbier ([@enora-barbier](https://github.com/enora-barbier))
- Yann Djouka ([@yanndjk](https://github.com/yanndjk))

## Approach

**Environment, V1 (torque-based).** A skier travels down a 100 m slope with 8 gates. Gravity pulls downhill, drag resists speed, and torque steers left or right. Trained without help, the agent skied straight down and never found the gate rewards. A difficulty parameter was introduced so that a curriculum could start with wide, centred gates.

**Environment, V2 (heading-based).** Redesigned so that the control problem matches skiing more closely:

- Action `[steer, brake]` in `[-1, 1]`: steering rotates the heading, braking increases drag.
- A carving force redirects velocity toward the heading, and the steer rate decreases with speed.
- Crash when centripetal acceleration exceeds 12.0 m/s², or when the skier leaves the track.
- 15-dimensional observation: normalised position and velocity, `sin(θ)` and `cos(θ)` (avoids the discontinuity at ±π), speed, relative position of the next two gates, gate width, a directional lateral-error feature, share of gates passed, and current difficulty.
- 4 gates instead of 8 and two track layouts (`compact`, `wide`). `wide` is the default and the main experimental setting.
- Difficulty `d ∈ [0, 1]` moves gates further from the centre, narrows them, raises the miss penalty and shortens the time budget.
- Reward hierarchy: survival first, then progress, then slalom quality. It combines an alive bonus, downhill velocity, shaping terms, gate bonuses, difficulty-scaled miss penalties, a finish reward, and crash and timeout penalties.

**Agent.** PPO with a shared MLP backbone (15 → 128 → 128 → 128, tanh), a Gaussian actor head with a learnable log-std, and a critic head. Actions are squashed with tanh, and the log-probability includes the Jacobian correction. Earlier versions clipped actions without this correction, which gave wrong importance ratios. Hyperparameters: Adam, lr 3e-4, γ = 0.995, GAE λ = 0.97, clip 0.2, entropy 0.01, 4 epochs, rollout 2048, gradient clipping 0.5.

**Curriculum.** Every 15,000 steps the policy is evaluated at its current difficulty and again at d = 0.0 to check for regression. Promotion depends on gate-pass and finish-rate thresholds over consecutive evaluations. Strategies differ in step size and in whether episodes sample a single difficulty or a range around it. The `focused` strategy (step 0.05, sampling ±0.08) gave cleaner learning than `mixed`.

**TD3.** A TD3 agent was implemented on the same environment and training loop as a comparison, but there was no time to tune it.

## Results

From the project report ([report/slalom_skiing_report.pdf](report/slalom_skiing_report.pdf), Table 1):

| Setting | Difficulty | Outcome | Gates passed |
|---|---|---|---|
| V1 baseline | 0.0 | Easy course solved | 8.0 / 8 |
| V1 sweep | 0.3 | Strong decline in gate success | 4.4 / 8 |
| V1 sweep | 0.5 | Goes downhill without slalom | 0.0 / 8 |
| V2 focused warm-start | 0.2 | Moderate generalization | 2.0 / 4 |
| V2 focused warm-start | 0.5 | Best sweep result | 2.47 / 4 |
| V2 focused warm-start | 0.8 | Breakdown begins | 0.80 / 4 |
| V2 focused warm-start | 1.0 | Partial behaviour only | 0.90 / 4 |

- **V1:** across 3 seeds, the baseline reached 100% finish rate, 100% perfect runs and 8/8 gates at d = 0.0 ([v1/baseline_results/baseline_report.json](v1/baseline_results/baseline_report.json)). The difficulty sweep shows that this did not transfer: gate success collapses around d = 0.2 to 0.3 ([v1/baseline_results/difficulty_sweep.png](v1/baseline_results/difficulty_sweep.png)).
- **V2:** curriculum training from scratch stayed at d = 0.0 over 1.5 million steps. Warm-starting from an easier pretrained policy, the focused curriculum reached d = 0.5 over the same budget, with long plateaus around d = 0.4 and 0.45 ([v2/checkpoints/curriculum_focused_warm_seed_0/](v2/checkpoints/curriculum_focused_warm_seed_0/)). Episode reward falls as the curriculum hardens ([episode_rewards.png](v2/checkpoints/curriculum_focused_warm_seed_0/episode_rewards.png)), so difficulty reached and gate statistics are the more meaningful progress signals.
- **TD3:** over 1.2 million steps the reward oscillated and the curriculum never advanced beyond d = 0.0 ([td3/checkpoints_td3/seed_0/metrics.json](td3/checkpoints_td3/seed_0/metrics.json)). The report attributes this to the deterministic actor's sensitivity to the large sparse rewards.

## How to run

### Prerequisites

- Python 3.12 (the version used for the project)
- `pygame`, only if you want to watch episodes with `--render`

### 1. Install

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Each version folder (`v1/`, `v2/`, `td3/`) is self-contained, and output paths are relative to the working directory, so run the scripts from inside the folder. The steps below use `v2/`, the final version.

```bash
cd v2
```

### 2. Evaluate a trained policy

```bash
python train_v2.py --eval --checkpoint best_runs/best_iter_finish/policy_983040_maxd0.25_finish100_g3o4.pt --difficulty 0.0 0.25 0.5
```

Runs 20 deterministic episodes per difficulty and prints finish rate, fall rate, gates passed and missed, perfect-run rate, score and reward. Add `--render` to watch the runs and `--layout compact` to use the shorter track (default: `wide`).

### 3. Difficulty sweep

```bash
python train_v2.py --difficulty-sweep --checkpoint best_runs/best_iter_finish/policy_983040_maxd0.25_finish100_g3o4.pt
```

Evaluates the policy on 11 difficulties from 0.0 to 1.0 (30 episodes each) and writes `baseline_results/difficulty_sweep.json` and a 6-panel plot, `difficulty_sweep.png`. Use `--sweep-steps` and `--sweep-episodes` to change the grid.

### 4. Train with curriculum learning

```bash
# Warm start, as in the final run reported
python train_v2.py --curriculum --curriculum-strategy focused --seed 0 --checkpoint best_runs/best_iter_finish/policy_983040_maxd0.25_finish100_g3o4.pt

# From scratch
python train_v2.py --curriculum --curriculum-strategy focused --seed 0
```

Strategies: `conservative`, `aggressive`, `mixed` (default), `focused` and `fine_tune`. Every 15,000 steps the policy is evaluated at its current difficulty and at d = 0.0, and promoted when it meets the strategy's gate and finish thresholds. Output goes to `checkpoints_v3/curriculum_<strategy>_<warm|scratch>_seed_<N>/`: checkpoints tagged with their difficulty, `curriculum_metrics.json`, `curriculum_progress.png` and `episode_rewards.png`. The focused curriculum runs for 1.5 million steps.

### 5. Train without curriculum, across seeds

```bash
python train_v2.py --seed 0                 # single run at d = 0.0
python train_v2.py --baseline --seeds 0 1 2 # one run per seed, then a cross-seed summary
python train_v2.py --robustness --seed 0    # repeated validation of every saved checkpoint
```

Single runs write checkpoints every 50,000 steps to `checkpoints_v3/seed_<N>/` and a training curve to `training_curves/`. The baseline adds `baseline_results/baseline_report.json`, and the robustness check writes `baseline_results/robustness_seed<N>.json`.

### 6. V1 and TD3

- `v1/`: `python train_legacy.py` runs the V1 torque-based environment and `python train.py` an intermediate 8-gate heading-based version. Both take the flags above. The included `v1/checkpoints/seed_*/` policies come from V1, so evaluate them with `train_legacy.py`. See [v1/README.md](v1/README.md).
- `td3/`: `python train_td3.py` supports `--eval`, `--baseline`, `--curriculum`, `--difficulty` and `--layout`, and writes to `checkpoints_td3/` and `training_curves/`.

Only five policies are included. The other checkpoints (about 420 files) are not tracked and are recreated by the commands above.

<!-- TODO(Yann): the final run folder keeps only policy_425984_d0.25.pt; add the d = 0.5 policy if you still have it -->

## Repository layout

```
rl-slalom-skiing/
├── report/
│   ├── slalom_skiing_report.pdf      final report (8 pages)
│   └── project_proposal.pdf          initial proposal
├── v1/                               V1 code, baseline and early curriculum runs
│   ├── README.md                     usage notes for this version and all CLI flags
│   ├── train_legacy.py               V1 training loop (torque-based, 1D action)
│   ├── train.py                      intermediate heading-based version (8 gates)
│   ├── envs/                         ski_env_legacy.py (V1), ski_env.py (intermediate)
│   ├── agents/                       PPO actor-critic, rollout buffer, update
│   ├── baseline_results/             3-seed baseline report, difficulty sweep (json + plot)
│   ├── training_curves/              per-seed training curves
│   └── checkpoints/                  run metrics and plots; final policy of each baseline seed
├── v2/                               final heading-based environment (used for the report's V2 results)
│   ├── README.md                     usage notes for this version
│   ├── train_v2.py                   PPO training, evaluation, curriculum, difficulty sweep
│   ├── envs/ski_env_v2.py            V2 environment
│   ├── agents/ppo_agent_v2.py        PPO with squashed Gaussian policy
│   ├── checkpoints/curriculum_focused_warm_seed_0/   final run: metrics, Fig. 1 and Fig. 2 of the report
│   └── best_runs/best_iter_finish/   earlier focused run; its step-983040 checkpoint matches the final run's warm start
└── td3/                              TD3 trial on the V2 environment
    ├── train_td3.py
    ├── agents/td3_agent.py
    ├── envs/ski_env_v3.py            same file as v2/envs/ski_env_v2.py
    └── checkpoints_td3/seed_0/metrics.json
```

The report refers to the code folders by their original names: `Enora` is now `v1/`, and `Skier/v2` and `Skier/td3` are now `v2/` and `td3/`.

## Limitations and possible extensions

Results come from a single seed for V2 and TD3. The agent passes on average fewer than 3 of 4 gates at every difficulty, and performance drops at d ≥ 0.8. Solving V1 at d = 0.0 turned out to hide a lack of real slalom skill.

Extensions named in the report:

- Stronger policy architectures, or richer curriculum strategies.
- Methods that improve sample efficiency and exploration in sparse, long-horizon settings.
- Domain randomization or procedural track generation, to test generalization beyond a fixed set of layouts.
- For TD3: rescaling the rewards and tuning the exploration noise, which there was no time to do.

## Acknowledgements and license

ChatGPT was used as drafting assistance for the report writing. Main references: Schulman et al., *Proximal Policy Optimization Algorithms* (2017), Schulman et al., *High-Dimensional Continuous Control Using Generalized Advantage Estimation* (2015), and Gymnasium (Farama Foundation).

No license is provided. All rights are reserved by the authors.
