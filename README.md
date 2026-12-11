# Sepsis treatment policies with reinforcement learning

Group project for the Reinforcement Learning course in the MSc in Data Science and Advanced Analytics at NOVA IMS, by Maria Pimentel, Gonçalo Arrobas and Tiago Antunes. It started in [Maria Pimentel's repository](https://github.com/mariatavarespimentel/RL-ICU-Sepsis), and its commit history is preserved here.

Agents learn vasopressor and IV-fluid dosing on `Sepsis/ICU-Sepsis-v2`, a benchmark simulator derived from MIMIC-III. The reward is survival minus a small penalty on treatment intensity (`lam = 0.02`), so a policy can earn return by treating less as well as by saving more patients. For that reason survival and intensity are reported separately, not only the return. In the continuous setting the best agent, DQN tuned with Optuna and trained for 1M steps, reaches 70.8% survival, against 63.7% for a random policy and 63.9% for the clinician-derived expert policy, and it treats less intensively than either.

The benchmark is simulated. Nothing here is clinical advice, and the repository contains no patient-level data.

## Two configurations

**A, tabular.** The discrete MDP with 716 states and 25 actions (5 vasopressor × 5 fluid levels). The transition and reward model is known, so Policy Iteration gives the exact optimum, and Q-learning and SARSA are measured against it. See [rl_sepsis_configA.ipynb](rl_sepsis_configA.ipynb).

**B, deep RL.** Each state becomes a 47-dimensional vector of physiological features, and three wrappers add clinical failure modes: observation noise, missing labs and rare acute deterioration. DQN, PPO and A2C (Stable-Baselines3) are trained with and without observation normalisation. See [rl_sepsis_configB.ipynb](rl_sepsis_configB.ipynb) and [sepsis_rl.py](sepsis_rl.py).

## Results

Survival over 1,000 evaluation episodes with fixed seeds. The Config B figures have 95% bootstrap intervals of about ±3 points.

| Config | Policy | Survival | Treatment intensity |
|---|---|---:|---:|
| A | Policy Iteration (optimum) | 78.8% | 0.163 |
| A | SARSA | 72.6% | 0.462 |
| A | Q-learning | 71.3% | 0.486 |
| A | Random | 68.7% | 0.494 |
| B | DQN | 70.8% | 0.269 |
| B | PPO | 66.6% | 0.170 |
| B | A2C | 66.3% | 0.121 |
| B | Behavioural cloning | 64.7% | 0.287 |
| B | Expert (AI Clinician) | 63.9% | 0.311 |
| B | Random | 63.7% | 0.496 |

The random baseline is high and the gap to the optimum is small, about 10 points even with the model known, so any gain is modest by construction and easy to overstate. The two configurations have different baselines (random survival of 68.7% in A and 63.7% in B), so compare policies within a configuration. PPO and A2C gain less than 3 points of survival over random, inside the overlap of their intervals, and most of their extra return comes from treating less. DQN is the only deep agent whose survival gain over random and over the expert policy is clear of the intervals.

Other analyses, all with figures in [plots/](plots) and written up in [report/report.pdf](report/report.pdf):

- Degradation per failure mode (clean, noisy, missing labs, acute), against a random baseline split the same way.
- DQN feature importance through Q-value perturbation, and treatment intensity and 5 × 5 dose-grid views of the learned policies.
- SOFA potential-based reward shaping (Ng et al., 1999), applied during training only. In a 150k-step ablation it raised PPO's survival. It is not used for the headline agents above, which were trained on the true reward.
- A three-seed check of DQN and PPO at 300k steps ([run_multiseed.py](run_multiseed.py)), behavioural cloning of the clinician policy ([run_bc.py](run_bc.py)), and a Q-value overestimation diagnostic ([run_upgrades.py](run_upgrades.py)).

## Running it

```bash
pip install -r requirements.txt
```

Use a UTF-8 console. The environment prints Unicode, and a Windows `cp1252` console raises `UnicodeEncodeError`.

Run the Config A notebook first. It takes a few minutes and writes `configA_results.json`, which the Config B comparison reads. The Config B notebook loads the committed results and figures, so it needs no training.

Retraining Config B goes through `sepsis_rl.train_agent()`. Its default of 150,000 steps is a quick preview; the reported agents used 1,000,000 steps, which take hours and benefit from a GPU. `regenerate_configB.py` then re-evaluates the tuned 1M models and redraws the figures. The trained models are not committed (`models/` is git-ignored), so it needs a local training run first. Evaluation always uses the default environment and the true reward.

The result files (`configA_results.json`, `configB_*.json`, `configB_1m_compare_configs.csv`) stay at the repository root because the scripts read them from there.

## Tests

CI ([quality.yml](.github/workflows/quality.yml)) compiles the code, checks that the notebooks are valid JSON and runs consistency tests over the committed result files. None of it needs the RL dependencies:

```bash
python -m unittest discover -s tests -v
```

## Licence

No open-source licence has been granted; see [LICENSE](LICENSE). The ICU-Sepsis benchmark and third-party libraries keep their own terms. Citation metadata is in [CITATION.cff](CITATION.cff).
