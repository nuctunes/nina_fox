### v0.4.1 — Training and Evaluation Results

| **Metric** | **Value** |
| --- | --- |
| Machine | B |
| Algorithm | PPO (MlpPolicy) |
| Requested training timesteps | 100000 |
| Effective training timesteps | 100096 |
| Training duration | 00:33:32 |
| Training device | CUDA (NVIDIA GeForce RTX 5060) |
| Training timelapse frames | 10009 |
| Post-training evaluation steps | Not recorded |
| Recorded episode frames | 7 |
| Evaluated scenarios | 897 |
| Successful captures | 668 |
| Failed captures | 229 |
| Success rate | 74.47% |
| Mean capture steps (successes) | 8.51 |
| Mean extra steps (successes) | 0.35 |
| Optimal-path captures | 550 |
| Optimal captures among successes | 82.34% |
| Total blocked movements | 16579 |
| Distinct lake configurations | 10 |
| Model | `nina_ppo_model_v0.4.1.zip` |
| Training video | `nina_training_timelapse_v0.4.1.mp4` |
| Evaluation video | `nina_learning_v0.4.1.mp4` |
| Evaluation dataset | `evaluation_v0.4.1.csv` |

<!-- NINA_CONCLUSION_START -->
**Conclusion:** The v0.4.1 policy achieved a 74.47% success rate across 897 evaluation scenarios, compared with 61.65% in the most recent v0.4 training run. Replacing Manhattan-distance reward shaping with BFS-based distance shaping coincided with an improvement in capture performance and a reduction in blocked movements.

The agent successfully completed 3 of 58 scenarios requiring mandatory detours, compared with none in the previous run. However, obstacle navigation remains unreliable, with 55 mandatory-detour scenarios still ending in failure.

Among 668 successful captures, 550 (82.34%) followed optimal paths. Additionally, 50 unsuccessful episodes reached the 100-step limit without any blocked movements, suggesting that navigation failures may involve more than obstacle collisions.

These results provide preliminary evidence that BFS-based reward shaping may improve navigation, but they do not establish causality. Training randomness was not controlled, and an earlier v0.4 run achieved a higher overall success rate of 81.83%.

Next investigation: Analyze blocked movements and unsuccessful trajectories to distinguish obstacle-related failures from navigation loops. Subsequently, conduct repeated experiments using matched random seeds to isolate the effect of the reward function.
<!-- NINA_CONCLUSION_END -->
