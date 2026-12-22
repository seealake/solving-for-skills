# Third-Party Implementations and External Tools

Original license files accompany all vendored source under `ogbench/` and `third_party/`.

## Vendored Code

| Component | Location | License | Upstream Source |
| --- | --- | --- | --- |
| OGBench environments and reference agents | `ogbench/`, `third_party/ogbench_reference/` | MIT | https://github.com/seohongpark/ogbench |
| Occupancy Reward Shaping (ORS) actor/network utilities | `third_party/occupancy_reward_shaping/` | MIT | https://github.com/aravindvenu7/occupancy_reward_shaping |
| SHARSA (Horizon Reduction) | `third_party/horizon_reduction/`, `third_party/sharsa/` | MIT | https://github.com/seohongpark/horizon-reduction |
| CTA (Compositional Transduction with Latent Analogies; Kim et al., 2026) | `third_party/cta/` | **CC BY-NC-SA 4.0** *(Non-Commercial, ShareAlike)* | https://github.com/rllab-snu/CTA |
| DQC (Decoupled Q-Chunking) | `third_party/dqc/` | MIT | https://github.com/ColinQiyangLi/dqc |
| LAVL (Kang et al., 2026) | `third_party/lavl/` | MIT (`third_party/lavl/LICENSE`) | https://github.com/oh-lab/LAVL |

The top-level MIT license applies to the original code. The CTA files retain
[their own license](third_party/cta/LICENSE) ([CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)).
This distribution adds package markers, adapts CTA imports to the local
`third_party.cta` namespace and marks one math docstring as a raw string.

Baseline-specific namespaces keep their network and dataset implementations separate.
Adapters retain the paper's learning hyperparameters, samplers, and model capacities.
Full ORS occupancy/reward/policy training scripts are available from the upstream
Occupancy Reward Shaping repository linked above.

## Optional External Tools (Appendix D Studies)

| Tool / Dataset | Used By | Upstream Source |
| --- | --- | --- |
| Fast Downward (`fast-downward.py`) | `experiments/studies/puzzle_planning_eval.py`, `puzzle_board_scaling.py` | https://www.fast-downward.org |
| Gymnasium-Robotics & Minari (`D4RL/kitchen/mixed-v2`) | `experiments/studies/kitchen_composition.py` | https://github.com/Farama-Foundation/Gymnasium-Robotics |
| Lean 4 (4.34.0) | `theory/ModelAndQueue.lean`, `theory/ConcreteDictionaries.lean` | https://lean-lang.org |
