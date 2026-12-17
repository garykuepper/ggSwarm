# AGENTS.md — ggSwarm

Canonical agent instructions; `CLAUDE.md` is a symlink to this file. Rules
marked MANDATORY always apply; rules marked SHOULD apply unless you state a
reason.

**Reference library:** Regulations, papers, standards and textbooks live in
gg-library. Find them with the `gg-library` skill or `research library`, cite
by `library_id` and exact source, and disclose gaps; use `research` for new
online research. Keep annotations here and source files in the library.
Archived regulatory copies are not proof of current rules.

## Project state

The repo hosts two programs:

- **ggSwarm Capstone (v1):** shipped 2026-04-24 and frozen. Docs in
  `docs/capstone/`, tag `v1.0.0-capstone`, branch `capstone`. Edit
  `docs/capstone/**` only to fix dangling links during reorgs.
- **ggSwarm Live:** status and priorities live in
  `~/sky-stack/ggSkyGrid/PLAN.md`; link to it. Since 2026-09-23 a
  deterministic plan-and-certify core (`~/sky-stack/ggChoreo`) comes first, then
  online decentralized replanning behind a safety filter. The GATv2+PPO policy
  stays as a benchmarked challenger behind that filter. Hardware is Crazyflie
  indoors, then the ArduPilot show drone outdoors (not PX4). Docs in
  `docs/ggswarm_live/` predate that pivot.

The rules below come from the capstone-era workflow. They govern sim-only and
capstone-tree work now, and a ggSwarm Live rules section will join them when
Phase 1 (Sim) starts.

## Environment

- Write Unix shell syntax in Bash tool calls. In Windows PowerShell, chain with
  `;` or separate calls, use `Select-Object -First N` for `head`, and use the
  Grep tool instead of `rg`.
- On Windows, move files with `gcloud storage cp`; `gcloud storage rsync`
  corrupts paths.
- In `gcloud compute ssh --command="..."`, escape `$` as `\$` or wrap the
  command in single quotes.

## Architecture

Isaac Lab with SKRL PPO, single-agent (not MAPPO). A `DirectRLEnv` runs one
Crazyflie per env and every env shares one policy: centralized training (shared
PPO), decentralized execution (each drone runs the same policy independently).
Task ID `ggswarm-v0`; env, config and agent files live in
`source/ggswarm/ggswarm/tasks/direct/ggswarm/`, with the PPO config at
`agents/skrl_ppo_cfg.yaml` (quadcopter-proven hyperparameters).

## GCE training

GCE is for training only. Play, video, trajectories and TensorBoard run
locally.

- Instance `isaacsim`, zone `us-central1-a`, project `gg-swarm`. Repo on the
  VM: `~/ggSwarm`; Python: `~/ggSwarm/env_isaaclab/bin/python`.
- The only valid bucket is `gs://gg-swarm-training-logs`.
- Launch:

  ```text
  gcloud compute ssh isaacsim --zone=us-central1-a --project=gg-swarm \
    --command='cd ~/ggSwarm && git pull origin main && \
    nohup ~/ggSwarm/env_isaaclab/bin/python scripts/skrl/train.py \
    --headless --task ggswarm-v0 --num_envs 4096 \
    --max_iterations 500 --log_subdir p2a \
    > ~/train_ggswarm_<label>.log 2>&1 &'
  ```

- Name logs with serialized run labels (`train_ggswarm_p2a-1.log`,
  `train_ggswarm_p2a-2.log`). The label's phase matches `--log_subdir` and its
  number increments per run. Follow a run with
  `tail -f /home/gkuep/train_ggswarm_<label>_*.log` over the same ssh.
- After training, push logs to GCS by hand:

  ```text
  gcloud compute ssh isaacsim ... --command='gcloud storage cp -r \
    ~/ggSwarm/logs/skrl/ggswarm/<subdir>/<run> \
    gs://gg-swarm-training-logs/logs/skrl/ggswarm/<subdir>/'
  ```

## Local runs and video (MANDATORY)

Scripts live in `scripts/skrl/` (`train.py`, `play.py`). On Windows run
`env_isaaclab/Scripts/python.exe`; on Linux use the local Isaac Lab venv
python.

- `play.py --task ggswarm-v0 --checkpoint <path>` plays locally with the GUI;
  add `--video --video_prefix <run_label>` to record, or
  `--trajectories --play_length 500` for plots.
- Always pass `--video_prefix <run_label>` when recording. Videos use NVENC
  H.264 through `ggswarm.viz.nvenc_recorder` at 1920×1080 (set in
  `GgswarmEnvCfg.viewer`).
- Record the run label in `docs/ggswarm_live/status/changelog.md`.

## Smoke test before GCE (MANDATORY)

Run a short local test before any GCE launch, and confirm there are no errors,
training progresses and the correct task loads:

```text
env_isaaclab/Scripts/python.exe scripts/skrl/train.py --headless \
  --task ggswarm-v0 --num_envs 64 --max_iterations 5
```

## Post-training review (MANDATORY)

After every training run, before any reward change or relaunch:

1. Check TensorBoard scalars (reward, episode length, policy std).
2. Run play with `--trajectories` and verify the behavior visually.
3. Log the results in `docs/ggswarm_live/status/changelog.md`.

## Code rules (MANDATORY)

- **Rewards:** every reward term has a scale in `GgswarmEnvCfg`, plus a
  sigma or threshold parameter where applicable. Planned but disabled terms
  sit at `0.0` in the cfg. Log each Live reward change with its rationale in
  `docs/ggswarm_live/status/changelog.md`.
- **Constants:** every tunable constant in env core is a cfg parameter.
- **Tensor shapes:** the first access of any drone tensor (`pos_w`, `quat_w`,
  `lin_vel_b`, `ang_vel_b`, `actions`, `rewards`, intermediates) carries a
  comment such as `# shape: [num_envs, dim]`.
- **Per-step allocation:** `_pre_physics_step`, `_apply_action`,
  `_get_observations`, `_get_rewards` and `_get_dones` allocate nothing
  (`torch.zeros`, `ones`, `empty`, `full` and `tensor.clone()` stay out).
  Pre-allocate scratch buffers in `__init__` and reuse them.
- **Logging:** per-step env code uses `logger.*`: `info` for one-time init,
  `debug` for per-episode diagnostics, `warning` for unexpected recoverable
  cases. `print()` belongs in `scripts/` and demos.

## Docs and style (SHOULD)

| Document | Update trigger |
| :--- | :--- |
| `docs/ggswarm_live/status/changelog.md` | Every reward change, phase transition or major bug fix (Live program) |
| `docs/ggswarm_live/status/log.md` | Rolling notes, no fixed cadence |
| `docs/ggswarm_live/phases/` | Phase start or completion |

- New public functions and dataclass fields carry full type annotations, and
  new public classes and functions carry at least a one-line docstring.
- New functions stay at or below cyclomatic complexity 15 (the ruff cap in
  `pyproject.toml` is 30).
- Markdown lint comes from `.markdownlint-cli2.jsonc` and spelling exceptions
  live in `cspell.json`.
