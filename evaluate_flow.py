"""
Evaluation script for a trained (Informed-)SAC agent on the 2D cylinder
flow-control environment.

Runs ONE episode for a user-defined horizon with a deterministic policy and
lets the underlying CFD environment write its per-step ``<n_env>_debug.csv``
(``Drag;Lift;Jet0;...``) into ``--data-save-path`` (e.g. ``data_evaluation``).

The env / wrapper / trainer construction mirrors ``train_flow_immediatepush.py``
exactly so that the saved weights line up with the rebuilt networks.

Usage
-----
    python evaluate_flow.py \
        --config test/cyl2_y2_nonlinear_multistep_largebatch_horizon3/flow_config_nonlinear_v2.yml \
        --task   cyl2_y2_drag \
        --mode   informed \
        --horizon 600 \
        --model-dir   test/cyl2_y2_nonlinear_multistep_largebatch_horizon3/model/informed \
        --vecnormalize test/cyl2_y2_nonlinear_multistep_largebatch_horizon3/model/informed/vecnormalize.pkl \
        --data-save-path test/cyl2_y2_nonlinear_multistep_largebatch_horizon3/data_evaluation
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np
import torch
from stable_baselines3.common.vec_env import (
    DummyVecEnv,
    VecFrameStack,
    VecMonitor,
    VecNormalize,
)

# ---------------------------------------------------------------------------
# Make local packages importable (must happen BEFORE importing train_flow_*).
# ---------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
FLOW_ENV_DIR = os.path.join(SCRIPT_DIR, "flow_env")
sys.path.insert(0, SCRIPT_DIR)
sys.path.insert(0, FLOW_ENV_DIR)
sys.path.insert(0, os.path.join(FLOW_ENV_DIR, "simulation_base"))

# Reuse the exact training-side builders so the rebuilt nets line up with the
# saved weights.  This guarantees the wrapper stack, encoder shape and policy
# input dim all match what produced the checkpoint.
from train_flow_immediatepush import (  # noqa: E402
    DEFAULTS,
    FLOW_ENV_DIR as TRAIN_FLOW_ENV_DIR,  # for sanity
    ObservationMaskWrapper,
    TaskConfig,
    build_trainer,
    load_config,
    make_flow_env_fn,
    merge_informed_params,
    parse_hidden_sizes,
    set_seed,
)
from common.buffers import LiveEpisodeSequenceReplayBuffer  # noqa: E402


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def find_task(tasks: list[dict], name: str | None) -> dict:
    if name is None:
        if len(tasks) != 1:
            raise ValueError(
                "Multiple tasks in config; use --task to pick one explicitly."
            )
        return tasks[0]
    for t in tasks:
        if t.get("name") == name:
            return t
    raise ValueError(f"Task '{name}' not found in config.")


def build_eval_env(
    task: TaskConfig,
    task_cfg: dict,
    defaults: dict,
    mode: str,
    horizon: int,
    data_save_path: str,
    seed: int,
    vecnormalize_path: str | None,
):
    """Build a *single-env* DummyVecEnv with the same wrapper stack as training.

    The CFD env opens its mesh / restart files via **relative** paths
    (``meshes/...``).  Because we use ``DummyVecEnv`` here (single env, runs
    in-process), every later ``env.reset()`` / ``env.step()`` call must also
    happen with ``cwd == flow_env``.  So we chdir into ``flow_env`` and return
    the original cwd to the caller, which is responsible for restoring it
    after ``env.close()``.  (Training uses ``SubprocVecEnv``, where each worker
    is a separate process that keeps its own cwd, so the training script can
    chdir back immediately after spawning.)
    """
    informed_params = merge_informed_params(task_cfg, defaults)
    n_stack = int(task_cfg.get("n_stack",
                               informed_params.get("n_stack",
                                                   defaults.get("n_stack", 1))))

    original_cwd = os.getcwd()
    os.chdir(FLOW_ENV_DIR)

    env_fn = make_flow_env_fn(
        distribution_type=task.distribution_type,
        horizon=horizon,                       # user-defined eval horizon
        second_cylinder_x=task.second_cylinder_x,
        second_cylinder_y=task.second_cylinder_y,
        save_state=task.save_state,
        data_save_path=data_save_path,         # -> data_evaluation/*_debug.csv
        seed=seed,
        n_env_idx=0,
    )
    env = DummyVecEnv([env_fn])
    # NOTE: we deliberately do NOT chdir back here.  DummyVecEnv runs the env
    # in-process, so the cwd at reset()/step() time must remain flow_env for
    # the CFD solver to find its meshes/*.pkl.

    # VecMonitor writes episode summary (length, return) to monitor.csv.
    # data_save_path is resolved to an absolute path by the caller, so this is
    # cwd-independent.
    monitor_path = os.path.join(data_save_path, "eval_monitor.csv")
    env = VecMonitor(env, filename=monitor_path)

    use_vecnormalize = task_cfg.get("use_vecnormalize", defaults["use_vecnormalize"])
    if use_vecnormalize:
        if vecnormalize_path is None or not os.path.exists(vecnormalize_path):
            raise FileNotFoundError(
                f"use_vecnormalize=True in config but VecNormalize stats not "
                f"found at: {vecnormalize_path!r}"
            )
        env = VecNormalize.load(vecnormalize_path, env)
        # Freeze normalisation stats; never normalise rewards during eval.
        env.training = False
        env.norm_reward = False

    if mode == "pomdp":
        input_idxs = task_cfg.get("informed_obs_indices", None)
        if input_idxs is None:
            raise ValueError("Missing 'informed_obs_indices' for pomdp mode.")
        env = ObservationMaskWrapper(env, input_idxs)

    if mode != "normal" and n_stack > 1:
        env = VecFrameStack(env, n_stack=n_stack)

    return env, n_stack, informed_params, original_cwd


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def run_evaluation(args: argparse.Namespace) -> None:
    defaults, tasks = load_config(args.config)
    task_cfg = find_task(tasks, args.task)

    # --- TaskConfig parsing (mirrors train_flow_immediatepush.run_task) ---
    task_fields = {f.name for f in TaskConfig.__dataclass_fields__.values()}
    task_kwargs = {k: task_cfg[k] for k in task_fields if k in task_cfg}
    for k in task_fields:
        if k not in task_kwargs and k in defaults:
            task_kwargs[k] = defaults[k]
    task = TaskConfig(**task_kwargs)

    # Override horizon with the user-defined eval horizon
    task.horizon = int(args.horizon)

    seed = int(args.seed if args.seed is not None
               else task_cfg.get("seed", defaults["seed"]))
    set_seed(seed)

    # ---- resolve paths ----
    config_dir = os.path.dirname(os.path.abspath(args.config))
    model_dir = args.model_dir or os.path.join(
        defaults["model_dir"], args.mode
    )
    if not os.path.isabs(model_dir):
        model_dir = os.path.abspath(model_dir)
    model_prefix = os.path.join(model_dir, "sac")

    vecnorm_path = args.vecnormalize
    if vecnorm_path is None:
        cand = os.path.join(model_dir, "vecnormalize.pkl")
        vecnorm_path = cand if os.path.exists(cand) else None
    elif not os.path.isabs(vecnorm_path):
        vecnorm_path = os.path.abspath(vecnorm_path)

    data_save_path = args.data_save_path or os.path.join(
        config_dir, "data_evaluation"
    )
    if not os.path.isabs(data_save_path):
        data_save_path = os.path.abspath(data_save_path)
    os.makedirs(data_save_path, exist_ok=True)

    print(f"[eval] config        : {args.config}")
    print(f"[eval] task          : {task.name}  mode={args.mode}")
    print(f"[eval] horizon       : {task.horizon}  seed={seed}")
    print(f"[eval] model prefix  : {model_prefix}")
    print(f"[eval] vecnormalize  : {vecnorm_path}")
    print(f"[eval] data_save_path: {data_save_path}")

    # ---- env ----
    # build_eval_env chdirs into flow_env and does NOT restore the cwd, because
    # the in-process DummyVecEnv needs cwd=flow_env at every reset/step.
    env, n_stack, informed_params, original_cwd = build_eval_env(
        task=task,
        task_cfg=task_cfg,
        defaults=defaults,
        mode=args.mode,
        horizon=task.horizon,
        data_save_path=data_save_path,
        seed=seed,
        vecnormalize_path=vecnorm_path,
    )

    raw_action_dim = env.action_space.shape[0]
    action_dim = raw_action_dim
    action_scale = float(env.action_space.high[0])
    state_dim = int(env.observation_space.shape[0])

    use_prev_action = args.mode == "informed" and task_cfg.get(
        "augment_prev_actions", informed_params.get("augment_prev_actions", True)
    )

    # ---- trainer (we only need policy_net.get_action) ----
    batch_size = int(task_cfg.get("batch_size", defaults["batch_size"]))
    multistep_horizon = int(task_cfg.get(
        "multistep_horizon",
        informed_params.get("multistep_horizon", defaults.get("multistep_horizon", 5)),
    ))
    temporal_coef = float(task_cfg.get(
        "temporal_coef",
        informed_params.get("temporal_coef", defaults.get("temporal_coef", 0.5)),
    ))
    hidden_sizes = parse_hidden_sizes(
        task_cfg.get("hidden_dim", defaults["hidden_dim"]))

    # Dummy buffer: never populated, never sampled. Just satisfies trainer ctor.
    replay_buffer = LiveEpisodeSequenceReplayBuffer(
        capacity=max(multistep_horizon * 2, 8),
        seq_len=multistep_horizon,
    )

    sac_trainer = build_trainer(
        mode=args.mode,
        replay_buffer=replay_buffer,
        state_dim=state_dim,
        action_dim=action_dim,
        hidden_sizes=hidden_sizes,
        ent_coef=task_cfg.get("ent_coef", defaults["ent_coef"]),
        target_entropy=task_cfg.get("target_entropy",
                                    defaults.get("target_entropy", "auto")),
        soft_tau=float(task_cfg.get("soft_tau", defaults["soft_tau"])),
        gamma=float(task_cfg.get("gamma", defaults["gamma"])),
        batch_size=batch_size,
        task_cfg=task_cfg,
        defaults=defaults,
        log_dir=data_save_path,
        tb_log_every=10_000_000,
        learning_rate=float(task_cfg.get("learning_rate",
                                         defaults.get("learning_rate", 1e-4))),
        critic_target_update_frequency=int(
            task_cfg.get("critic_target_update_frequency",
                         defaults.get("critic_target_update_frequency", 1))),
        use_prev_action=use_prev_action,
        raw_action_dim=raw_action_dim,
        multistep_horizon=multistep_horizon,
        temporal_coef=temporal_coef,
    )

    # ---- load weights ----
    print(f"[eval] loading model from prefix: {model_prefix}")
    sac_trainer.load_model(model_prefix)

    try:
        # ---- single deterministic episode ----
        obs = env.reset()
        prev_action = np.zeros((1, raw_action_dim), dtype=np.float32)

        ep_return = 0.0
        rows: list[list[float]] = []  # mirror of debug.csv, kept in memory too

        for step in range(task.horizon):
            with torch.no_grad():
                action = sac_trainer.policy_net.get_action(
                    obs[0],
                    deterministic=True,
                    prev_action=prev_action[0] if use_prev_action else None,
                )
            action = np.asarray(action, dtype=np.float32).reshape(1, -1)
            env_action = action * action_scale

            next_obs, reward, done, infos = env.step(env_action)
            ep_return += float(reward[0])
            rows.append([step, float(reward[0]), float(action[0, 0])])

            prev_action = action
            obs = next_obs

            if done[0]:
                print(f"[eval] episode finished at step {step + 1} "
                      f"(TimeLimit.truncated={infos[0].get('TimeLimit.truncated')})")
                break

        # Write a compact per-step rollout summary alongside the env's <n>_debug.csv
        rollout_csv = os.path.join(data_save_path, "eval_rollout.csv")
        with open(rollout_csv, "w", newline="") as f:
            w = csv.writer(f, delimiter=";")
            w.writerow(["step", "reward", "action0"])
            w.writerows(rows)

        print(f"[eval] episode return = {ep_return:.4f} over {len(rows)} steps")
        print(f"[eval] rollout summary -> {rollout_csv}")
        print(f"[eval] env debug CSV   -> {os.path.join(data_save_path, '0_debug.csv')}")

        env.close()
    finally:
        # Restore the caller's cwd (we chdir'd into flow_env in build_eval_env).
        os.chdir(original_cwd)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Deterministic single-episode evaluation of a trained "
                    "(Informed-)SAC flow-control agent."
    )
    p.add_argument("--config", required=True,
                   help="YAML config used for the training run.")
    p.add_argument("--task", default=None,
                   help="Task name in the config (omit if there's only one).")
    p.add_argument("--mode", default="informed",
                   choices=["normal", "informed", "pomdp"],
                   help="Must match the mode the checkpoint was trained with.")
    p.add_argument("--horizon", type=int, required=True,
                   help="User-defined episode length (env steps).")
    p.add_argument("--model-dir", default=None,
                   help="Directory containing sac_q1/sac_q2/sac_policy "
                        "(default: <config defaults.model_dir>/<mode>).")
    p.add_argument("--vecnormalize", default=None,
                   help="Path to vecnormalize.pkl (default: "
                        "<model-dir>/vecnormalize.pkl if present).")
    p.add_argument("--data-save-path", default=None,
                   help="Where the env writes its <n>_debug.csv "
                        "(default: <config dir>/data_evaluation).")
    p.add_argument("--seed", type=int, default=None,
                   help="Override seed (default: from config).")
    return p.parse_args()


if __name__ == "__main__":
    run_evaluation(parse_args())
