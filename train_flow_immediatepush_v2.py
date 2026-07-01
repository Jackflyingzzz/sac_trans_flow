"""
Training script for the belief-state Informed-SAC trainer on the 2D
cylinder flow-control environment.

This is a drop-in variant of ``train_flow_immediatepush.py`` that:

  * Imports ``InformedSAC_Trainer`` from
    ``sac_v2_informed_reward_nextstate_nonlinear_v2_multistep_beliefstate_v1``
    (the distributional / belief-propagating student-teacher trainer).
  * Honours the YAML ``include_actions`` flag (default ``False``).
    When set to ``true`` the underlying env appends the action just
    executed to every per-frame observation, growing the per-frame
    layout from ``[probes]`` to ``[probes, action]``.  Combined with
    ``VecFrameStack(n_stack=N)`` this gives the agent a full per-frame
    action history for free, removing the need for any SAC-side
    ``prev_action`` plumbing.

    To make the student encoder actually consume the action features,
    just add their indices to ``informed_obs_indices`` in the YAML
    config.  For ``cyl2_body72_wake128`` with ``include_actions: true``
    the per-frame layout becomes
    ``[72 body probes (0..71), 128 wake probes (72..199), 4 jet actions
    (200..203)]`` (state_shape = 204), so the action indices are
    ``200, 201, 202, 203``.

Usage
-----
    python train_flow_immediatepush_beliefstate.py \
        --config test/cyl2_belief_state/flow_config_nonlinear_v2.yml \
        --task cyl2_y2_drag --mode informed
"""
from __future__ import annotations

import argparse
import os
import sys
import random
from dataclasses import dataclass

import numpy as np
import yaml
import torch
import gymnasium as gym
import gym as old_gym
import stable_baselines3.common.vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor, VecNormalize, VecFrameStack

# ---------------------------------------------------------------------------
# Import SAC modules and flow-env factory from the local folder
# ---------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
FLOW_ENV_DIR = os.path.join(SCRIPT_DIR, "flow_env")
sys.path.insert(0, SCRIPT_DIR)
sys.path.insert(0, FLOW_ENV_DIR)
sys.path.insert(0, os.path.join(FLOW_ENV_DIR, "simulation_base"))

from common.buffers import ReplayBuffer, LiveEpisodeSequenceReplayBuffer  # noqa: E402
from sac_v2 import SAC_Trainer                    # noqa: E402
from simulation_base.env import resume_env        # noqa: E402

# NOTE: use the belief-state variant
from sac_v2_informed_reward_nextstate_nonlinear_v2_multistep_v2 import (
    InformedSAC_Trainer,
)


# ============================== defaults ===================================

DEFAULTS = {
    # env
    "distribution_type": "cyl2_body72_wake128",
    "horizon": 5,
    "second_cylinder_x": 0.0,
    "second_cylinder_y": 3.0,
    "save_state": False,
    "data_save_path": "data",
    "n_env": 1,
    "n_stack": 3,
    # If True, the env appends the action just executed to every per-frame
    # observation.  Combined with VecFrameStack this gives the agent a
    # per-frame action history; add the corresponding indices to
    # ``informed_obs_indices`` to feed them into the student encoder.
    "include_actions": False,
    # sac
    "max_episodes": 5000,
    "batch_size": 32,
    "hidden_dim": "32|32|32",
    "update_iterations": 12,
    "replay_buffer_size": 1_000_000,
    "auto_entropy": True,
    "ent_coef": "auto_0.01",
    "target_entropy": "auto",
    "gamma": 0.99,
    "soft_tau": 0.005,
    "save_interval": 1,
    "seed": 0,
    "model_dir": "./model/flow",
    "log_dir": "./log/flow",
    "tb_log_every": 1,
    "use_vecnormalize": False,
    "vecnormalize_gamma": 0.99,
    "critic_target_update_frequency": 1,
    "learning_rate": 1e-4,
}


# ============================== helpers ====================================

@dataclass
class TaskConfig:
    name: str
    distribution_type: str = "cyl2_body72_wake128"
    horizon: int = 5
    second_cylinder_x: float = 0.0
    second_cylinder_y: float = 3.0
    save_state: bool = False
    data_save_path: str = "data"
    include_actions: bool = False


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(path: str):
    config_dir = os.path.dirname(os.path.abspath(path))
    with open(path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    defaults = {**DEFAULTS, **(config.get("defaults") or {})}
    tasks = config.get("tasks") or []
    if not tasks:
        raise ValueError("No tasks found in config.")

    # Resolve relative paths in defaults relative to the config file directory
    for key in ("model_dir", "log_dir", "data_save_path"):
        if key in defaults and not os.path.isabs(defaults[key]):
            defaults[key] = os.path.join(config_dir, defaults[key])

    return defaults, tasks


def parse_hidden_sizes(value):
    if isinstance(value, int):
        return [value]
    if isinstance(value, (list, tuple)):
        return [int(v) for v in value]
    if isinstance(value, str):
        parts = [p.strip() for p in value.split("|") if p.strip()]
        return [int(p) for p in parts]
    raise TypeError("hidden_dim must be int, list, or pipe-separated string")


def merge_informed_params(task_cfg: dict, defaults: dict) -> dict:
    params = dict(defaults.get("informed_params", {}) or {})
    params.update(task_cfg.get("informed_params", {}) or {})
    return params


# ============================== builder ====================================

def build_trainer(
    mode: str,
    replay_buffer,
    state_dim: int,
    action_dim: int,
    hidden_sizes: list[int],
    ent_coef,
    target_entropy,
    soft_tau: float,
    gamma: float,
    batch_size: int,
    task_cfg: dict,
    defaults: dict,
    log_dir: str,
    learning_rate: float,
    tb_log_every: int,
    critic_target_update_frequency: int = 1,
    multistep_horizon: int = 5,
    temporal_coef: float = 0.5,
):
    if mode in {"normal", "pomdp"}:
        return SAC_Trainer(
            replay_buffer,
            state_dim=state_dim,
            action_dim=action_dim,
            hidden_sizes=hidden_sizes,
            soft_tau=soft_tau,
            gamma=gamma,
            batch_size=batch_size,
            ent_coef=ent_coef,
            target_entropy=target_entropy,
            learning_rate=learning_rate,
            critic_target_update_frequency=critic_target_update_frequency,
        )

    # ---- informed mode (belief-state trainer) ----
    informed_params = merge_informed_params(task_cfg, defaults)
    input_idxs = task_cfg.get("informed_obs_indices", None)
    if input_idxs is None:
        raise ValueError("Missing 'informed_obs_indices' for informed mode.")

    n_stack = int(task_cfg.get("n_stack", informed_params.get("n_stack", 1)))

    encoder_latent_dim = int(task_cfg.get(
        "encoder_latent_dim",
        informed_params.get("encoder_latent_dim", 16)))
    encoder_hidden_dim = int(informed_params.get("encoder_hidden_dim", 512))
    rep_gradient_steps = int(task_cfg.get(
        "rep_gradient_steps",
        informed_params.get("rep_gradient_steps", 48)))
    rep_batch_size = informed_params.get("rep_batch_size", None)
    rep_lr = float(informed_params.get("rep_lr", 1e-4))
    rep_weight_decay = float(informed_params.get("rep_weight_decay", 0.0))

    return InformedSAC_Trainer(
        replay_buffer=replay_buffer,
        state_dim=state_dim,
        action_dim=action_dim,
        hidden_sizes=hidden_sizes,
        soft_tau=soft_tau,
        gamma=gamma,
        batch_size=batch_size,
        ent_coef=ent_coef,
        target_entropy=target_entropy,
        learning_rate=learning_rate,
        input_idxs=input_idxs,
        n_stack=n_stack,
        encoder_latent_dim=encoder_latent_dim,
        encoder_hidden_dim=encoder_hidden_dim,
        rep_gradient_steps=rep_gradient_steps,
        rep_batch_size=rep_batch_size,
        rep_lr=rep_lr,
        rep_weight_decay=rep_weight_decay,
        multistep_horizon=multistep_horizon,
        temporal_coef=temporal_coef,
        critic_target_update_frequency=critic_target_update_frequency,
        log_dir=log_dir,
        log_every_episodes=tb_log_every,
    )


# ======================== env construction =================================

class ObservationMaskWrapper(stable_baselines3.common.vec_env.VecEnvWrapper):
    """VecEnv wrapper that masks observations to *input_idxs* only.
    Used for the POMDP mode so the agent only sees the informed indices.
    """
    def __init__(self, venv, input_idxs):
        self._idxs = np.asarray(input_idxs, dtype=np.int64)
        low = venv.observation_space.low[self._idxs]
        high = venv.observation_space.high[self._idxs]
        observation_space = old_gym.spaces.Box(low=low, high=high, dtype=np.float32)
        super().__init__(venv, observation_space=observation_space)

    def _mask(self, obs):
        return obs[..., self._idxs]

    def reset(self):
        obs = self.venv.reset()
        return self._mask(obs)

    def step_wait(self):
        obs, rew, done, infos = self.venv.step_wait()
        for i, d in enumerate(done):
            if d and "terminal_observation" in infos[i]:
                infos[i]["terminal_observation"] = infos[i]["terminal_observation"][..., self._idxs]
        return self._mask(obs), rew, done, infos


def make_flow_env_fn(
    distribution_type: str,
    horizon: int,
    second_cylinder_x: float,
    second_cylinder_y: float,
    save_state: bool,
    data_save_path: str,
    seed: int,
    n_env_idx: int,
    include_actions: bool = False,
    dump_vtu: int | bool = False,
):
    """Return a thunk that creates a single flow-control environment."""
    return resume_env(
        horizon=horizon,
        seed=seed,
        data_save_path=data_save_path,
        distribution_type=distribution_type,
        n_env=n_env_idx,
        second_cylinder_x=second_cylinder_x,
        second_cylinder_y=second_cylinder_y,
        save_state=save_state,
        random_start=False,
        include_actions=include_actions,
        dump_vtu=dump_vtu,
    )


# ============================== main loop ==================================

def run_task(task_cfg: dict, defaults: dict, args: argparse.Namespace):
    task_fields = {f.name for f in TaskConfig.__dataclass_fields__.values()}
    task_kwargs = {k: task_cfg[k] for k in task_fields if k in task_cfg}
    for k in task_fields:
        if k not in task_kwargs and k in defaults:
            task_kwargs[k] = defaults[k]
    task = TaskConfig(**task_kwargs)

    seed = task_cfg.get("seed", defaults["seed"])
    set_seed(seed)

    modes = [args.mode] if args.mode != "all" else ["informed", "pomdp", "normal"]

    for mode in modes:
        model_dir = os.path.join(defaults["model_dir"], mode)
        log_dir = os.path.join(defaults["log_dir"], mode)
        os.makedirs(model_dir, exist_ok=True)
        os.makedirs(log_dir, exist_ok=True)

        informed_params = merge_informed_params(task_cfg, defaults)
        n_stack = int(task_cfg.get(
            "n_stack",
            informed_params.get("n_stack", defaults.get("n_stack", 1))))

        n_env = int(task_cfg.get("n_env", defaults["n_env"]))

        # We need to chdir into the flow_env directory so the CFD solver
        # can find its mesh files relative to cwd.
        original_cwd = os.getcwd()
        os.chdir(FLOW_ENV_DIR)

        env_fns = [
            make_flow_env_fn(
                distribution_type=task.distribution_type,
                horizon=task.horizon,
                second_cylinder_x=task.second_cylinder_x,
                second_cylinder_y=task.second_cylinder_y,
                save_state=task.save_state,
                data_save_path=task.data_save_path,
                seed=seed + idx,
                n_env_idx=idx,
                include_actions=task.include_actions,
            )
            for idx in range(n_env)
        ]
        env = SubprocVecEnv(env_fns, start_method="spawn")

        os.chdir(original_cwd)

        env = VecMonitor(env, filename=os.path.join(log_dir, "monitor.csv"))
        use_vecnormalize = task_cfg.get("use_vecnormalize", defaults["use_vecnormalize"])
        vecnormalize_wrapper = None
        if use_vecnormalize:
            gamma_norm = float(task_cfg.get("vecnormalize_gamma",
                                            defaults["vecnormalize_gamma"]))
            env = VecNormalize(env, gamma=gamma_norm, norm_obs=True, norm_reward=False)
            vecnormalize_wrapper = env

        input_idxs = None
        if mode == "pomdp":
            input_idxs = task_cfg.get("informed_obs_indices", None)
            if input_idxs is None:
                raise ValueError("Missing 'informed_obs_indices' for pomdp mode.")
            env = ObservationMaskWrapper(env, input_idxs)

        if mode != "normal" and n_stack > 1:
            env = VecFrameStack(env, n_stack=n_stack)

        action_dim = env.action_space.shape[0]
        action_scale = env.action_space.high[0]  # e.g. 0.1 for flow env
        state_dim = env.observation_space.shape[0]

        # ---- hyperparameters ----
        max_episodes = task_cfg.get("max_episodes", defaults["max_episodes"])
        batch_size = int(task_cfg.get("batch_size", defaults["batch_size"]))
        rep_batch_size = int(task_cfg.get("rep_batch_size",
                             informed_params.get("rep_batch_size", batch_size)))
        update_iterations = int(task_cfg.get("update_iterations",
                                             defaults["update_iterations"]))
        ent_coef = task_cfg.get("ent_coef", defaults["ent_coef"])
        gamma = float(task_cfg.get("gamma", defaults["gamma"]))
        soft_tau = float(task_cfg.get("soft_tau", defaults["soft_tau"]))
        save_interval = int(task_cfg.get("save_interval", defaults["save_interval"]))
        target_entropy = task_cfg.get("target_entropy",
                                      defaults.get("target_entropy", "auto"))
        tb_log_every = int(task_cfg.get("tb_log_every",
                                        defaults.get("tb_log_every", 1)))

        hidden_sizes = parse_hidden_sizes(
            task_cfg.get("hidden_dim", defaults["hidden_dim"]))
        multistep_horizon = int(task_cfg.get(
            "multistep_horizon",
            informed_params.get("multistep_horizon", defaults.get("multistep_horizon", 5)),
        ))
        temporal_coef = float(task_cfg.get(
            "temporal_coef",
            informed_params.get("temporal_coef", defaults.get("temporal_coef", 0.5)),
        ))
        buf_capacity = int(task_cfg.get("replay_buffer_size", defaults["replay_buffer_size"]))
        replay_buffer = LiveEpisodeSequenceReplayBuffer(
            capacity=buf_capacity,
            seq_len=multistep_horizon,
        )

        print(f"[{task.name}:{mode}] "
              f"n_stack={n_stack} state_dim={state_dim} action_dim={action_dim}")

        sac_trainer = build_trainer(
            mode=mode,
            replay_buffer=replay_buffer,
            state_dim=state_dim,
            action_dim=action_dim,
            hidden_sizes=hidden_sizes,
            ent_coef=ent_coef,
            target_entropy=target_entropy,
            soft_tau=soft_tau,
            gamma=gamma,
            batch_size=batch_size,
            task_cfg=task_cfg,
            defaults=defaults,
            log_dir=log_dir,
            tb_log_every=tb_log_every,
            learning_rate=float(task_cfg.get("learning_rate",
                                             defaults.get("learning_rate", 1e-4))),
            critic_target_update_frequency=int(
                task_cfg.get("critic_target_update_frequency",
                             defaults.get("critic_target_update_frequency", 1))),
            multistep_horizon=multistep_horizon,
            temporal_coef=temporal_coef,
        )

        # ---- training loop ----
        episode_counts = np.zeros(n_env, dtype=np.int64)
        episode_returns = np.zeros(n_env, dtype=np.float64)

        max_episodes_per_env = int(np.ceil(max_episodes / n_env))
        horizon = int(task.horizon)

        obs = env.reset()
        frame_idx = 0

        # ── Per-env episode accumulators ──
        ep_states = [[] for _ in range(n_env)]
        ep_actions = [[] for _ in range(n_env)]
        ep_rewards = [[] for _ in range(n_env)]
        ep_dones = [[] for _ in range(n_env)]
        ep_eid = [replay_buffer.begin_episode() for _ in range(n_env)]
        for idx in range(n_env):
            ep_states[idx].append(obs[idx].copy())

        for episode_idx in range(max_episodes_per_env):
            for _ in range(horizon):

                actions = np.array([
                    sac_trainer.policy_net.get_action(
                        obs[idx], deterministic=False,
                    )
                    for idx in range(n_env)
                ])

                # Policy outputs in [-1, 1]; rescale to env action range
                env_actions = actions * action_scale
                next_obs, rewards, dones, infos = env.step(env_actions)

                for idx in range(n_env):
                    true_done = dones[idx] and not infos[idx].get(
                        "TimeLimit.truncated", False)

                    if dones[idx]:
                        real_next_obs = infos[idx].get("terminal_observation",
                                                       next_obs[idx])
                    else:
                        real_next_obs = next_obs[idx]

                    ep_actions[idx].append(actions[idx].copy())
                    ep_rewards[idx].append(rewards[idx])
                    ep_dones[idx].append(float(true_done))

                    episode_returns[idx] += rewards[idx]

                    if dones[idx]:
                        ep_states[idx].append(real_next_obs.copy())

                        replay_buffer.update_episode(
                            ep_eid[idx],
                            states=np.stack(ep_states[idx], axis=0),
                            actions=np.stack(ep_actions[idx], axis=0),
                            rewards=np.array(ep_rewards[idx], dtype=np.float32),
                            dones=np.array(ep_dones[idx], dtype=np.float32),
                        )
                        replay_buffer.finalize_episode(ep_eid[idx])

                        ep_states[idx] = [next_obs[idx].copy()]
                        ep_actions[idx] = []
                        ep_rewards[idx] = []
                        ep_dones[idx] = []
                        ep_eid[idx] = replay_buffer.begin_episode()
                    else:
                        ep_states[idx].append(real_next_obs.copy())

                        replay_buffer.update_episode(
                            ep_eid[idx],
                            states=np.stack(ep_states[idx], axis=0),
                            actions=np.stack(ep_actions[idx], axis=0),
                            rewards=np.array(ep_rewards[idx], dtype=np.float32),
                            dones=np.array(ep_dones[idx], dtype=np.float32),
                        )

                obs = next_obs
                frame_idx += n_env

                if len(replay_buffer) > max(batch_size, rep_batch_size):
                    sac_trainer.update(update_iterations)

                for idx, done in enumerate(dones):
                    if done:
                        episode_counts[idx] += 1
                        episode_returns[idx] = 0.0

            if (episode_idx + 1) % save_interval == 0:
                sac_trainer.save_model(os.path.join(model_dir, "sac"))
                if use_vecnormalize and vecnormalize_wrapper is not None:
                    vecnorm_path = os.path.join(model_dir, "vecnormalize.pkl")
                    vecnormalize_wrapper.save(vecnorm_path)
            if hasattr(sac_trainer, "log_tensorboard"):
                sac_trainer.log_tensorboard(episode_idx + 1)

            print(f"[{task.name}:{mode}] Episode {episode_idx} "
                  f"Buffer {len(replay_buffer)}")

        for idx in range(n_env):
            replay_buffer.finalize_episode(ep_eid[idx])

        env.close()
        if hasattr(sac_trainer, "close"):
            sac_trainer.close()


# ===========================================================================

def main():
    parser = argparse.ArgumentParser(
        description="SAC flow-control training (belief-state, parallel vectorised)")
    parser.add_argument("--config", type=str, default="flow_config.yml",
                        help="Path to YAML config file")
    parser.add_argument("--task", type=str, default=None,
                        help="Run a single task by name")
    parser.add_argument("--mode", type=str, default="informed",
                        choices=["normal", "informed", "pomdp", "all"],
                        help="Training mode")
    args = parser.parse_args()

    defaults, tasks = load_config(args.config)
    selected = [t for t in tasks if args.task is None or t.get("name") == args.task]
    if not selected:
        raise ValueError("No matching tasks found.")
    for task_cfg in selected:
        run_task(task_cfg, defaults, args)


if __name__ == "__main__":
    main()
