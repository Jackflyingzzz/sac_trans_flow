from __future__ import annotations

import argparse
import os
import random
from dataclasses import dataclass

import numpy as np
import yaml
import torch
import gymnasium as gym
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor, VecNormalize, VecFrameStack


from common.buffers import LiveEpisodeSequenceReplayBuffer
from env_dmc.dmcontrol import DMControlWrapper, ObservationMaskWrapper
from sac_v2_informed_reward_nextstate_nonlinear_v2_multistep import InformedSAC_Trainer


DEFAULTS = {
    "max_episodes": 1000,
    "max_steps": 1000,
    "batch_size": 256,
    "hidden_dim": 256,
    "update_iterations": 1,
    "replay_buffer_size": 1_000_000,
    "explore_steps": 0,
    "auto_entropy": True,
    "ent_coef": "auto_0.01",
    "target_entropy": "auto",
    "gamma": 0.99,
    "soft_tau": 0.005,
    "save_interval": 50,
    "seed": 0,
    "model_dir": "./model/dmc_benchmark",
    "log_dir": "./log/dmc_benchmark",
    "tb_log_every": 10,
    "use_vecnormalize": False,
    "vecnormalize_gamma": 0.99,
    "n_env": 4,
    "soft_tau": 0.005,
    "gamma": 0.99,
    "batch_size": 128,
    "critic_target_update_frequency": 2,
}


@dataclass
class TaskConfig:
    name: str
    domain: str
    task: str
    frame_skip: int = 1
    action_repeat: int | None = None
    time_limit: int | None = None


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(path: str) -> tuple[dict, list[dict]]:
    with open(path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    defaults = DEFAULTS | (config.get("defaults") or {})
    tasks = config.get("tasks") or []
    if not tasks:
        raise ValueError("No tasks found in config.")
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
    critic_target_update_frequency: int = 2,
    use_prev_action: bool = False,
    raw_action_dim: int = 0,
    multistep_horizon: int = 5,
    temporal_coef: float = 0.5,
):
    informed_params = merge_informed_params(task_cfg, defaults)
    input_idxs = task_cfg.get("informed_obs_indices", None)
    if input_idxs is None:
        raise ValueError("Missing 'informed_obs_indices' for informed mode.")

    n_stack = int(task_cfg.get("n_stack", informed_params.get("n_stack", 1)))

    # Previous action is passed separately to the student encoder,
    # not embedded in the observation.
    prev_action_dim = raw_action_dim if use_prev_action else 0

    #encoder_latent_dim = int(informed_params.get("encoder_latent_dim", 16))
    encoder_latent_dim = int(task_cfg.get("encoder_latent_dim", 32))
    encoder_hidden_dim = int(informed_params.get("encoder_hidden_dim", 256))
    rep_gradient_steps = int(task_cfg.get("rep_gradient_steps", 48))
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
        prev_action_dim=prev_action_dim,
        log_dir=log_dir,
        log_every_episodes=tb_log_every,
    )

def make_env_fn(
    domain: str,
    task: str,
    action_repeat: int = 2,
    time_limit: int | None = None,
    seed: int = 0,
    input_idxs: list[int] | None = None,
):
    def _init():
        env = DMControlWrapper(
            domain=domain,
            task=task,
            action_repeat=action_repeat,
            time_limit=time_limit,
            seed=seed,
        )
        if input_idxs is not None:
            env = ObservationMaskWrapper(env, input_idxs)
        return env

    return _init


def run_task(task_cfg: dict, defaults: dict, args: argparse.Namespace):
    task_fields = {field.name for field in TaskConfig.__dataclass_fields__.values()}
    task_kwargs = {key: task_cfg[key] for key in task_fields if key in task_cfg}
    task = TaskConfig(**task_kwargs)
    seed = task_cfg.get("seed", defaults["seed"])
    set_seed(seed)

    #modes = [args.mode] if args.mode != "all" else ["pomdp", "informed", "normal"]
    modes = ["informed"]

    for mode in modes:
        model_dir = os.path.join(defaults["model_dir"], task.name, mode)
        log_dir = os.path.join(defaults["log_dir"], task.name, mode)
        os.makedirs(model_dir, exist_ok=True)
        os.makedirs(log_dir, exist_ok=True)

        informed_params = merge_informed_params(task_cfg, defaults)
        n_stack = int(task_cfg.get("n_stack", informed_params.get("n_stack", 1)))

        n_env = int(task_cfg.get("n_env", defaults["n_env"]))
        input_idxs = None
        if mode == "pomdp":
            input_idxs = task_cfg.get("informed_obs_indices", None)
            if input_idxs is None:
                raise ValueError("Missing 'informed_obs_indices' for pomdp mode.")

        if "action_repeat" not in task_cfg:
            raise ValueError(f"Missing 'action_repeat' for task: {task.name}")
        action_repeat = int(task_cfg["action_repeat"])

        env_fns = [
            make_env_fn(
                domain=task.domain,
                task=task.task,
                action_repeat=action_repeat,
                time_limit=task.time_limit,
                seed=seed + idx,
                input_idxs=input_idxs,
            )
            for idx in range(n_env)
        ]
        env = SubprocVecEnv(env_fns, start_method="spawn")

        env = VecMonitor(env, filename=os.path.join(log_dir, "monitor.csv"))
        if task_cfg.get("use_vecnormalize", defaults["use_vecnormalize"]):
            gamma_norm = float(task_cfg.get("vecnormalize_gamma", defaults["vecnormalize_gamma"]))
            env = VecNormalize(env, gamma=gamma_norm, norm_obs=True, norm_reward=False)
        use_prev_action = mode == "informed" and task_cfg.get(
            "augment_prev_actions", informed_params.get("augment_prev_actions", True)
        )
        raw_action_dim = env.action_space.shape[0]
        if mode != "normal" and n_stack > 1:
            env = VecFrameStack(env, n_stack=n_stack)

        action_dim = raw_action_dim
        state_dim = env.observation_space.shape[0]

        max_steps = task.time_limit or task_cfg.get("max_steps", defaults["max_steps"])
        max_episodes = task_cfg.get("max_episodes", defaults["max_episodes"])
        batch_size = int(task_cfg.get("batch_size", defaults["batch_size"]))
        rep_batch_size = int(task_cfg.get("rep_batch_size", informed_params.get("rep_batch_size", batch_size)))
        update_iterations = int(task_cfg.get("update_iterations", defaults["update_iterations"]))
        ent_coef = task_cfg.get("ent_coef", defaults["ent_coef"])
        gamma = float(task_cfg.get("gamma", defaults["gamma"]))
        soft_tau = float(task_cfg.get("soft_tau", defaults["soft_tau"]))
        save_interval = int(task_cfg.get("save_interval", defaults["save_interval"]))
        target_entropy = task_cfg.get("target_entropy", defaults.get("target_entropy", "auto"))
        tb_log_every = int(task_cfg.get("tb_log_every", defaults.get("tb_log_every", 10)))

        episode_counts = np.zeros(n_env, dtype=np.int64)
        episode_returns = np.zeros(n_env, dtype=np.float32)

        hidden_sizes = parse_hidden_sizes(task_cfg.get("hidden_dim", defaults["hidden_dim"]))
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
            learning_rate=float(task_cfg.get("learning_rate", defaults.get("learning_rate", 1e-4))),
            critic_target_update_frequency=int(task_cfg.get("critic_target_update_frequency", defaults.get("critic_target_update_frequency", 2))),
            use_prev_action=use_prev_action,
            raw_action_dim=raw_action_dim,
            multistep_horizon=multistep_horizon,
            temporal_coef=temporal_coef,
        )

        max_episodes = np.ceil(max_episodes / n_env)
        obs = env.reset()
        frame_idx = 0
        # Track previous action per env for the student encoder
        prev_actions = np.zeros((n_env, raw_action_dim), dtype=np.float32)

        # ── Per-env episode accumulators ──
        ep_states = [[] for _ in range(n_env)]      # collect obs (will add terminal obs at end)
        ep_actions = [[] for _ in range(n_env)]
        ep_rewards = [[] for _ in range(n_env)]
        ep_dones = [[] for _ in range(n_env)]
        ep_prev_actions = [[] for _ in range(n_env)]
        # Live episode IDs for each env
        ep_eid = [replay_buffer.begin_episode() for _ in range(n_env)]
        # Seed each episode accumulator with the first observation
        for idx in range(n_env):
            ep_states[idx].append(obs[idx].copy())

        for episode_idx in range(int(max_episodes)):
            for _ in range(int(max_steps/action_repeat)):
                
                actions = np.array([
                    sac_trainer.policy_net.get_action(
                        obs[idx], deterministic=False,
                        prev_action=prev_actions[idx] if use_prev_action else None,
                    )
                    for idx in range(n_env)
                ])

                next_obs, rewards, dones, infos = env.step(actions)

                for idx in range(n_env):
                    true_done = dones[idx] and not infos[idx].get("TimeLimit.truncated", False)

                    # SubprocVecEnv auto-resets on done, so next_obs[idx] is the
                    # *new* episode's first obs.  The real terminal observation is
                    # stashed in infos by the vec-env wrapper.
                    if dones[idx]:
                        real_next_obs = infos[idx].get("terminal_observation", next_obs[idx])
                    else:
                        real_next_obs = next_obs[idx]

                    # Accumulate step into per-env episode buffers
                    ep_actions[idx].append(actions[idx].copy())
                    ep_rewards[idx].append(rewards[idx])
                    ep_dones[idx].append(float(true_done))
                    ep_prev_actions[idx].append(
                        prev_actions[idx].copy() if use_prev_action
                        else np.zeros(raw_action_dim, dtype=np.float32)
                    )

                    episode_returns[idx] += rewards[idx]

                    if dones[idx]:
                        # Finalize episode: append terminal obs as the last state
                        ep_states[idx].append(real_next_obs.copy())

                        # Final update + finalize the live episode
                        replay_buffer.update_episode(
                            ep_eid[idx],
                            states=np.stack(ep_states[idx], axis=0),
                            actions=np.stack(ep_actions[idx], axis=0),
                            rewards=np.array(ep_rewards[idx], dtype=np.float32),
                            dones=np.array(ep_dones[idx], dtype=np.float32),
                            prev_actions=np.stack(ep_prev_actions[idx], axis=0),
                        )
                        replay_buffer.finalize_episode(ep_eid[idx])

                        # Reset episode accumulators for this env
                        # next_obs[idx] is the auto-reset first obs of new episode
                        ep_states[idx] = [next_obs[idx].copy()]
                        ep_actions[idx] = []
                        ep_rewards[idx] = []
                        ep_dones[idx] = []
                        ep_prev_actions[idx] = []
                        ep_eid[idx] = replay_buffer.begin_episode()
                    else:
                        # Not done: add next_obs as the next state in the sequence
                        ep_states[idx].append(real_next_obs.copy())

                        # Update the live episode in-place so it's immediately sampleable
                        replay_buffer.update_episode(
                            ep_eid[idx],
                            states=np.stack(ep_states[idx], axis=0),
                            actions=np.stack(ep_actions[idx], axis=0),
                            rewards=np.array(ep_rewards[idx], dtype=np.float32),
                            dones=np.array(ep_dones[idx], dtype=np.float32),
                            prev_actions=np.stack(ep_prev_actions[idx], axis=0),
                        )

                # Update prev_actions for next step
                prev_actions[:] = actions
                # Reset prev_actions for envs that are done (new episode)
                for idx, done in enumerate(dones):
                    if done:
                        prev_actions[idx] = 0.0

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
            if hasattr(sac_trainer, "log_tensorboard"):
                sac_trainer.log_tensorboard(episode_idx + 1)
            print(f"[{task.name}:{mode}] Episode {episode_idx} Buffer {len(replay_buffer)}")

        # Finalize any in-progress live episodes
        # (data is already in the buffer via update_episode; just mark complete)
        for idx in range(n_env):
            replay_buffer.finalize_episode(ep_eid[idx])

        env.close()
        if hasattr(sac_trainer, "close"):
            sac_trainer.close()


def main():
    parser = argparse.ArgumentParser(description="SAC DMC benchmark runner (parallel)")
    parser.add_argument("--config", type=str, default="dmc_benchmark_config.yml")
    parser.add_argument("--task", type=str, default=None, help="Run a single task by name")
    parser.add_argument("--mode", type=str, default="normal", choices=["normal", "informed", "pomdp", "all"])
    args = parser.parse_args()

    defaults, tasks = load_config(args.config)
    selected = [t for t in tasks if args.task is None or t.get("name") == args.task]
    if not selected:
        raise ValueError("No matching tasks found.")
    for task_cfg in selected:
        run_task(task_cfg, defaults, args)


if __name__ == "__main__":
    main()
