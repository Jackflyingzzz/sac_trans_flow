"""
Transfer a trained student encoder from an informed-SAC checkpoint to a new
POMDP-mode SAC agent for the 2D cylinder flow-control environment.

The idea
--------
After training in **informed** mode, the `StudentTeacherEncoder` has learned a
student encoder that maps partial (POMDP) observations to a compact latent
representation.  We want to:

1. Load the saved `sac_policy` checkpoint (which contains the full
   `InformedPolicyNetwork` state-dict, including the shared
   `StudentTeacherEncoder`).
2. Extract **only** the student-side weights (student_adapter, student_trunk).
3. Build a new lightweight POMDP policy that uses the frozen (or fine-tunable)
   student encoder as a fixed feature extractor, followed by a fresh MLP
   policy head and fresh Q-networks that operate on the encoder's latent
   output.
4. Run standard SAC training on the target flow environment in POMDP mode.

Usage
-----
  python transfer_flow.py \\
      --config test/cyl2_y3_pm_transfer/flow_config_transfer.yml \\
      --task cyl2_y3_drag \\
      --source-ckpt test/cyl2_y2_informed_secondrun/model/informed/sac \\
      [--freeze-encoder] [--seed 0]

If ``--freeze-encoder`` is passed the student encoder weights are **not**
updated during RL training on the target task.  Otherwise they are
fine-tuned together with the policy/critic heads.
"""
from __future__ import annotations

import argparse
import copy
import csv
import os
import random
import sys
import time
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import yaml
import gym as old_gym
import stable_baselines3.common.vec_env
from stable_baselines3.common.vec_env import (
    SubprocVecEnv,
    VecMonitor,
    VecNormalize,
    VecFrameStack,
)

# ---------------------------------------------------------------------------
# Path setup – identical to train_flow.py
# ---------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
FLOW_ENV_DIR = os.path.join(SCRIPT_DIR, "flow_env")
sys.path.insert(0, SCRIPT_DIR)
sys.path.insert(0, FLOW_ENV_DIR)
sys.path.insert(0, os.path.join(FLOW_ENV_DIR, "simulation_base"))

from common.buffers import ReplayBuffer
from distribution import SquashedNormal
from simulation_base.env import resume_env

# Import from sac_v2_informed_norm – the version used to train the source
# checkpoint.  This ensures the StudentTeacherEncoder architecture (with
# LayerNorm adapters) matches.
from sac_v2_informed_norm import (
    StudentTeacherEncoder,
    InformedPolicyNetwork,
    InformedSoftQNetwork,
    weight_init,
    device,
)


# ────────────────────────────────────────────────────────────────────────────
# 1.  Utility: extract the student encoder from an informed-mode checkpoint
# ────────────────────────────────────────────────────────────────────────────

def extract_student_encoder(
    policy_ckpt_path: str,
    observation_dim: int,
    input_idxs: list[int],
    n_stack: int,
    encoder_latent_dim: int,
    encoder_hidden_dim: int,
) -> StudentTeacherEncoder:
    """
    Build a fresh ``StudentTeacherEncoder`` with the given architecture,
    then load **only** the student-side weights from a saved
    ``InformedPolicyNetwork`` checkpoint (``sac_policy``).

    Parameters
    ----------
    policy_ckpt_path : str
        Path to the ``sac_policy`` file saved by ``InformedSAC_Trainer.save_model``.
    observation_dim : int
        Full observation dimension (== state_dim used when the model was trained,
        i.e. ``single_obs_dim * n_stack`` if frame-stacking was used).
    input_idxs : list[int]
        The partial-observation indices (same as used for informed training).
    n_stack, encoder_latent_dim, encoder_hidden_dim :
        Must match the values used when the source model was trained.

    Returns
    -------
    encoder : StudentTeacherEncoder
        Encoder with student weights loaded (on ``device``).
    """
    encoder = StudentTeacherEncoder(
        observation_dim=observation_dim,
        input_idxs=input_idxs,
        n_stack=n_stack,
        encoder_latent_dim=encoder_latent_dim,
        encoder_hidden_dim=encoder_hidden_dim,
    ).to(device)

    # The saved state-dict comes from InformedPolicyNetwork which stores the
    # encoder under the key prefix "feature_extractor."
    raw_sd = torch.load(policy_ckpt_path, map_location=device)

    # Filter for student-side keys and strip the "feature_extractor." prefix
    student_prefixes = (
        "feature_extractor.student_adapter.",
        "feature_extractor.student_trunk.",
        "feature_extractor.student_predictor.",
        "feature_extractor.input_idxs",  # registered buffer
    )
    student_sd: OrderedDict[str, torch.Tensor] = OrderedDict()
    for key, val in raw_sd.items():
        for prefix in student_prefixes:
            if key.startswith(prefix):
                new_key = key.replace("feature_extractor.", "", 1)
                student_sd[new_key] = val
                break

    # Load into the encoder (strict=False because teacher keys are missing)
    missing, unexpected = encoder.load_state_dict(student_sd, strict=False)
    # We expect the teacher keys to be missing – that is fine
    teacher_expected = {
        "teacher_adapter.0.weight", "teacher_adapter.0.bias",
        "teacher_adapter.1.weight", "teacher_adapter.1.bias",
        "teacher_trunk.0.weight", "teacher_trunk.0.bias",
        "teacher_trunk.1.weight", "teacher_trunk.1.bias",
    }
    truly_missing = set(missing) - teacher_expected
    if truly_missing:
        print(f"[WARN] Truly missing keys after loading student encoder: {truly_missing}")
    if unexpected:
        print(f"[WARN] Unexpected keys when loading student encoder: {unexpected}")

    print(f"[INFO] Student encoder loaded from {policy_ckpt_path}")
    return encoder


# ────────────────────────────────────────────────────────────────────────────
# 2.  Lightweight POMDP policy & Q-net that reuse the student encoder
# ────────────────────────────────────────────────────────────────────────────

class TransferPolicyNetwork(nn.Module):
    """
    Policy that uses a (possibly frozen) student encoder as feature extractor,
    followed by a fresh MLP head.

    Observation flow:
        full_obs (n_stack * partial_dim) → student encoder → latent → MLP → mean, log_std
    """

    def __init__(
        self,
        encoder: StudentTeacherEncoder,
        num_actions: int,
        hidden_sizes: list[int],
        log_std_min: float = -5.0,
        log_std_max: float = 2.0,
    ):
        super().__init__()
        self.encoder = encoder
        self.log_std_min = log_std_min
        self.log_std_max = log_std_max
        self.num_actions = num_actions

        layers = []
        input_dim = encoder.encoder_latent_dim
        for h in hidden_sizes:
            layers.append(nn.Linear(input_dim, h))
            layers.append(nn.LayerNorm(h))
            layers.append(nn.ReLU())
            input_dim = h
        self.mlp = nn.Sequential(*layers)
        self.mean_linear = nn.Linear(input_dim, num_actions)
        self.log_std_linear = nn.Linear(input_dim, num_actions)

        self.mlp.apply(weight_init)
        weight_init(self.mean_linear)
        weight_init(self.log_std_linear)

    def forward(self, state):
        features = self.encoder.encode_student(state)
        x = self.mlp(features)
        mean = self.mean_linear(x)
        log_std = self.log_std_linear(x)
        log_std = torch.tanh(log_std)
        log_std = self.log_std_min + 0.5 * (self.log_std_max - self.log_std_min) * (log_std + 1)
        return mean, log_std

    def evaluate(self, state):
        mean, log_std = self.forward(state)
        std = log_std.exp()
        dist = SquashedNormal(mean, std)
        action = dist.rsample()
        log_prob = dist.log_prob(action).sum(dim=-1, keepdim=True)
        return action, log_prob, None, mean, log_std

    def get_action(self, state, deterministic):
        state = torch.FloatTensor(state).unsqueeze(0).to(device)
        mean, log_std = self.forward(state)
        std = log_std.exp()
        dist = SquashedNormal(mean, std)
        if deterministic:
            action = dist.mean
        else:
            action = dist.rsample()
        return action.detach().cpu().numpy()[0]

    def sample_action(self):
        return torch.FloatTensor(self.num_actions).uniform_(-1, 1).numpy()


class TransferSoftQNetwork(nn.Module):
    """Q-network that shares the student encoder for state features."""

    def __init__(
        self,
        encoder: StudentTeacherEncoder,
        num_actions: int,
        hidden_sizes: list[int],
    ):
        super().__init__()
        self.encoder = encoder

        layers = []
        input_dim = encoder.encoder_latent_dim + num_actions
        for h in hidden_sizes:
            layers.append(nn.Linear(input_dim, h))
            layers.append(nn.LayerNorm(h))
            layers.append(nn.ReLU())
            input_dim = h
        self.mlp = nn.Sequential(*layers)
        self.out = nn.Linear(input_dim, 1)

        self.mlp.apply(weight_init)
        weight_init(self.out)

    def forward(self, state, action):
        features = self.encoder.encode_student(state)
        x = torch.cat([features, action], dim=1)
        x = self.mlp(x)
        return self.out(x)


# ────────────────────────────────────────────────────────────────────────────
# 3.  Transfer SAC Trainer
# ────────────────────────────────────────────────────────────────────────────

class TransferSAC_Trainer:
    """
    Standard SAC but the policy and critics use a *pre-trained* student
    encoder as the feature backbone.  The encoder can be frozen or
    fine-tuned.
    """

    def __init__(
        self,
        replay_buffer: ReplayBuffer,
        encoder: StudentTeacherEncoder,
        action_dim: int,
        hidden_sizes: list[int],
        freeze_encoder: bool = True,
        ent_coef="auto_0.01",
        target_entropy="auto",
        soft_tau: float = 0.005,
        gamma: float = 0.99,
        batch_size: int = 128,
        learning_rate: float = 1e-4,
        encoder_lr: float | None = None,
        critic_target_update_frequency: int = 1,
    ):
        self.replay_buffer = replay_buffer
        self.critic_target_update_frequency = critic_target_update_frequency
        self._update_step = 0
        self.soft_tau = soft_tau
        self.gamma = gamma
        self.batch_size = batch_size
        self.ent_coef = ent_coef
        self.freeze_encoder = freeze_encoder

        # ---- shared encoder ----
        self.encoder = encoder
        if freeze_encoder:
            for p in self.encoder.parameters():
                p.requires_grad_(False)
            self.encoder.eval()
            print("[INFO] Student encoder is FROZEN.")
        else:
            self.encoder.set_student_trainable(True)
            self.encoder.set_teacher_trainable(False)
            print("[INFO] Student encoder will be FINE-TUNED.")

        # ---- networks ----
        self.policy_net = TransferPolicyNetwork(
            encoder=self.encoder,
            num_actions=action_dim,
            hidden_sizes=hidden_sizes,
        ).to(device)

        self.soft_q_net1 = TransferSoftQNetwork(
            encoder=self.encoder,
            num_actions=action_dim,
            hidden_sizes=hidden_sizes,
        ).to(device)
        self.soft_q_net2 = TransferSoftQNetwork(
            encoder=self.encoder,
            num_actions=action_dim,
            hidden_sizes=hidden_sizes,
        ).to(device)

        self.target_soft_q_net1 = copy.deepcopy(self.soft_q_net1).to(device)
        self.target_soft_q_net2 = copy.deepcopy(self.soft_q_net2).to(device)
        self.target_soft_q_net1.eval()
        self.target_soft_q_net2.eval()
        for p in self.target_soft_q_net1.parameters():
            p.requires_grad_(False)
        for p in self.target_soft_q_net2.parameters():
            p.requires_grad_(False)

        # ---- alpha (entropy coefficient) ----
        self.log_alpha = None
        self.alpha_optimizer = None
        alpha_lr = 1e-4
        if isinstance(ent_coef, str) and ent_coef.startswith("auto"):
            init_value = 1.0
            if "_" in ent_coef:
                init_value = float(ent_coef.split("_")[1])
                assert init_value > 0.0
            self.log_alpha = torch.log(
                torch.ones(1, device=device) * init_value
            ).requires_grad_(True)
            self.alpha_optimizer = optim.Adam([self.log_alpha], lr=alpha_lr)

        if target_entropy == "auto":
            self.target_entropy = -float(action_dim)
        else:
            self.target_entropy = target_entropy

        # ---- optimizers ----
        critic_params = [
            p for n, p in self.soft_q_net1.named_parameters()
            if not n.startswith("encoder.") and p.requires_grad
        ] + [
            p for n, p in self.soft_q_net2.named_parameters()
            if not n.startswith("encoder.") and p.requires_grad
        ]
        self.soft_q_optimizer = optim.Adam(critic_params, lr=learning_rate)

        policy_params = [
            p for n, p in self.policy_net.named_parameters()
            if not n.startswith("encoder.") and p.requires_grad
        ]
        self.policy_optimizer = optim.Adam(policy_params, lr=learning_rate)

        # Encoder optimizer (only if fine-tuning)
        self.encoder_optimizer = None
        if not freeze_encoder:
            enc_lr = encoder_lr if encoder_lr is not None else learning_rate
            encoder_params = [p for p in self.encoder.parameters() if p.requires_grad]
            if encoder_params:
                self.encoder_optimizer = optim.Adam(encoder_params, lr=enc_lr)

        print("Transfer Policy Network:", self.policy_net)
        print("Transfer Q Network:", self.soft_q_net1)

    # ------------------------------------------------------------------ #
    def update(self, update_iterations: int = 1):
        for _ in range(update_iterations):
            state, action, reward, next_state, done = self.replay_buffer.sample(
                self.batch_size
            )
            state = torch.FloatTensor(state).to(device)
            next_state = torch.FloatTensor(next_state).to(device)
            action = torch.FloatTensor(action).to(device)
            reward = torch.FloatTensor(reward).unsqueeze(1).to(device)
            done = torch.FloatTensor(np.float32(done)).unsqueeze(1).to(device)

            if self.log_alpha is not None:
                self.alpha = torch.exp(self.log_alpha.detach())
            else:
                self.alpha = torch.tensor(
                    float(self.ent_coef), dtype=torch.float32, device=device
                )

            # ---- critic ----
            with torch.no_grad():
                new_next_action, next_log_prob, _, _, _ = self.policy_net.evaluate(
                    next_state
                )
                target_q_min = torch.min(
                    self.target_soft_q_net1(next_state, new_next_action),
                    self.target_soft_q_net2(next_state, new_next_action),
                )
                target_q_min = target_q_min - self.alpha * next_log_prob
                target_q_value = reward + (1 - done) * self.gamma * target_q_min

            predicted_q1 = self.soft_q_net1(state, action)
            predicted_q2 = self.soft_q_net2(state, action)
            critic_loss = F.mse_loss(predicted_q1, target_q_value) + F.mse_loss(
                predicted_q2, target_q_value
            )

            self.soft_q_optimizer.zero_grad(set_to_none=True)
            if self.encoder_optimizer is not None:
                self.encoder_optimizer.zero_grad(set_to_none=True)
            critic_loss.backward()
            self.soft_q_optimizer.step()
            if self.encoder_optimizer is not None:
                self.encoder_optimizer.step()

            # ---- actor ----
            new_action, log_prob, _, _, _ = self.policy_net.evaluate(state)
            predicted_new_q = torch.min(
                self.soft_q_net1(state, new_action),
                self.soft_q_net2(state, new_action),
            )
            policy_loss = (self.alpha.detach() * log_prob - predicted_new_q).mean()

            self.policy_optimizer.zero_grad()
            policy_loss.backward()
            self.policy_optimizer.step()

            # ---- alpha ----
            if self.log_alpha is not None:
                self.alpha_optimizer.zero_grad()
                alpha_loss = (
                    self.log_alpha.exp()
                    * (-log_prob - self.target_entropy).detach()
                ).mean()
                alpha_loss.backward()
                self.alpha_optimizer.step()

            # ---- target soft update ----
            self._update_step += 1
            if self._update_step % self.critic_target_update_frequency == 0:
                with torch.no_grad():
                    for p, tp in zip(
                        self.soft_q_net1.parameters(),
                        self.target_soft_q_net1.parameters(),
                    ):
                        tp.mul_(1 - self.soft_tau).add_(p, alpha=self.soft_tau)
                    for p, tp in zip(
                        self.soft_q_net2.parameters(),
                        self.target_soft_q_net2.parameters(),
                    ):
                        tp.mul_(1 - self.soft_tau).add_(p, alpha=self.soft_tau)

    # ------------------------------------------------------------------ #
    def save_model(self, path):
        torch.save(self.soft_q_net1.state_dict(), path + "_q1")
        torch.save(self.soft_q_net2.state_dict(), path + "_q2")
        torch.save(self.policy_net.state_dict(), path + "_policy")

    def load_model(self, path):
        self.soft_q_net1.load_state_dict(torch.load(path + "_q1"))
        self.soft_q_net2.load_state_dict(torch.load(path + "_q2"))
        self.policy_net.load_state_dict(torch.load(path + "_policy"))
        self.soft_q_net1.eval()
        self.soft_q_net2.eval()
        self.policy_net.eval()


# ────────────────────────────────────────────────────────────────────────────
# 4.  Config helpers (reuse from train_flow.py)
# ────────────────────────────────────────────────────────────────────────────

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
    "informed_params": {
        "encoder_latent_dim": 32,
        "encoder_hidden_dim": 512,
        "rep_gradient_steps": 48,
        "n_stack": 1,
        "rep_lr": 1e-4,
        "rep_weight_decay": 0.0,
        "rep_batch_size": 128,
    },
}


@dataclass
class TaskConfig:
    name: str
    distribution_type: str = "cyl2_body72_wake128"
    horizon: int = 5
    second_cylinder_x: float = 0.0
    second_cylinder_y: float = 3.0
    save_state: bool = False
    data_save_path: str = "data"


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


def find_task_cfg(tasks: list[dict], name: str) -> dict:
    for t in tasks:
        if t.get("name") == name:
            return t
    raise ValueError(f"Task '{name}' not found in config.")


# ────────────────────────────────────────────────────────────────────────────
# 5.  ObservationMaskWrapper (same as train_flow.py)
# ────────────────────────────────────────────────────────────────────────────

class ObservationMaskWrapper(stable_baselines3.common.vec_env.VecEnvWrapper):
    """VecEnv wrapper that masks observations to *input_idxs* only."""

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


# ────────────────────────────────────────────────────────────────────────────
# 6.  Flow env builder
# ────────────────────────────────────────────────────────────────────────────

def make_flow_env_fn(
    distribution_type: str,
    horizon: int,
    second_cylinder_x: float,
    second_cylinder_y: float,
    save_state: bool,
    data_save_path: str,
    seed: int,
    n_env_idx: int,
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
    )


# ────────────────────────────────────────────────────────────────────────────
# 7.  Main transfer routine
# ────────────────────────────────────────────────────────────────────────────

def run_transfer(
    task_cfg: dict,
    defaults: dict,
    source_ckpt_prefix: str,
    freeze_encoder: bool,
    seed: int,
):
    """
    1. Extract student encoder from the source informed checkpoint.
    2. Build a POMDP environment for the target task.
    3. Train a fresh SAC policy that uses the transferred student encoder.
    """
    set_seed(seed)

    # ── source / encoder config (from the config file) ──
    informed_params = merge_informed_params(task_cfg, defaults)
    n_stack = int(task_cfg.get("n_stack", informed_params.get("n_stack",
                  defaults.get("n_stack", 1))))
    encoder_latent_dim = int(task_cfg.get("encoder_latent_dim",
                             informed_params.get("encoder_latent_dim", 32)))
    encoder_hidden_dim = int(informed_params.get("encoder_hidden_dim", 512))
    input_idxs = task_cfg.get("informed_obs_indices", None)
    if input_idxs is None:
        raise ValueError("Task needs 'informed_obs_indices' for transfer/POMDP mode.")

    # ── parse task-level env fields ──
    task_fields = {f.name for f in TaskConfig.__dataclass_fields__.values()}
    task_kwargs = {k: task_cfg[k] for k in task_fields if k in task_cfg}
    for k in task_fields:
        if k not in task_kwargs and k in defaults:
            task_kwargs[k] = defaults[k]
    task = TaskConfig(**task_kwargs)

    original_cwd = os.getcwd()

    # ── We need the full obs dim (before masking) to build the encoder.
    #    Rather than spinning up a full CFD env (which is expensive and can
    #    hit FEniCS JIT race conditions), we compute it from the config.
    #    For cyl2_body72_wake128 with include_actions=True:
    #      body probes: 72, wake probes: 128, actions: 4  →  204
    #    If you add new distribution types, update this mapping.
    OBS_DIM_MAP = {
        "cyl2_body72_wake128": 204,  # 72 body + 128 wake + 4 actions
        "cyl2_body72": 76,           # 72 body + 4 actions
        "cyl1_body36_wake64": 102,   # 36 body + 64 wake + 2 actions
        "cyl1_body36": 38,           # 36 body + 2 actions
    }
    single_obs_dim = OBS_DIM_MAP.get(task.distribution_type, None)
    if single_obs_dim is None:
        # Fallback: spin up a temp env to discover obs dim
        print(f"[WARN] Unknown distribution_type '{task.distribution_type}', "
              f"creating temp env to discover obs_dim...")
        original_cwd = os.getcwd()
        os.chdir(FLOW_ENV_DIR)
        tmp_fn = make_flow_env_fn(
            distribution_type=task.distribution_type,
            horizon=task.horizon,
            second_cylinder_x=task.second_cylinder_x,
            second_cylinder_y=task.second_cylinder_y,
            save_state=False,
            data_save_path=task.data_save_path,
            seed=seed,
            n_env_idx=999,
        )
        tmp_env = tmp_fn()
        single_obs_dim = tmp_env.observation_space.shape[0]
        tmp_env.close()
        del tmp_env
        os.chdir(original_cwd)

    full_obs_dim = single_obs_dim * n_stack
    print(f"[INFO] single_obs_dim={single_obs_dim}, n_stack={n_stack}, "
          f"full_obs_dim={full_obs_dim}")

    # ── extract student encoder ──
    policy_ckpt = source_ckpt_prefix + "_policy"
    if not os.path.isfile(policy_ckpt):
        raise FileNotFoundError(
            f"Source checkpoint not found: {policy_ckpt}\n"
            "Train the source task in 'informed' mode first."
        )

    encoder = extract_student_encoder(
        policy_ckpt_path=policy_ckpt,
        observation_dim=full_obs_dim,
        input_idxs=input_idxs,
        n_stack=n_stack,
        encoder_latent_dim=encoder_latent_dim,
        encoder_hidden_dim=encoder_hidden_dim,
    )

    # ── build vectorised env (POMDP) ──
    n_env = int(task_cfg.get("n_env", defaults["n_env"]))

    mode_label = "transfer_frozen" if freeze_encoder else "transfer_finetune"
    model_dir = os.path.join(defaults["model_dir"], mode_label)
    log_dir = os.path.join(defaults["log_dir"], mode_label)
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    os.chdir(FLOW_ENV_DIR)

    # ── FEniCS JIT warm-up ──
    # FEniCS JIT-compiles finite-element forms on first use and caches them
    # via dijitso.  When many subprocesses spawn simultaneously they can
    # race on the cache, corrupting intermediate files and causing
    # "Singular matrix" errors in FIAT.  We avoid this by creating ONE
    # environment first (which triggers the JIT compile and populates the
    # cache), then spawning the remaining environments in parallel.
    print(f"[INFO] Warming up FEniCS JIT cache with env 0 ...")
    warmup_fn = make_flow_env_fn(
        distribution_type=task.distribution_type,
        horizon=task.horizon,
        second_cylinder_x=task.second_cylinder_x,
        second_cylinder_y=task.second_cylinder_y,
        save_state=False,
        data_save_path=task.data_save_path,
        seed=seed,
        n_env_idx=0,
    )
    warmup_env = warmup_fn()
    warmup_env.close()
    del warmup_env
    print("[INFO] FEniCS JIT warm-up done.")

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
        )
        for idx in range(n_env)
    ]
    env = SubprocVecEnv(env_fns, start_method="spawn")
    os.chdir(original_cwd)

    env = VecMonitor(env, filename=os.path.join(log_dir, "monitor.csv"))

    use_vecnormalize = task_cfg.get("use_vecnormalize", defaults["use_vecnormalize"])
    vecnormalize_wrapper = None
    if use_vecnormalize:
        # Check if the source model directory contains a vecnormalize.pkl
        # so we can reuse the running statistics (mean/var) from training.
        source_model_dir = os.path.dirname(source_ckpt_prefix)
        source_vecnorm_path = os.path.join(source_model_dir, "vecnormalize.pkl")

        if os.path.isfile(source_vecnorm_path):
            print(f"[INFO] Loading VecNormalize from source: {source_vecnorm_path}")
            env = VecNormalize.load(source_vecnorm_path, env)
            # Keep updating running stats during transfer training
            env.training = True
            env.norm_obs = True
            env.norm_reward = False
        else:
            print("[INFO] No source vecnormalize.pkl found, creating fresh VecNormalize.")
            gamma_norm = float(task_cfg.get("vecnormalize_gamma",
                                            defaults["vecnormalize_gamma"]))
            env = VecNormalize(env, gamma=gamma_norm, norm_obs=True, norm_reward=False)
        vecnormalize_wrapper = env

    # NOTE: We do NOT apply ObservationMaskWrapper here.
    # The student encoder handles POMDP masking internally via input_idxs
    # in its encode_student() method. Masking here would double-mask and
    # break the encoder's reshape/indexing logic.

    # Frame-stack
    if n_stack > 1:
        env = VecFrameStack(env, n_stack=n_stack)

    action_dim = env.action_space.shape[0]
    action_scale = env.action_space.high[0]
    state_dim = env.observation_space.shape[0]

    print(f"\n{'='*60}")
    print(f"Transfer → {task.name}")
    print(f"  Source checkpoint: {source_ckpt_prefix}")
    print(f"  Mode: {mode_label}")
    print(f"  Env state_dim (POMDP, stacked): {state_dim}")
    print(f"  Env action_dim: {action_dim}")
    print(f"  action_scale: {action_scale}")
    print(f"  Encoder latent_dim: {encoder_latent_dim}")
    print(f"  n_stack: {n_stack}")
    print(f"{'='*60}\n")

    # ── hyperparameters ──
    max_episodes = int(task_cfg.get("max_episodes", defaults["max_episodes"]))
    batch_size = int(task_cfg.get("batch_size", defaults["batch_size"]))
    update_iterations = int(task_cfg.get("update_iterations",
                                         defaults["update_iterations"]))
    gamma = float(task_cfg.get("gamma", defaults["gamma"]))
    soft_tau = float(task_cfg.get("soft_tau", defaults["soft_tau"]))
    save_interval = int(task_cfg.get("save_interval", defaults["save_interval"]))
    ent_coef = task_cfg.get("ent_coef", defaults["ent_coef"])
    target_entropy = task_cfg.get("target_entropy",
                                  defaults.get("target_entropy", "auto"))
    learning_rate = float(task_cfg.get("learning_rate",
                                       defaults.get("learning_rate", 1e-4)))
    critic_target_update_frequency = int(
        task_cfg.get("critic_target_update_frequency",
                     defaults.get("critic_target_update_frequency", 1)))
    hidden_sizes = parse_hidden_sizes(
        task_cfg.get("hidden_dim", defaults["hidden_dim"]))
    tb_log_every = int(task_cfg.get("tb_log_every",
                                     defaults.get("tb_log_every", 1)))
    horizon = int(task.horizon)

    replay_buffer = ReplayBuffer(
        int(task_cfg.get("replay_buffer_size", defaults["replay_buffer_size"])))

    trainer = TransferSAC_Trainer(
        replay_buffer=replay_buffer,
        encoder=encoder,
        action_dim=action_dim,
        hidden_sizes=hidden_sizes,
        freeze_encoder=freeze_encoder,
        ent_coef=ent_coef,
        target_entropy=target_entropy,
        soft_tau=soft_tau,
        gamma=gamma,
        batch_size=batch_size,
        learning_rate=learning_rate,
        critic_target_update_frequency=critic_target_update_frequency,
    )

    # ── episode-return CSV logging ──
    returns_dir = os.path.join(log_dir, "returns")
    os.makedirs(returns_dir, exist_ok=True)
    returns_csv_path = os.path.join(returns_dir, "episode_returns.csv")
    csv_file = open(returns_csv_path, "w", newline="")
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow([
        "global_episode", "env_idx", "episode_return",
        "episode_length", "total_frames", "wall_time",
    ])
    print(f"[INFO] Episode returns → {returns_csv_path}")

    # ── training loop (mirrors train_flow.py) ──
    episode_counts = np.zeros(n_env, dtype=np.int64)
    episode_returns = np.zeros(n_env, dtype=np.float64)
    episode_lengths = np.zeros(n_env, dtype=np.int64)
    global_episode = 0
    max_episodes_per_env = int(np.ceil(max_episodes / n_env))
    t_start = time.time()

    obs = env.reset()
    frame_idx = 0

    for episode_idx in range(max_episodes_per_env):
        for _ in range(horizon):
            actions = np.array([
                trainer.policy_net.get_action(obs[idx], deterministic=False)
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

                replay_buffer.push(obs[idx], actions[idx], rewards[idx],
                                   real_next_obs, true_done)
                episode_returns[idx] += rewards[idx]
                episode_lengths[idx] += 1

            obs = next_obs
            frame_idx += n_env

            if len(replay_buffer) > batch_size:
                trainer.update(update_iterations)

            for idx, done_flag in enumerate(dones):
                if done_flag:
                    global_episode += 1
                    csv_writer.writerow([
                        global_episode,
                        idx,
                        f"{episode_returns[idx]:.4f}",
                        int(episode_lengths[idx]),
                        frame_idx,
                        f"{time.time() - t_start:.1f}",
                    ])
                    episode_counts[idx] += 1
                    episode_returns[idx] = 0.0
                    episode_lengths[idx] = 0

        # ---- periodic logging / saving ----
        if (episode_idx + 1) % save_interval == 0:
            trainer.save_model(os.path.join(model_dir, "sac"))
            if use_vecnormalize and vecnormalize_wrapper is not None:
                vecnorm_path = os.path.join(model_dir, "vecnormalize.pkl")
                vecnormalize_wrapper.save(vecnorm_path)

        print(f"[{task.name}:{mode_label}] Episode {episode_idx} "
              f"Buffer {len(replay_buffer)}")

    csv_file.flush()
    csv_file.close()
    env.close()
    trainer.save_model(os.path.join(model_dir, "sac_final"))
    if use_vecnormalize and vecnormalize_wrapper is not None:
        vecnormalize_wrapper.save(os.path.join(model_dir, "vecnormalize.pkl"))
    print(f"[DONE] {task.name}:{mode_label}")
    print(f"[INFO] Returns CSV saved to: {returns_csv_path}")


# ────────────────────────────────────────────────────────────────────────────
# 8.  CLI
# ────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Transfer a trained student encoder to POMDP-mode SAC "
                    "on a flow-control task."
    )
    parser.add_argument(
        "--config", type=str, required=True,
        help="Path to the YAML config file (same format as train_flow.py).",
    )
    parser.add_argument(
        "--task", type=str, required=True,
        help="Name of the target task to train in POMDP mode "
             "(e.g. 'cyl2_y3_drag').",
    )
    parser.add_argument(
        "--source-ckpt", type=str, required=True,
        help="Path prefix to the source informed checkpoint, e.g. "
             "'path/to/model/informed/sac' (the script appends _policy, _q1, etc.).",
    )
    parser.add_argument(
        "--freeze-encoder", action="store_true", default=False,
        help="If set, the student encoder weights are frozen during training.",
    )
    parser.add_argument(
        "--seed", type=int, default=0,
    )
    args = parser.parse_args()

    defaults, tasks = load_config(args.config)
    task_cfg = find_task_cfg(tasks, args.task)

    # Make source-ckpt an absolute path
    source_ckpt = args.source_ckpt
    if not os.path.isabs(source_ckpt):
        source_ckpt = os.path.join(os.getcwd(), source_ckpt)

    run_transfer(
        task_cfg=task_cfg,
        defaults=defaults,
        source_ckpt_prefix=source_ckpt,
        freeze_encoder=args.freeze_encoder,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
