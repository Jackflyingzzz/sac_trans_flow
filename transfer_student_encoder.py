"""
Transfer a trained student encoder from one informed-SAC checkpoint to a new
POMDP-mode SAC agent for a different (or the same) environment.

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
4. Run standard SAC training on the target environment(s) in POMDP mode.

Usage
-----
  python transfer_student_encoder.py --config dmc_benchmark_config.yml \
      --source-task humanoid_walk --target-tasks humanoid_run humanoid_stand \
      [--freeze-encoder] [--seed 0]

If ``--freeze-encoder`` is passed the student encoder weights are **not**
updated during RL training on the target tasks.  Otherwise they are
fine-tuned together with the policy/critic heads.
"""
from __future__ import annotations

import argparse
import copy
import csv
import os
import random
import time
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import yaml
import gymnasium as gym
from stable_baselines3.common.vec_env import (
    SubprocVecEnv,
    VecMonitor,
    VecNormalize,
    VecFrameStack,
)

from common.buffers import ReplayBuffer
from distribution import SquashedNormal
from env_dmc.dmcontrol import DMControlWrapper, ObservationMaskWrapper
from sac_v2_informed import (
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
    teacher_expected = {"teacher_adapter.weight", "teacher_adapter.bias",
                        "teacher_trunk.0.weight", "teacher_trunk.0.bias",
                        "teacher_trunk.1.weight", "teacher_trunk.1.bias",
                        # the nn.ReLU at index 0, nn.Linear at index 1
                        }
    truly_missing = set(missing) - teacher_expected
    # Be lenient – just warn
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
        critic_target_update_frequency: int = 2,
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
            # Only student-side weights are trainable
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
        # Targets should always be in eval mode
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
        # Critic optimizer: Q-net MLP heads + (optionally) encoder
        critic_params = [
            p for n, p in self.soft_q_net1.named_parameters()
            if not n.startswith("encoder.") and p.requires_grad
        ] + [
            p for n, p in self.soft_q_net2.named_parameters()
            if not n.startswith("encoder.") and p.requires_grad
        ]
        self.soft_q_optimizer = optim.Adam(critic_params, lr=learning_rate)

        # Policy optimizer: policy MLP head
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
# 4.  Config helpers (reuse from train_parallel)
# ────────────────────────────────────────────────────────────────────────────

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
    "critic_target_update_frequency": 2,
    "informed_params": {
        "encoder_latent_dim": 32,
        "encoder_hidden_dim": 512,
        "rep_gradient_steps": 10,
        "n_stack": 10,
        "rep_lr": 1e-4,
        "rep_weight_decay": 0.0,
        "rep_batch_size": 128,
    },
}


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
    return defaults, tasks


def parse_hidden_sizes(value):
    if isinstance(value, int):
        return [value]
    if isinstance(value, (list, tuple)):
        return [int(v) for v in value]
    if isinstance(value, str):
        return [int(p) for p in value.split("|") if p.strip()]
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
# 5.  Main: env maker + training loop
# ────────────────────────────────────────────────────────────────────────────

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


def run_transfer(
    source_task_cfg: dict,
    target_task_cfg: dict,
    defaults: dict,
    freeze_encoder: bool,
    seed: int,
):
    """
    1. Extract student encoder from the source task's informed checkpoint.
    2. Build a POMDP environment for the target task.
    3. Train a fresh SAC policy that uses the transferred student encoder.
    """
    set_seed(seed)

    # ── source encoder config ──
    src_informed = merge_informed_params(source_task_cfg, defaults)
    src_n_stack = int(source_task_cfg.get("n_stack", src_informed.get("n_stack", 1)))
    src_encoder_latent_dim = int(source_task_cfg.get("encoder_latent_dim", src_informed.get("encoder_latent_dim", 32)))
    src_encoder_hidden_dim = int(source_task_cfg.get("encoder_hidden_dim", src_informed.get("encoder_hidden_dim", 512)))
    src_input_idxs = source_task_cfg["informed_obs_indices"]

    # We need to know the full observation dim the source model was trained
    # with.  Build a quick single env to check.
    src_action_repeat = int(source_task_cfg["action_repeat"])
    tmp_env = DMControlWrapper(
        domain=source_task_cfg["domain"],
        task=source_task_cfg["task"],
        action_repeat=src_action_repeat,
        time_limit=source_task_cfg.get("time_limit"),
        seed=seed,
    )
    src_single_obs_dim = tmp_env.observation_space.shape[0]
    src_full_obs_dim = src_single_obs_dim * src_n_stack
    del tmp_env

    # Source checkpoint path
    source_model_dir = os.path.join(
        defaults["model_dir"], source_task_cfg["name"], "informed"
    )
    source_ckpt = os.path.join(source_model_dir, "sac_policy")
    if not os.path.isfile(source_ckpt):
        raise FileNotFoundError(
            f"Source checkpoint not found: {source_ckpt}\n"
            "Train the source task in 'informed' mode first."
        )

    # ── extract student encoder ──
    encoder = extract_student_encoder(
        policy_ckpt_path=source_ckpt,
        observation_dim=src_full_obs_dim,
        input_idxs=src_input_idxs,
        n_stack=src_n_stack,
        encoder_latent_dim=src_encoder_latent_dim,
        encoder_hidden_dim=src_encoder_hidden_dim,
    )

    # ── target env (POMDP) ──
    tgt_informed = merge_informed_params(target_task_cfg, defaults)
    tgt_n_stack = int(target_task_cfg.get("n_stack", tgt_informed.get("n_stack", 1)))
    tgt_input_idxs = target_task_cfg.get("informed_obs_indices", None)
    if tgt_input_idxs is None:
        raise ValueError("Target task needs 'informed_obs_indices' for POMDP mode.")

    # Verify dimension compatibility
    # The student encoder expects: input_idxs.shape[0] * n_stack features
    # The source and target must use the same input_idxs and n_stack for the
    # encoder to be directly transferable.
    if list(tgt_input_idxs) != list(src_input_idxs):
        print(
            f"[WARN] Source input_idxs ({src_input_idxs}) != target input_idxs "
            f"({tgt_input_idxs}).  The student encoder's input dimension may "
            f"not match.  Proceeding anyway — make sure you know what you're doing."
        )
    if tgt_n_stack != src_n_stack:
        print(
            f"[WARN] Source n_stack ({src_n_stack}) != target n_stack ({tgt_n_stack})."
            f"  The encoder expects n_stack={src_n_stack}.  Overriding target to match source."
        )
        tgt_n_stack = src_n_stack

    n_env = int(target_task_cfg.get("n_env", defaults["n_env"]))
    action_repeat = int(target_task_cfg["action_repeat"])

    mode_label = "transfer_frozen" if freeze_encoder else "transfer_finetune"
    model_dir = os.path.join(
        defaults["model_dir"], target_task_cfg["name"], mode_label
    )
    log_dir = os.path.join(
        defaults["log_dir"], target_task_cfg["name"], mode_label
    )
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    env_fns = [
        make_env_fn(
            domain=target_task_cfg["domain"],
            task=target_task_cfg["task"],
            action_repeat=action_repeat,
            time_limit=target_task_cfg.get("time_limit"),
            seed=seed + idx,
            input_idxs=tgt_input_idxs,  # POMDP masking
        )
        for idx in range(n_env)
    ]
    env = SubprocVecEnv(env_fns, start_method="spawn")
    env = VecMonitor(env, filename=os.path.join(log_dir, "monitor.csv"))
    if target_task_cfg.get("use_vecnormalize", defaults["use_vecnormalize"]):
        gamma_norm = float(
            target_task_cfg.get("vecnormalize_gamma", defaults["vecnormalize_gamma"])
        )
        env = VecNormalize(env, gamma=gamma_norm)
    if tgt_n_stack > 1:
        env = VecFrameStack(env, n_stack=tgt_n_stack)

    action_dim = env.action_space.shape[0]
    state_dim = env.observation_space.shape[0]  # after masking + stacking

    print(f"\n{'='*60}")
    print(f"Transfer: {source_task_cfg['name']} → {target_task_cfg['name']}")
    print(f"  Mode: {mode_label}")
    print(f"  Env state_dim (POMDP, stacked): {state_dim}")
    print(f"  Env action_dim: {action_dim}")
    print(f"  Encoder latent_dim: {src_encoder_latent_dim}")
    print(f"  n_stack: {tgt_n_stack}")
    print(f"{'='*60}\n")

    # ── build trainer ──
    max_steps = target_task_cfg.get("time_limit") or target_task_cfg.get(
        "max_steps", defaults["max_steps"]
    )
    max_episodes = int(target_task_cfg.get("max_episodes", defaults["max_episodes"]))
    batch_size = int(target_task_cfg.get("batch_size", defaults["batch_size"]))
    update_iterations = int(
        target_task_cfg.get("update_iterations", defaults["update_iterations"])
    )
    gamma = float(target_task_cfg.get("gamma", defaults["gamma"]))
    soft_tau = float(target_task_cfg.get("soft_tau", defaults["soft_tau"]))
    save_interval = int(target_task_cfg.get("save_interval", defaults["save_interval"]))
    ent_coef = target_task_cfg.get("ent_coef", defaults["ent_coef"])
    target_entropy = target_task_cfg.get("target_entropy", defaults.get("target_entropy", "auto"))
    learning_rate = float(target_task_cfg.get("learning_rate", defaults.get("learning_rate", 1e-4)))
    critic_target_update_frequency = int(
        target_task_cfg.get("critic_target_update_frequency", defaults.get("critic_target_update_frequency", 2))
    )
    hidden_sizes = parse_hidden_sizes(
        target_task_cfg.get("hidden_dim", defaults["hidden_dim"])
    )

    replay_buffer = ReplayBuffer(
        int(target_task_cfg.get("replay_buffer_size", defaults["replay_buffer_size"]))
    )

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
    returns_dir = os.path.join(
        defaults["log_dir"], target_task_cfg["name"], mode_label, "returns"
    )
    os.makedirs(returns_dir, exist_ok=True)
    returns_csv_path = os.path.join(
        returns_dir,
        f"episode_returns_{source_task_cfg['name']}_to_{target_task_cfg['name']}.csv",
    )
    csv_file = open(returns_csv_path, "w", newline="")
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(["global_episode", "env_idx", "episode_return", "episode_length", "total_frames", "wall_time"])
    print(f"[INFO] Episode returns will be saved to: {returns_csv_path}")

    # ── training loop (mirrors train_parallel.py) ──
    episode_counts = np.zeros(n_env, dtype=np.int64)
    episode_returns = np.zeros(n_env, dtype=np.float32)
    episode_lengths = np.zeros(n_env, dtype=np.int64)
    global_episode = 0
    max_episodes_per_env = int(np.ceil(max_episodes / n_env))
    t_start = time.time()

    obs = env.reset()
    frame_idx = 0
    for episode_idx in range(max_episodes_per_env):
        for _ in range(int(max_steps / action_repeat)):
            actions = np.array([
                trainer.policy_net.get_action(obs[idx], deterministic=False)
                for idx in range(n_env)
            ])
            next_obs, rewards, dones, infos = env.step(actions)

            for idx in range(n_env):
                true_done = dones[idx] and not infos[idx].get(
                    "TimeLimit.truncated", False
                )
                if dones[idx]:
                    real_next_obs = infos[idx].get("terminal_observation", next_obs[idx])
                else:
                    real_next_obs = next_obs[idx]

                replay_buffer.push(
                    obs[idx], actions[idx], rewards[idx], real_next_obs, true_done
                )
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

        if (episode_idx + 1) % save_interval == 0:
            trainer.save_model(os.path.join(model_dir, "sac"))

        print(
            f"[{target_task_cfg['name']}:{mode_label}] "
            f"Episode {episode_idx} Buffer {len(replay_buffer)}"
        )

    csv_file.flush()
    csv_file.close()
    env.close()
    trainer.save_model(os.path.join(model_dir, "sac_final"))
    print(f"[DONE] {target_task_cfg['name']}:{mode_label}")
    print(f"[INFO] Returns CSV saved to: {returns_csv_path}")


# ────────────────────────────────────────────────────────────────────────────
# 6.  CLI
# ────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Transfer a trained student encoder to POMDP-mode SAC on new tasks."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="dmc_benchmark_config.yml",
        help="Path to the YAML config (same format as train_parallel.py).",
    )
    parser.add_argument(
        "--source-task",
        type=str,
        required=True,
        help="Name of the source task whose informed checkpoint we load "
             "(e.g. 'humanoid_walk').",
    )
    parser.add_argument(
        "--target-tasks",
        type=str,
        nargs="+",
        required=True,
        help="Name(s) of the target task(s) to train in POMDP mode "
             "(e.g. 'humanoid_run humanoid_stand').",
    )
    parser.add_argument(
        "--freeze-encoder",
        action="store_true",
        default=False,
        help="If set, the student encoder weights are frozen during training.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
    )
    args = parser.parse_args()

    defaults, tasks = load_config(args.config)
    source_task_cfg = find_task_cfg(tasks, args.source_task)

    for target_name in args.target_tasks:
        target_task_cfg = find_task_cfg(tasks, target_name)
        run_transfer(
            source_task_cfg=source_task_cfg,
            target_task_cfg=target_task_cfg,
            defaults=defaults,
            freeze_encoder=args.freeze_encoder,
            seed=args.seed,
        )

'''
python transfer_student_encoder.py \
    --config dmc_benchmark_config.yml \
    --source-task humanoid_run \
    --target-tasks humanoid_walk\
    --freeze-encoder
    
    '''
if __name__ == "__main__":
    main()

