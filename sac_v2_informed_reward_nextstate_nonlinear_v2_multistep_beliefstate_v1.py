from __future__ import annotations

import copy
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import gymnasium as gym
from torch.utils.tensorboard import SummaryWriter

from distribution import SquashedNormal


def weight_init(m):
    """Custom weight init for Linear layers (orthogonal weights, zero biases)."""
    if isinstance(m, nn.Linear):
        nn.init.orthogonal_(m.weight.data)
        if hasattr(m.bias, 'data'):
            m.bias.data.fill_(0.0)


# ── Categorical reward helpers (adapted from TD-MPC2) ──────────────────────
REWARD_NUM_BINS = 101
REWARD_VMIN = -10.0
REWARD_VMAX = 10.0
REWARD_BIN_SIZE = (REWARD_VMAX - REWARD_VMIN) / (REWARD_NUM_BINS - 1)


def symlog(x):
    """Symmetric logarithmic compression (Hafner et al., 2023)."""
    return torch.sign(x) * torch.log(1 + torch.abs(x))


def symexp(x):
    """Inverse of symlog."""
    return torch.sign(x) * (torch.exp(torch.abs(x)) - 1)


def two_hot(x):
    """Convert a batch of scalar rewards to soft two-hot encoded targets."""
    x = torch.clamp(symlog(x), REWARD_VMIN, REWARD_VMAX)
    if x.dim() > 1:
        x = x.squeeze(-1)
    bin_idx = torch.floor((x - REWARD_VMIN) / REWARD_BIN_SIZE).long()
    bin_idx = torch.clamp(bin_idx, 0, REWARD_NUM_BINS - 2)
    bin_offset = ((x - REWARD_VMIN) / REWARD_BIN_SIZE - bin_idx.float()).unsqueeze(-1)
    soft_two_hot = torch.zeros(x.shape[0], REWARD_NUM_BINS, device=x.device, dtype=x.dtype)
    soft_two_hot.scatter_(1, bin_idx.unsqueeze(1), 1 - bin_offset)
    soft_two_hot.scatter_(1, (bin_idx.unsqueeze(1) + 1), bin_offset)
    return soft_two_hot


def soft_ce(pred, target_scalar):
    """Cross-entropy loss between logits and soft two-hot encoded target."""
    target = two_hot(target_scalar)
    return -(target * F.log_softmax(pred, dim=-1)).sum(-1, keepdim=True)


GPU = True
device_idx = 0
if GPU:
    device = torch.device("cuda:" + str(device_idx) if torch.cuda.is_available() else "cpu")
else:
    device = torch.device("cpu")


class StudentTeacherEncoder(nn.Module):
    def __init__(
        self,
        observation_dim,
        input_idxs,
        n_stack,
        encoder_latent_dim,
        encoder_hidden_dim,
        action_dim=0,
        ema_tau=0.005,
        student_log_std_min=-5.0,
        student_log_std_max=2.0,
        kl_reg_coef=1e-3,
    ):
        super().__init__()
        self.n_stack = n_stack
        self.ema_tau = ema_tau
        self.encoder_latent_dim = encoder_latent_dim
        self.encoder_hidden_dim = encoder_hidden_dim
        self.action_dim = action_dim
        self.student_log_std_min = student_log_std_min
        self.student_log_std_max = student_log_std_max
        self.kl_reg_coef = kl_reg_coef

        per_frame_dim = observation_dim // n_stack
        # Drop the last 4 features of every frame from the *teacher* input.
        # When the env is built with ``include_actions=True``, those last 4
        # entries are the action that was just executed in that frame; the
        # teacher should represent the *state* only (the critic concatenates
        # the action back in separately).  Hard-coded for the 2-cylinder /
        # 4-jet setup.
        self.teacher_in_dim = per_frame_dim - 4

        # Observation indices — applied to every stacked frame.  When the
        # underlying env is built with ``include_actions=True`` the last
        # ``action_shape`` features of each frame are the action that was
        # executed in that frame; selecting those indices here makes the
        # encoder action-conditioned without any extra plumbing.
        input_idxs = np.asarray(input_idxs, dtype=np.int64)
        self.register_buffer("input_idxs", torch.as_tensor(input_idxs, dtype=torch.long))

        # Student input is the selected per-frame features across all
        # stacked frames.  Any per-frame action information is expected to
        # already be part of these features (see ``include_actions``).
        self.student_obs_dim = int(input_idxs.shape[0] * n_stack)
        self.student_in_dim = self.student_obs_dim

        self.student_adapter = nn.Sequential(
            nn.Linear(self.student_in_dim, self.encoder_hidden_dim),
            nn.LayerNorm(self.encoder_hidden_dim),
        )
        self.teacher_adapter = nn.Sequential(
            nn.Linear(self.teacher_in_dim, self.encoder_hidden_dim),
            nn.LayerNorm(self.encoder_hidden_dim),
        )

        self.student_trunk = nn.Sequential(
            nn.ReLU(),
            nn.Linear(self.encoder_hidden_dim, self.encoder_latent_dim),
            nn.LayerNorm(self.encoder_latent_dim),
        )

        self.teacher_trunk = nn.Sequential(
            nn.ReLU(),
            nn.Linear(self.encoder_hidden_dim, self.encoder_latent_dim),
            nn.LayerNorm(self.encoder_latent_dim),
        )

        # Distributional static distillation heads:
        # q_phi(z_T | h_t) = N(mu_s, diag(sigma_s^2)) given student latent h_t.
        student_static_hidden = nn.Sequential(
            nn.Linear(self.encoder_latent_dim, self.encoder_latent_dim),
            nn.LayerNorm(self.encoder_latent_dim),
            nn.ReLU(),
        )
        self.student_static_trunk = student_static_hidden
        self.student_mu_head = nn.Linear(self.encoder_latent_dim, self.encoder_latent_dim)
        self.student_log_std_head = nn.Linear(self.encoder_latent_dim, self.encoder_latent_dim)

        # Distributional temporal distillation heads: predict
        # q_phi(z_T(s_{t+1}) | b_t, a_t) = N(mu_{t+1}, diag(sigma_{t+1}^2)),
        # where the input belief b_t = (mu_t, log_std_t) is concatenated with
        # the action.  This makes the rollout *belief-propagating* rather than
        # just mean-propagating: the next-step prediction depends on both the
        # mean and the uncertainty of the current belief.
        self.student_temporal_input_dim = (
            2 * self.encoder_latent_dim + self.action_dim
        )
        student_temporal_hidden = nn.Sequential(
            nn.Linear(self.student_temporal_input_dim, self.encoder_hidden_dim),
            nn.ReLU(),
        )
        self.student_temporal_trunk = student_temporal_hidden
        self.student_temporal_mu_head = nn.Linear(self.encoder_hidden_dim, self.encoder_latent_dim)
        self.student_temporal_log_std_head = nn.Linear(self.encoder_hidden_dim, self.encoder_latent_dim)

        # Reward prediction head: predicts r_t from (z_t(s_t), a_t)
        # Outputs REWARD_NUM_BINS logits for categorical (two-hot) cross-entropy
        self.reward_head = nn.Sequential(
            nn.Linear(self.encoder_latent_dim + self.action_dim, self.encoder_hidden_dim),
            nn.ReLU(),
            nn.Linear(self.encoder_hidden_dim, REWARD_NUM_BINS),
        )

        # Next-state prediction head: predicts z_t(s_{t+1}) from (z_t(s_t), a_t)
        self.next_state_head = nn.Sequential(
            nn.Linear(self.encoder_latent_dim + self.action_dim, self.encoder_hidden_dim),
            nn.ReLU(),
            nn.Linear(self.encoder_hidden_dim, self.encoder_latent_dim),
        )

    def _clamp_student_log_std(self, log_std):
        # Smooth tanh-based rescaling into [log_std_min, log_std_max]
        log_std = torch.tanh(log_std)
        return self.student_log_std_min + 0.5 * (
            self.student_log_std_max - self.student_log_std_min
        ) * (log_std + 1.0)

    def encode_student_features(self, full_input):
        """Encode stacked-frame observation into student latent h_t
        (deterministic).  Any per-frame action information must already
        be present in ``input_idxs``."""
        full_input = full_input.reshape(full_input.shape[0], self.n_stack, -1)
        x = full_input[:, :, self.input_idxs].reshape(full_input.shape[0], -1)
        h = self.student_adapter(x)
        z = self.student_trunk(h)
        return z

    def encode_student_dist(self, full_input):
        """Return (mu_s, log_std_s) of q_phi(z_T | h_t)."""
        h = self.encode_student_features(full_input)
        trunk = self.student_static_trunk(h)
        mu = self.student_mu_head(trunk)
        log_std = self._clamp_student_log_std(self.student_log_std_head(trunk))
        return mu, log_std

    def encode_student_temporal_dist(self, mu, log_std, action):
        """Return (mu, log_std) of q_phi(z_T(s_{t+1}) | b_t, a_t),
        where the input belief b_t = (mu, log_std) is concatenated with the
        action.  Propagating both first- and second-order statistics keeps
        the multi-step rollout belief-aware."""
        belief = torch.cat([mu, log_std], dim=-1)
        trunk = self.student_temporal_trunk(torch.cat([belief, action], dim=-1))
        mu_next = self.student_temporal_mu_head(trunk)
        log_std_next = self._clamp_student_log_std(self.student_temporal_log_std_head(trunk))
        return mu_next, log_std_next

    def encode_student(self, full_input, sample: bool = False):
        """Compatibility wrapper used by the SAC policy.

        Returns the predicted mean mu_s of q_phi(z_T | h_t) by default,
        which gives a stable, deterministic input to downstream MLP heads.
        When ``sample=True``, returns a reparameterized sample from the
        predicted Gaussian (useful for exploration / stochastic policies).
        """
        mu, log_std = self.encode_student_dist(full_input)
        if not sample:
            return mu
        std = log_std.exp()
        eps = torch.randn_like(std)
        return mu + std * eps

    def encode_teacher(self, full_input):
        full_input = full_input.reshape(full_input.shape[0], self.n_stack, -1)
        # Hard-coded: skip the last 4 features of the most recent frame so
        # the teacher latent does not encode the appended action.
        x_full = full_input[:, -1, : self.teacher_in_dim]
        h = self.teacher_adapter(x_full)
        z = self.teacher_trunk(h)
        return z

    def forward(self, full_input):
        return self.encode_student(full_input)

    def set_teacher_trainable(self, trainable: bool) -> None:
        for p in (
            list(self.teacher_trunk.parameters())
            + list(self.teacher_adapter.parameters())
            + list(self.reward_head.parameters())
            + list(self.next_state_head.parameters())
        ):
            p.requires_grad_(trainable)

    def set_student_trainable(self, trainable: bool) -> None:
        for p in (
            list(self.student_adapter.parameters())
            + list(self.student_trunk.parameters())
            + list(self.student_static_trunk.parameters())
            + list(self.student_mu_head.parameters())
            + list(self.student_log_std_head.parameters())
            + list(self.student_temporal_trunk.parameters())
            + list(self.student_temporal_mu_head.parameters())
            + list(self.student_temporal_log_std_head.parameters())
        ):
            p.requires_grad_(trainable)

    def student_distillation_parameters(self):
        return (
            list(self.student_adapter.parameters())
            + list(self.student_trunk.parameters())
            + list(self.student_static_trunk.parameters())
            + list(self.student_mu_head.parameters())
            + list(self.student_log_std_head.parameters())
            + list(self.student_temporal_trunk.parameters())
            + list(self.student_temporal_mu_head.parameters())
            + list(self.student_temporal_log_std_head.parameters())
        )


class InformedSoftQNetwork(nn.Module):
    def __init__(self, num_inputs, num_actions, hidden_sizes, feature_extractor: StudentTeacherEncoder):
        super().__init__()
        if isinstance(hidden_sizes, int):
            hidden_sizes = [hidden_sizes]

        self.feature_extractor = feature_extractor

        layers = []
        input_dim = self.feature_extractor.encoder_latent_dim + num_actions
        for hidden_dim in hidden_sizes:
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(nn.LayerNorm(hidden_dim))
            layers.append(nn.ReLU())
            input_dim = hidden_dim
        self.mlp = nn.Sequential(*layers)
        self.out = nn.Linear(input_dim, 1)

        # Apply weight_init only to MLP head, not to the shared feature_extractor
        self.mlp.apply(weight_init)
        weight_init(self.out)

    def forward(self, state, action):
        features = self.feature_extractor.encode_teacher(state)
        x = torch.cat([features, action], 1)
        x = self.mlp(x)
        x = self.out(x)
        return x


class InformedPolicyNetwork(nn.Module):
    def __init__(self, num_inputs, num_actions, hidden_sizes, feature_extractor: StudentTeacherEncoder, log_std_min=-5, log_std_max=2):
        super().__init__()
        if isinstance(hidden_sizes, int):
            hidden_sizes = [hidden_sizes]

        self.feature_extractor = feature_extractor
        self.log_std_min = log_std_min
        self.log_std_max = log_std_max

        layers = []
        # Policy consumes the full student belief b_t = (mu_s, log_std_s).
        # Any per-frame action information has already been folded into the
        # belief via the encoder (when ``include_actions=True`` on the env
        # and the action indices are listed in ``informed_obs_indices``).
        input_dim = 2 * self.feature_extractor.encoder_latent_dim
        for hidden_dim in hidden_sizes:
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(nn.LayerNorm(hidden_dim))
            layers.append(nn.ReLU())
            input_dim = hidden_dim
        self.mlp = nn.Sequential(*layers)

        self.mean_linear = nn.Linear(input_dim, num_actions)
        self.log_std_linear = nn.Linear(input_dim, num_actions)
        self.num_actions = num_actions

        # Apply weight_init only to MLP head, not to the shared feature_extractor
        self.mlp.apply(weight_init)
        weight_init(self.mean_linear)
        weight_init(self.log_std_linear)

    def forward(self, state):
        mu_s, log_std_s = self.feature_extractor.encode_student_dist(state)
        features = torch.cat([mu_s, log_std_s], dim=-1)

        x = self.mlp(features)
        mean = self.mean_linear(x)
        log_std = self.log_std_linear(x)

        # Smooth tanh-based rescaling into [log_std_min, log_std_max]
        # (avoids dead gradients from clamp at the boundaries)
        log_std = torch.tanh(log_std)
        log_std = self.log_std_min + 0.5 * (self.log_std_max - self.log_std_min) * (log_std + 1)

        return mean, log_std

    def evaluate(self, state):
        mean, log_std = self.forward(state)
        std = log_std.exp()
        dist = SquashedNormal(mean, std)
        # rsample() goes through TanhTransform, giving squashed actions
        action = dist.rsample()
        # log_prob via TransformedDistribution (numerically stable softplus-based Jacobian)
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
        a = torch.FloatTensor(self.num_actions).uniform_(-1, 1)
        return a.numpy()


class InformedSAC_Trainer:
    def __init__(
        self,
        replay_buffer,
        state_dim,
        action_dim,
        hidden_sizes,
        input_idxs,
        n_stack,
        encoder_latent_dim,
        encoder_hidden_dim,
        multistep_horizon=5,
        temporal_coef=0.5,
        ent_coef="auto_0.01",
        target_entropy="auto",
        soft_tau=0.005,
        gamma=0.99,
        batch_size=128,
        learning_rate=1e-4,
        rep_lr=1e-4,
        rep_weight_decay=0.0,
        rep_gradient_steps=48,
        rep_batch_size=None,
        freeze_encoder_during_rl=False,
        critic_target_update_frequency=2,
        log_dir: str | None = None,
        log_every_episodes: int = 10,
    ):
        self.replay_buffer = replay_buffer
        self.critic_target_update_frequency = critic_target_update_frequency
        self._update_step = 0
        self.multistep_horizon = multistep_horizon
        self.temporal_coef = temporal_coef

        self.feature_extractor = StudentTeacherEncoder(
            observation_dim=state_dim,
            input_idxs=input_idxs,
            n_stack=n_stack,
            encoder_latent_dim=encoder_latent_dim,
            encoder_hidden_dim=encoder_hidden_dim,
            action_dim=action_dim,
        ).to(device)

        self.soft_q_net1 = InformedSoftQNetwork(state_dim, action_dim, hidden_sizes, self.feature_extractor).to(device)
        self.soft_q_net2 = InformedSoftQNetwork(state_dim, action_dim, hidden_sizes, self.feature_extractor).to(device)
        target_feature_extractor1 = copy.deepcopy(self.feature_extractor).to(device)
        target_feature_extractor2 = copy.deepcopy(self.feature_extractor).to(device)
        self.target_soft_q_net1 = InformedSoftQNetwork(state_dim, action_dim, hidden_sizes, target_feature_extractor1).to(device)
        self.target_soft_q_net2 = InformedSoftQNetwork(state_dim, action_dim, hidden_sizes, target_feature_extractor2).to(device)
        self.policy_net = InformedPolicyNetwork(state_dim, action_dim, hidden_sizes, self.feature_extractor).to(device)

        self.log_alpha = None
        self.alpha_optimizer = None
        self.ent_coef = ent_coef
        self.soft_tau = soft_tau
        self.gamma = gamma
        self.batch_size = batch_size

        self.rep_lr = rep_lr
        self.rep_weight_decay = rep_weight_decay
        self.rep_gradient_steps = rep_gradient_steps
        self.rep_batch_size = rep_batch_size
        self.freeze_encoder_during_rl = freeze_encoder_during_rl

        self.log_every_episodes = max(int(log_every_episodes), 1)
        self.writer = SummaryWriter(log_dir=log_dir) if log_dir else None
        self.last_actor_loss = None
        self.last_critic_loss = None
        self.last_rep_loss = None
        self.learning_rate = learning_rate

        soft_q_lr = self.learning_rate
        policy_lr = self.learning_rate
        alpha_lr = 1e-4

        if isinstance(ent_coef, str) and ent_coef.startswith("auto"):
            init_value = 1.0
            if "_" in ent_coef:
                init_value = float(ent_coef.split("_")[1])
                if init_value <= 0.0:
                    raise ValueError("ent_coef init value must be positive")
            self.log_alpha = torch.log(torch.ones(1, device=device) * init_value).requires_grad_(True)
            self.alpha_optimizer = optim.Adam([self.log_alpha], lr=alpha_lr)

        print('Soft Q Network (1,2): ', self.soft_q_net1)
        print('Policy Network: ', self.policy_net)

        for target_param, param in zip(self.target_soft_q_net1.parameters(), self.soft_q_net1.parameters()):
            target_param.data.copy_(param.data)
        for target_param, param in zip(self.target_soft_q_net2.parameters(), self.soft_q_net2.parameters()):
            target_param.data.copy_(param.data)

        critic_params = []
        for name, param in self.soft_q_net1.named_parameters():
            if not name.startswith("feature_extractor."):
                critic_params.append(param)
        for name, param in self.soft_q_net2.named_parameters():
            if not name.startswith("feature_extractor."):
                critic_params.append(param)

        teacher_params = (
            list(self.feature_extractor.teacher_adapter.parameters())
            + list(self.feature_extractor.teacher_trunk.parameters())
            + list(self.feature_extractor.reward_head.parameters())
            + list(self.feature_extractor.next_state_head.parameters())
        )
        unique_critic_params = list({id(param): param for param in (critic_params + teacher_params)}.values())
        self.soft_q_optimizer = torch.optim.Adam(unique_critic_params, lr=soft_q_lr)

        policy_params = [
            param
            for name, param in self.policy_net.named_parameters()
            if not name.startswith("feature_extractor.")
        ]
        self.policy_optimizer = optim.Adam(policy_params, lr=policy_lr)

        rep_params = self.feature_extractor.student_distillation_parameters()
        self.rep_optimizer = torch.optim.Adam(rep_params, lr=self.rep_lr, weight_decay=self.rep_weight_decay)

        if target_entropy == "auto":
            self.target_entropy = -float(action_dim)
        else:
            self.target_entropy = target_entropy

    # ── Multi-step teacher auxiliary loss ──────────────────────────────
    def _multistep_teacher_loss(self, seq_batch: dict):
        """Compute multi-step teacher-side auxiliary losses:
          - K-step reward prediction: at each step k, predict r_{t+k} from
            the *autoregressively rolled-out* latent z^hat_{t+k} and a_{t+k}.
          - K-step next-state prediction: predict z_teacher(s_{t+k+1}) from
            z^hat_{t+k} and a_{t+k}, where z^hat is the autoregressive
            predicted latent (z^hat_{t+0} = z_teacher(s_t), then
            z^hat_{t+k+1} = next_state_head(z^hat_{t+k}, a_{t+k})).

        The teacher ground-truth latents z_teacher(s_{t+k}) are computed
        independently (no gradient) as targets.

        Args:
            seq_batch: dict from ``EpisodeSequenceReplayBuffer.sample_sequences``
                states:  (B, K+1, obs_dim)
                actions: (B, K, act_dim)
                rewards: (B, K)
                dones:   (B, K)

        Returns:
            reward_pred_loss, next_state_pred_loss  (scalar tensors)
        """
        fe = self.feature_extractor
        K = self.multistep_horizon
        states = seq_batch["states"]    # (B, K+1, obs_dim)
        actions = seq_batch["actions"]  # (B, K, act_dim)
        rewards = seq_batch["rewards"]  # (B, K)

        B = states.shape[0]

        # Ground-truth teacher latents for all K+1 states (no grad, targets)
        # Reshape to (B*(K+1), obs_dim) for batch encoding
        all_states_flat = states.reshape(B * (K + 1), -1)
        with torch.no_grad():
            z_teacher_all = fe.encode_teacher(all_states_flat)  # (B*(K+1), latent)
        z_teacher_all = z_teacher_all.reshape(B, K + 1, -1)    # (B, K+1, latent)

        # Start autoregressive rollout from the real teacher latent at t
        z_hat = fe.encode_teacher(states[:, 0])  # (B, latent) — with gradient

        total_reward_loss = 0.0
        total_next_state_loss = 0.0
        total_weight = 0.0

        for k in range(K):
            a_k = actions[:, k]        # (B, act_dim)
            #r_k = rewards[:, k].unsqueeze(1)        # (B, 1)
            r_k = rewards[:, k]        # (B, 1)
            #print(f"Step {k}: reward range in batch: [{r_k.min().item():.2f}, {r_k.max().item():.2f}]")

            # Temporal discount: lambda^k (TD-MPC2 style)
            w_k = self.temporal_coef ** k                                       # scalar
            

            # Reward prediction: predict r_{t+k} from (z^hat_{t+k}, a_{t+k})
            r_logits = fe.reward_head(torch.cat([z_hat, a_k], dim=-1))          # (B, REWARD_NUM_BINS)
            r_loss_per_sample = soft_ce(r_logits, r_k).mean()                   # scalar
            total_reward_loss = total_reward_loss + w_k * r_loss_per_sample     # scalar

            # Next-state prediction: predict z_teacher(s_{t+k+1})
            z_next_pred = fe.next_state_head(torch.cat([z_hat, a_k], dim=-1))   # (B, latent)
            z_next_target = z_teacher_all[:, k + 1].detach()                    # (B, latent)
            ns_loss = F.mse_loss(z_next_pred, z_next_target)                    # scalar
            total_next_state_loss = total_next_state_loss + w_k * ns_loss       # scalar

            # Autoregressive step: use predicted z as input for next step.
            # No detach — let gradients flow through the full K-step chain
            # so the encoder learns to produce latents good for multi-step
            # rollout.  Stabilised by temporal discount (lambda^k), LayerNorm
            # in the encoder, and grad clipping (max_norm=1.0).
            #z_hat = z_next_pred.detach()  # original (detached)
            z_hat = z_next_pred

            total_weight += w_k

        # Normalize by sum of temporal weights
        if total_weight > 0:
            total_reward_loss = total_reward_loss / total_weight
            total_next_state_loss = total_next_state_loss / total_weight

        return total_reward_loss, total_next_state_loss

    # ── Multi-step student distillation ───────────────────────────────
    def _multistep_student_loss(self, seq_batch: dict):
        """Compute multi-step distributional student distillation losses:
          1. Static distillation at t: Gaussian NLL of z_teacher(s_t) under
             q_phi(z_T | h_t) = N(mu_s, diag(sigma_s^2)), plus optional weak
             KL regularization toward N(0, I).
          2. K-step temporal distillation: autoregressively predict
             N(mu_t, diag(sigma_t^2)) for z_teacher(s_{t+k+1}) from
             (z^hat_s_{t+k}, a_{t+k}), starting from mu_s at k=0.

        Args:
            seq_batch: dict from ``EpisodeSequenceReplayBuffer.sample_sequences``

        Returns:
            static_loss, temporal_loss  (scalar tensors)
        """
        fe = self.feature_extractor
        K = self.multistep_horizon
        states = seq_batch["states"]    # (B, K+1, obs_dim)
        actions = seq_batch["actions"]  # (B, K, act_dim)
        B = states.shape[0]

        # Teacher targets (no grad)
        all_states_flat = states.reshape(B * (K + 1), -1)
        with torch.no_grad():
            z_teacher_all = fe.encode_teacher(all_states_flat)  # (B*(K+1), latent)
        z_teacher_all = z_teacher_all.reshape(B, K + 1, -1)    # (B, K+1, latent)

        # ── Static distillation: Gaussian NLL of z_teacher(s_t) ──
        mu_s, log_std_s = fe.encode_student_dist(states[:, 0])                  # (B, latent), (B, latent)
        var_s = (2.0 * log_std_s).exp()                                         # (B, latent) = sigma^2
        # Per-dim NLL (drop the constant 0.5*log(2pi)); mean over batch & latent
        static_nll = (
            log_std_s + 0.5 * (z_teacher_all[:, 0] - mu_s).pow(2) / var_s
        ).mean()
        # Weak KL regularization toward N(0, I): KL(N(mu,s)||N(0,1)) per dim
        # = 0.5 * (mu^2 + sigma^2 - 1 - 2*log_std)
        kl_reg = 0.5 * (mu_s.pow(2) + var_s - 1.0 - 2.0 * log_std_s).mean()
        static_loss = static_nll + fe.kl_reg_coef * kl_reg

        # ── Multi-step temporal distillation (belief-propagating) ──
        # Roll out the *full belief* b_t = (mu_t, log_std_t) autoregressively,
        # starting from the static student belief at time t.
        mu_hat, log_std_hat = mu_s, log_std_s
        total_temporal_loss = 0.0
        total_weight = 0.0

        for k in range(K):
            a_k = actions[:, k]                                                 # (B, act_dim)
            w_k = self.temporal_coef ** k

            mu_t, log_std_t = fe.encode_student_temporal_dist(
                mu_hat, log_std_hat, a_k
            )                                                                   # (B, latent) each
            var_t = (2.0 * log_std_t).exp()
            target = z_teacher_all[:, k + 1].detach()
            t_nll = (
                log_std_t + 0.5 * (target - mu_t).pow(2) / var_t
            ).mean()
            t_kl = 0.5 * (mu_t.pow(2) + var_t - 1.0 - 2.0 * log_std_t).mean()
            t_loss_per_sample = t_nll + fe.kl_reg_coef * t_kl
            total_temporal_loss = total_temporal_loss + w_k * t_loss_per_sample

            #print(f"Step {k}: temporal_loss={t_loss_per_sample.item():.4f} (NLL={t_nll.item():.4f}, KL={t_kl.item():.4f}), weight={w_k:.4f}")

            # Autoregressive: feed the predicted belief (mu, log_std) forward.
            # Gradients flow through the full K-step chain; stability comes
            # from the tanh-rescaled log_std, LayerNorm, temporal discount,
            # and gradient clipping.
            mu_hat, log_std_hat = mu_t, log_std_t

            total_weight += w_k

        if total_weight > 0:
            total_temporal_loss = total_temporal_loss / total_weight

        return static_loss, total_temporal_loss

    # ── Combined multi-step representation step ───────────────────────
    def _train_representation_step_multistep(self, seq_batch: dict):
        """Train student encoder using K-step distillation from sequence data."""
        fe = self.feature_extractor

        fe.set_student_trainable(True)
        fe.set_teacher_trainable(False)

        static_loss, temporal_loss = self._multistep_student_loss(seq_batch)
        student_loss = static_loss + temporal_loss

        self.rep_optimizer.zero_grad()
        student_loss.backward()
        torch.nn.utils.clip_grad_norm_(
            fe.student_distillation_parameters(),
            max_norm=1.0,
        )
        self.rep_optimizer.step()

        fe.set_student_trainable(False)
        fe.set_teacher_trainable(True)

        return static_loss.detach(), temporal_loss.detach()

    # ── Main update loop ──────────────────────────────────────────────
    def update(self, update_iterations=1):
        critic_loss_accum = None
        actor_loss_accum = None
        q_value_accum = 0.0
        target_q_accum = 0.0
        reward_accum = 0.0
        alpha_accum = 0.0
        reward_pred_loss_accum = 0.0
        next_state_pred_loss_accum = 0.0
        rep_static_loss_accum = 0.0
        rep_temporal_loss_accum = 0.0

        for _ in range(update_iterations):
            # ── Sample sequence batch (works for K=1 and K>1) ──
            seq_batch_raw = self.replay_buffer.sample_sequences(self.batch_size)
            seq_batch = {
                k: torch.FloatTensor(v).to(device)
                for k, v in seq_batch_raw.items()
            }
            # Extract single-step transition for critic / actor
            state      = seq_batch["states"][:, 0]          # (B, obs_dim)
            next_state = seq_batch["states"][:, 1]          # (B, obs_dim)
            action     = seq_batch["actions"][:, 0]         # (B, act_dim)
            reward     = seq_batch["rewards"][:, 0].unsqueeze(1)  # (B, 1)
            done       = seq_batch["dones"][:, 0].unsqueeze(1)    # (B, 1)

            # ── Step 1: Student distillation (K-step) ──
            static_l, temporal_l = self._train_representation_step_multistep(seq_batch)

            rep_static_loss_accum += static_l.item()
            rep_temporal_loss_accum += temporal_l.item()

            self.feature_extractor.set_student_trainable(False)
            self.feature_extractor.set_teacher_trainable(True)

            # ── Step 2: Update critic ──
            if self.log_alpha is not None:
                self.alpha = torch.exp(self.log_alpha.detach())
            else:
                self.alpha = torch.tensor(float(self.ent_coef), dtype=torch.float32, device=device)

            with torch.no_grad():
                new_next_action, next_log_prob, _, _, _ = self.policy_net.evaluate(next_state)
                target_q_min = torch.min(
                    self.target_soft_q_net1(next_state, new_next_action),
                    self.target_soft_q_net2(next_state, new_next_action),
                )
                target_q_min = target_q_min - self.alpha * next_log_prob
                target_q_value = reward + (1 - done) * self.gamma * target_q_min

            predicted_q_value1 = self.soft_q_net1(state, action)
            predicted_q_value2 = self.soft_q_net2(state, action)

            q_loss = F.mse_loss(predicted_q_value1, target_q_value) + F.mse_loss(predicted_q_value2, target_q_value)

            # ── Teacher auxiliary losses (K-step) ──
            reward_pred_loss, next_state_pred_loss = self._multistep_teacher_loss(seq_batch)

            critic_loss = q_loss + reward_pred_loss + next_state_pred_loss

            self.soft_q_optimizer.zero_grad(set_to_none=True)
            critic_loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in self.soft_q_optimizer.param_groups[0]['params']],
                max_norm=1.0,
            )
            self.soft_q_optimizer.step()
            critic_loss_accum = critic_loss.detach() if critic_loss_accum is None else critic_loss_accum + critic_loss.detach()

            with torch.no_grad():
                q_value_accum += 0.5 * (predicted_q_value1.mean().item() + predicted_q_value2.mean().item())
                target_q_accum += target_q_value.mean().item()
                reward_accum += reward.mean().item()
                alpha_accum += self.alpha.item()
                reward_pred_loss_accum += reward_pred_loss.item()
                next_state_pred_loss_accum += next_state_pred_loss.item()

            # ── Step 3: Update actor and alpha ──
            new_action, log_prob, _, _, _ = self.policy_net.evaluate(state)
            predicted_new_q_value = torch.min(
                self.soft_q_net1(state, new_action),
                self.soft_q_net2(state, new_action),
            )
            policy_loss = (self.alpha.detach() * log_prob - predicted_new_q_value).mean()

            self.policy_optimizer.zero_grad()
            policy_loss.backward()
            self.policy_optimizer.step()
            actor_loss_accum = policy_loss.detach() if actor_loss_accum is None else actor_loss_accum + policy_loss.detach()

            if self.log_alpha is not None:
                self.alpha_optimizer.zero_grad()
                alpha_loss = (self.log_alpha.exp() * (-log_prob - self.target_entropy).detach()).mean()
                alpha_loss.backward()
                self.alpha_optimizer.step()

            # ── Step 4: Soft update target networks ──
            self._update_step += 1
            if self._update_step % self.critic_target_update_frequency == 0:
                with torch.no_grad():
                    for p, tp in zip(self.soft_q_net1.parameters(), self.target_soft_q_net1.parameters()):
                        tp.mul_(1 - self.soft_tau).add_(p, alpha=self.soft_tau)
                    for p, tp in zip(self.soft_q_net2.parameters(), self.target_soft_q_net2.parameters()):
                        tp.mul_(1 - self.soft_tau).add_(p, alpha=self.soft_tau)

        # ── Optional: extra student distillation passes ──
        extra_steps = max(0, self.rep_gradient_steps - update_iterations)
        if extra_steps > 0:
            self.feature_extractor.set_student_trainable(True)
            self.feature_extractor.set_teacher_trainable(False)
            for _ in range(extra_steps):

                seq_batch_raw = self.replay_buffer.sample_sequences(self.batch_size)
                seq_batch_extra = {
                    k: torch.FloatTensor(v).to(device)
                    for k, v in seq_batch_raw.items()
                }
                sl, tl = self._train_representation_step_multistep(seq_batch_extra)
                rep_static_loss_accum += sl.item()
                rep_temporal_loss_accum += tl.item()
            total_rep_steps = self.rep_gradient_steps
        else:
            total_rep_steps = update_iterations

        n = max(update_iterations, 1)
        if critic_loss_accum is not None:
            self.last_critic_loss = (critic_loss_accum / float(n)).item()
        else:
            self.last_critic_loss = None
        if actor_loss_accum is not None:
            self.last_actor_loss = (actor_loss_accum / float(n)).item()
        else:
            self.last_actor_loss = None
        self.last_rep_loss = rep_static_loss_accum / max(total_rep_steps, 1)
        self.last_rep_temporal_loss = rep_temporal_loss_accum / max(total_rep_steps, 1)
        self.last_reward_pred_loss = reward_pred_loss_accum / n
        self.last_next_state_pred_loss = next_state_pred_loss_accum / n
        self.last_q_value = q_value_accum / n
        self.last_target_q = target_q_accum / n
        self.last_reward = reward_accum / n
        self.last_alpha = alpha_accum / n

    def log_tensorboard(self, episode_idx: int) -> None:
        if self.writer is None:
            return
        if episode_idx % self.log_every_episodes != 0:
            return
        if self.last_critic_loss is not None:
            self.writer.add_scalar("loss/critic", self.last_critic_loss, episode_idx)
        if self.last_actor_loss is not None:
            self.writer.add_scalar("loss/actor", self.last_actor_loss, episode_idx)
        if self.last_rep_loss is not None:
            self.writer.add_scalar("loss/representation_static", self.last_rep_loss, episode_idx)
        if hasattr(self, 'last_rep_temporal_loss') and self.last_rep_temporal_loss is not None:
            self.writer.add_scalar("loss/representation_temporal", self.last_rep_temporal_loss, episode_idx)
        if hasattr(self, 'last_reward_pred_loss') and self.last_reward_pred_loss is not None:
            self.writer.add_scalar("loss/reward_prediction", self.last_reward_pred_loss, episode_idx)
        if hasattr(self, 'last_next_state_pred_loss') and self.last_next_state_pred_loss is not None:
            self.writer.add_scalar("loss/next_state_prediction", self.last_next_state_pred_loss, episode_idx)
        if hasattr(self, 'last_q_value'):
            self.writer.add_scalar("debug/q_value", self.last_q_value, episode_idx)
        if hasattr(self, 'last_target_q'):
            self.writer.add_scalar("debug/target_q", self.last_target_q, episode_idx)
        if hasattr(self, 'last_reward'):
            self.writer.add_scalar("debug/reward_batch_mean", self.last_reward, episode_idx)
        if hasattr(self, 'last_alpha'):
            self.writer.add_scalar("debug/alpha", self.last_alpha, episode_idx)

    def close(self) -> None:
        if self.writer is not None:
            self.writer.flush()
            self.writer.close()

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
