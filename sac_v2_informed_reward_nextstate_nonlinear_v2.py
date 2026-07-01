import copy
import random
from typing import Optional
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
        prev_action_dim=0,
        ema_tau=0.005,
    ):
        super().__init__()
        self.n_stack = n_stack
        self.ema_tau = ema_tau
        self.encoder_latent_dim = encoder_latent_dim
        self.encoder_hidden_dim = encoder_hidden_dim
        self.prev_action_dim = prev_action_dim
        self.action_dim = action_dim

        per_frame_dim = observation_dim // n_stack
        self.teacher_in_dim = per_frame_dim

        # Observation indices — applied to every stacked frame.
        input_idxs = np.asarray(input_idxs, dtype=np.int64)
        self.register_buffer("input_idxs", torch.as_tensor(input_idxs, dtype=torch.long))

        # Student input: obs features from all stacked frames.
        self.student_in_dim = int(input_idxs.shape[0] * n_stack)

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

        self.student_predictor = nn.Sequential(
            nn.Linear(self.encoder_latent_dim, self.encoder_latent_dim),
            nn.LayerNorm(self.encoder_latent_dim),
            nn.ReLU(),
            nn.Linear(self.encoder_latent_dim, self.encoder_latent_dim),
        )

        # Student temporal predictor: predicts z_teacher(s_{t+1}) from
        # z_student(s_t) + action, forcing the student to learn dynamics
        # from its stacked-frame input rather than just static matching.
        self.student_temporal_predictor = nn.Sequential(
            nn.Linear(self.encoder_latent_dim + self.action_dim, self.encoder_hidden_dim),
            nn.ReLU(),
            nn.Linear(self.encoder_hidden_dim, self.encoder_latent_dim),
        )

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

    def encode_student(self, full_input):
        full_input = full_input.reshape(full_input.shape[0], self.n_stack, -1)
        # Obs features from all stacked frames
        x = full_input[:, :, self.input_idxs].reshape(full_input.shape[0], -1)
        h = self.student_adapter(x)
        z = self.student_trunk(h)
        return z

    def encode_teacher(self, full_input):
        full_input = full_input.reshape(full_input.shape[0], self.n_stack, -1)
        x_full = full_input[:, -1, :]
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
            + list(self.student_predictor.parameters())
            + list(self.student_temporal_predictor.parameters())
        ):
            p.requires_grad_(trainable)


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
    def __init__(self, num_inputs, num_actions, hidden_sizes, feature_extractor: StudentTeacherEncoder, log_std_min=-5, log_std_max=2, prev_action_dim=0):
        super().__init__()
        if isinstance(hidden_sizes, int):
            hidden_sizes = [hidden_sizes]

        self.feature_extractor = feature_extractor
        self.log_std_min = log_std_min
        self.log_std_max = log_std_max
        self.prev_action_dim = prev_action_dim

        layers = []
        input_dim = self.feature_extractor.encoder_latent_dim + prev_action_dim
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

    def forward(self, state, prev_action=None):
        features = self.feature_extractor.encode_student(state)
        if prev_action is not None and self.prev_action_dim > 0:
            features = torch.cat([features, prev_action], dim=-1)
        
        x = self.mlp(features)
        mean = self.mean_linear(x)
        log_std = self.log_std_linear(x)

        # Smooth tanh-based rescaling into [log_std_min, log_std_max]
        # (avoids dead gradients from clamp at the boundaries)
        log_std = torch.tanh(log_std)
        log_std = self.log_std_min + 0.5 * (self.log_std_max - self.log_std_min) * (log_std + 1)

        return mean, log_std

    def evaluate(self, state, prev_action=None):
        mean, log_std = self.forward(state, prev_action)
        std = log_std.exp()
        dist = SquashedNormal(mean, std)
        # rsample() goes through TanhTransform, giving squashed actions
        action = dist.rsample()
        # log_prob via TransformedDistribution (numerically stable softplus-based Jacobian)
        log_prob = dist.log_prob(action).sum(dim=-1, keepdim=True)
        return action, log_prob, None, mean, log_std

    def get_action(self, state, deterministic, prev_action=None):
        state = torch.FloatTensor(state).unsqueeze(0).to(device)
        if prev_action is not None:
            prev_action = torch.FloatTensor(prev_action).unsqueeze(0).to(device)
        mean, log_std = self.forward(state, prev_action=prev_action)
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
        prev_action_dim=0,
        log_dir: Optional[str] = None,
        log_every_episodes: int = 10,
    ):
        self.replay_buffer = replay_buffer
        self.critic_target_update_frequency = critic_target_update_frequency
        self._update_step = 0


        self.feature_extractor = StudentTeacherEncoder(
            observation_dim=state_dim,
            input_idxs=input_idxs,
            n_stack=n_stack,
            encoder_latent_dim=encoder_latent_dim,
            encoder_hidden_dim=encoder_hidden_dim,
            action_dim=action_dim,
            prev_action_dim=prev_action_dim,
        ).to(device)

        self.soft_q_net1 = InformedSoftQNetwork(state_dim, action_dim, hidden_sizes, self.feature_extractor).to(device)
        self.soft_q_net2 = InformedSoftQNetwork(state_dim, action_dim, hidden_sizes, self.feature_extractor).to(device)
        target_feature_extractor1 = copy.deepcopy(self.feature_extractor).to(device)
        target_feature_extractor2 = copy.deepcopy(self.feature_extractor).to(device)
        self.target_soft_q_net1 = InformedSoftQNetwork(state_dim, action_dim, hidden_sizes, target_feature_extractor1).to(device)
        self.target_soft_q_net2 = InformedSoftQNetwork(state_dim, action_dim, hidden_sizes, target_feature_extractor2).to(device)
        self.policy_net = InformedPolicyNetwork(state_dim, action_dim, hidden_sizes, self.feature_extractor, prev_action_dim=prev_action_dim).to(device)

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

        rep_params = (
            list(self.feature_extractor.student_adapter.parameters())
            + list(self.feature_extractor.student_trunk.parameters())
            + list(self.feature_extractor.student_predictor.parameters())
            + list(self.feature_extractor.student_temporal_predictor.parameters())
        )
        self.rep_optimizer = torch.optim.Adam(rep_params, lr=self.rep_lr, weight_decay=self.rep_weight_decay)

        if target_entropy == "auto":
            self.target_entropy = -float(action_dim)
        else:
            self.target_entropy = target_entropy

    def _train_representation_step(self, state, action, next_state):
        """Single student distillation step — called with the SAME batch
        used by the critic/actor update so student tracks teacher in lockstep.

        Losses:
          1. Static distillation:  student_predictor(z_s(s_t)) ≈ z_t(s_t)
          2. Temporal prediction:  student_temporal_predictor(z_s(s_t), a_t) ≈ z_t(s_{t+1})
             This forces the student to extract dynamics from its stacked frames.
        """
        fe = self.feature_extractor

        fe.set_student_trainable(True)
        fe.set_teacher_trainable(False)

        z_s = fe.encode_student(state)
        p_s = fe.student_predictor(z_s)

        with torch.no_grad():
            z_t = fe.encode_teacher(state)
            z_t_next = fe.encode_teacher(next_state)

        # Static distillation: match current teacher embedding
        static_loss = F.mse_loss(p_s, z_t)

        # Temporal distillation: predict next-state teacher embedding
        # from student embedding + action
        z_next_pred_student = fe.student_temporal_predictor(
            torch.cat([z_s, action], dim=-1)
        )
        temporal_loss = F.mse_loss(z_next_pred_student, z_t_next)

        student_loss = static_loss + temporal_loss

        self.rep_optimizer.zero_grad()
        student_loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(fe.student_adapter.parameters())
            + list(fe.student_trunk.parameters())
            + list(fe.student_predictor.parameters())
            + list(fe.student_temporal_predictor.parameters()),
            max_norm=1.0,
        )
        self.rep_optimizer.step()

        # Restore trainability for the next phase
        fe.set_student_trainable(False)
        fe.set_teacher_trainable(True)

        return static_loss.detach(), temporal_loss.detach()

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
            state, action, reward, next_state, done, prev_action = self.replay_buffer.sample(self.batch_size)

            state = torch.FloatTensor(state).to(device)
            next_state = torch.FloatTensor(next_state).to(device)
            action = torch.FloatTensor(action).to(device)
            reward = torch.FloatTensor(reward).unsqueeze(1).to(device)
            done = torch.FloatTensor(np.float32(done)).unsqueeze(1).to(device)
            prev_action_t = torch.FloatTensor(prev_action).to(device) if self.policy_net.prev_action_dim > 0 else None
            # For next_state, the "previous action" is the current action.
            next_prev_action_t = action if self.policy_net.prev_action_dim > 0 else None

            # ── Step 1: Student distillation (on same batch, BEFORE critic) ──
            # This ensures the student is up-to-date before the policy uses it
            # for the actor update later in this iteration.
            static_l, temporal_l = self._train_representation_step(
                state, action, next_state
            )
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
                new_next_action, next_log_prob, _, _, _ = self.policy_net.evaluate(next_state, next_prev_action_t)
                target_q_min = torch.min(
                    self.target_soft_q_net1(next_state, new_next_action),
                    self.target_soft_q_net2(next_state, new_next_action),
                )
                target_q_min = target_q_min - self.alpha * next_log_prob
                target_q_value = reward + (1 - done) * self.gamma * target_q_min

            predicted_q_value1 = self.soft_q_net1(state, action)
            predicted_q_value2 = self.soft_q_net2(state, action)

            q_loss = F.mse_loss(predicted_q_value1, target_q_value) + F.mse_loss(predicted_q_value2, target_q_value)

            # Teacher-side auxiliary losses: reward prediction & next-state prediction
            z_t = self.feature_extractor.encode_teacher(state)
            r_logits = self.feature_extractor.reward_head(torch.cat([z_t, action], dim=-1))
            reward_pred_loss = soft_ce(r_logits, reward).mean()

            z_t_next = self.feature_extractor.encode_teacher(next_state)
            z_next_pred = self.feature_extractor.next_state_head(torch.cat([z_t, action], dim=-1))
            next_state_pred_loss = F.mse_loss(z_next_pred, z_t_next.detach())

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
            new_action, log_prob, _, _, _ = self.policy_net.evaluate(state, prev_action_t)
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
        # If rep_gradient_steps > update_iterations, do the remaining steps
        # with fresh batches (backwards compat with your config).
        extra_steps = max(0, self.rep_gradient_steps - update_iterations)
        if extra_steps > 0:
            self.feature_extractor.set_student_trainable(True)
            self.feature_extractor.set_teacher_trainable(False)
            for _ in range(extra_steps):
                s, a, r, ns, d, pa = self.replay_buffer.sample(
                    self.rep_batch_size if self.rep_batch_size else self.batch_size
                )
                s_t = torch.FloatTensor(s).to(device)
                a_t = torch.FloatTensor(a).to(device)
                ns_t = torch.FloatTensor(ns).to(device)
                sl, tl = self._train_representation_step(s_t, a_t, ns_t)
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
