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
        ema_tau=0.005,
    ):
        super().__init__()
        self.n_stack = n_stack
        self.ema_tau = ema_tau
        self.encoder_latent_dim = encoder_latent_dim
        self.encoder_hidden_dim = encoder_hidden_dim
        self.teacher_in_dim = observation_dim // n_stack

        input_idxs = np.asarray(input_idxs, dtype=np.int64)
        self.student_in_dim = int(input_idxs.shape[0] * n_stack)
        self.register_buffer("input_idxs", torch.as_tensor(input_idxs, dtype=torch.long))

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
        )

        self.teacher_trunk = nn.Sequential(
            nn.ReLU(),
            nn.Linear(self.encoder_hidden_dim, self.encoder_latent_dim),
        )

        self.student_predictor = nn.Sequential(
            nn.Linear(self.encoder_latent_dim, self.encoder_latent_dim),
            nn.ReLU(),
            nn.Linear(self.encoder_latent_dim, self.encoder_latent_dim),
        )

    def encode_student(self, full_input):

        full_input = full_input.reshape(full_input.shape[0], self.n_stack, -1)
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
        for p in list(self.teacher_trunk.parameters()) + list(self.teacher_adapter.parameters()):
            p.requires_grad_(trainable)

    def set_student_trainable(self, trainable: bool) -> None:
        for p in (
            list(self.student_adapter.parameters())
            + list(self.student_trunk.parameters())
            + list(self.student_predictor.parameters())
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
    def __init__(self, num_inputs, num_actions, hidden_sizes, feature_extractor: StudentTeacherEncoder, log_std_min=-5, log_std_max=2):
        super().__init__()
        if isinstance(hidden_sizes, int):
            hidden_sizes = [hidden_sizes]

        self.feature_extractor = feature_extractor
        self.log_std_min = log_std_min
        self.log_std_max = log_std_max

        layers = []
        input_dim = self.feature_extractor.encoder_latent_dim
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
        features = self.feature_extractor.encode_student(state)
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


        self.feature_extractor = StudentTeacherEncoder(
            observation_dim=state_dim,
            input_idxs=input_idxs,
            n_stack=n_stack,
            encoder_latent_dim=encoder_latent_dim,
            encoder_hidden_dim=encoder_hidden_dim,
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
        )
        self.rep_optimizer = torch.optim.Adam(rep_params, lr=self.rep_lr, weight_decay=self.rep_weight_decay)

        if target_entropy == "auto":
            self.target_entropy = -float(action_dim)
        else:
            self.target_entropy = target_entropy

    def _train_representation(self, gradient_steps: int, batch_size: int) -> float:
        fe = self.feature_extractor
       
        fe.set_student_trainable(True)
        fe.set_teacher_trainable(False)
        fe.student_adapter.train()
        fe.student_trunk.train()
        fe.student_predictor.train()
        fe.teacher_adapter.eval()
        fe.teacher_trunk.eval()

        rep_loss_accum = None
        for _ in range(gradient_steps):

            state, action, reward, next_state, done = self.replay_buffer.sample(batch_size)
            state = torch.FloatTensor(state).to(device)
            next_state = torch.FloatTensor(next_state).to(device)

            z_s = fe.encode_student(state)
            p_s = fe.student_predictor(z_s)
            z_t = fe.encode_teacher(state)

            student_loss = torch.mean((z_t.detach() - p_s) ** 2)

            self.rep_optimizer.zero_grad()
            student_loss.backward()
            self.rep_optimizer.step()
            rep_loss_accum = student_loss.detach() if rep_loss_accum is None else rep_loss_accum + student_loss.detach()

        if rep_loss_accum is None:
            return 0.0
        return (rep_loss_accum / float(gradient_steps)).item()

    def update(self, update_iterations=1):
        critic_loss_accum = None
        actor_loss_accum = None
        #q_value_accum = 0.0
        #target_q_accum = 0.0
        #reward_accum = 0.0
        #alpha_accum = 0.0
        for _ in range(update_iterations):
            state, action, reward, next_state, done = self.replay_buffer.sample(self.batch_size)

            state = torch.FloatTensor(state).to(device)
            next_state = torch.FloatTensor(next_state).to(device)
            action = torch.FloatTensor(action).to(device)
            reward = torch.FloatTensor(reward).unsqueeze(1).to(device)
            done = torch.FloatTensor(np.float32(done)).unsqueeze(1).to(device)

            self.feature_extractor.set_student_trainable(False)
            self.feature_extractor.set_teacher_trainable(True)
            
            # ---- Update critic first ----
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

            critic_loss = F.mse_loss(predicted_q_value1, target_q_value) + F.mse_loss(predicted_q_value2, target_q_value)

            self.soft_q_optimizer.zero_grad(set_to_none=True)
            critic_loss.backward()
            self.soft_q_optimizer.step()
            critic_loss_accum = critic_loss.detach() if critic_loss_accum is None else critic_loss_accum + critic_loss.detach()

            #with torch.no_grad():
            #    q_value_accum += 0.5 * (predicted_q_value1.mean().item() + predicted_q_value2.mean().item())
            #    target_q_accum += target_q_value.mean().item()
            #    reward_accum += reward.mean().item()
            #    alpha_accum += self.alpha.item()
            # ---- Update actor and alpha together (single fresh forward pass) ----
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

            # Soft update the target networks (with delayed frequency)
            self._update_step += 1
            if self._update_step % self.critic_target_update_frequency == 0:
                with torch.no_grad():
                    for p, tp in zip(self.soft_q_net1.parameters(), self.target_soft_q_net1.parameters()):
                        tp.mul_(1 - self.soft_tau).add_(p, alpha=self.soft_tau)
                    for p, tp in zip(self.soft_q_net2.parameters(), self.target_soft_q_net2.parameters()):
                        tp.mul_(1 - self.soft_tau).add_(p, alpha=self.soft_tau)

        if self.rep_gradient_steps > 0:
            rep_batch_size = self.batch_size if self.rep_batch_size is None else self.rep_batch_size
            last_rep_loss = self._train_representation(self.rep_gradient_steps, rep_batch_size)
        else:
            last_rep_loss = 0.0

        if critic_loss_accum is not None:
            self.last_critic_loss = (critic_loss_accum / float(update_iterations)).item()
        else:
            self.last_critic_loss = None
        if actor_loss_accum is not None:
            self.last_actor_loss = (actor_loss_accum / float(update_iterations)).item()
        else:
            self.last_actor_loss = None
        self.last_rep_loss = last_rep_loss
        #self.last_q_value = q_value_accum / max(update_iterations, 1)
        #self.last_target_q = target_q_accum / max(update_iterations, 1)
        #self.last_reward = reward_accum / max(update_iterations, 1)
        #self.last_alpha = alpha_accum / max(update_iterations, 1)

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
            self.writer.add_scalar("loss/representation", self.last_rep_loss, episode_idx)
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
