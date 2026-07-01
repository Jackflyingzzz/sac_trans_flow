import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import gymnasium as gym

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

        
class SoftQNetwork(nn.Module):
    def __init__(self, num_inputs, num_actions, hidden_sizes):
        super(SoftQNetwork, self).__init__()

        if isinstance(hidden_sizes, int):
            hidden_sizes = [hidden_sizes]

        layers = []
        input_dim = num_inputs + num_actions
        for hidden_dim in hidden_sizes:
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(nn.ReLU())
            input_dim = hidden_dim
        self.mlp = nn.Sequential(*layers)
        self.out = nn.Linear(input_dim, 1)

        self.apply(weight_init)

    def forward(self, state, action):
        x = torch.cat([state, action], 1) # the dim 0 is number of samples
        x = self.mlp(x)
        x = self.out(x)
        return x
        
        
class PolicyNetwork(nn.Module):
    def __init__(self, num_inputs, num_actions, hidden_sizes, log_std_min=-5, log_std_max=2):
        super(PolicyNetwork, self).__init__()

        if isinstance(hidden_sizes, int):
            hidden_sizes = [hidden_sizes]

        self.log_std_min = log_std_min
        self.log_std_max = log_std_max

        layers = []
        input_dim = num_inputs
        for hidden_dim in hidden_sizes:
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(nn.ReLU())
            input_dim = hidden_dim
        self.mlp = nn.Sequential(*layers)

        self.mean_linear = nn.Linear(input_dim, num_actions)
        self.log_std_linear = nn.Linear(input_dim, num_actions)
        self.num_actions = num_actions

        self.apply(weight_init)

    def forward(self, state):
        x = self.mlp(state)
        mean    = self.mean_linear(x)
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


    def sample_action(self,):
        a=torch.FloatTensor(self.num_actions).uniform_(-1, 1)
        return a.numpy()



class SAC_Trainer():
    def __init__(self, replay_buffer, state_dim, action_dim, hidden_sizes, ent_coef="auto_0.01", target_entropy="auto",
                 soft_tau=0.005, gamma=0.99, batch_size=128, learning_rate=1e-4,
                 critic_target_update_frequency=2):
        self.replay_buffer = replay_buffer
        self.critic_target_update_frequency = critic_target_update_frequency
        self._update_step = 0

        self.soft_q_net1 = SoftQNetwork(state_dim, action_dim, hidden_sizes).to(device)
        self.soft_q_net2 = SoftQNetwork(state_dim, action_dim, hidden_sizes).to(device)
        self.target_soft_q_net1 = SoftQNetwork(state_dim, action_dim, hidden_sizes).to(device)
        self.target_soft_q_net2 = SoftQNetwork(state_dim, action_dim, hidden_sizes).to(device)
        self.policy_net = PolicyNetwork(state_dim, action_dim, hidden_sizes).to(device)
        self.log_alpha = None
        self.alpha_optimizer = None
        self.ent_coef = ent_coef
        self.soft_tau = soft_tau
        self.gamma = gamma
        self.batch_size = batch_size
        self.learning_rate = learning_rate

        soft_q_lr = self.learning_rate
        policy_lr = self.learning_rate
        print(soft_q_lr, policy_lr)
        alpha_lr  = 1e-4

        if isinstance(ent_coef, str) and ent_coef.startswith("auto"):
            init_value = 1.0
            if "_" in ent_coef:
                init_value = float(ent_coef.split("_")[1])
                assert init_value > 0.0
            self.log_alpha = torch.log(torch.ones(1, device=device) * init_value).requires_grad_(True)
            self.alpha_optimizer = optim.Adam([self.log_alpha], lr=alpha_lr)

        print('Soft Q Network (1,2): ', self.soft_q_net1)
        print('Policy Network: ', self.policy_net)

        for target_param, param in zip(self.target_soft_q_net1.parameters(), self.soft_q_net1.parameters()):
            target_param.data.copy_(param.data)
        for target_param, param in zip(self.target_soft_q_net2.parameters(), self.soft_q_net2.parameters()):
            target_param.data.copy_(param.data)



        self.soft_q_optimizer = torch.optim.Adam(
            list(self.soft_q_net1.parameters()) + list(self.soft_q_net2.parameters()),
            lr=soft_q_lr
        )
        self.policy_optimizer = optim.Adam(self.policy_net.parameters(), lr=policy_lr)
        

        if target_entropy == "auto":
            self.target_entropy = -float(action_dim)
        else:
            self.target_entropy = target_entropy


    def update(self, update_iterations=1):
        for _ in range(update_iterations):
            state, action, reward, next_state, done = self.replay_buffer.sample(self.batch_size)
            # print('sample:', state, action,  reward, done)

            state      = torch.FloatTensor(state).to(device)
            next_state = torch.FloatTensor(next_state).to(device)
            action     = torch.FloatTensor(action).to(device)
            reward     = torch.FloatTensor(reward).unsqueeze(1).to(device)  # reward is single value, unsqueeze() to add one dim to be [reward] at the sample dim;
            done       = torch.FloatTensor(np.float32(done)).unsqueeze(1).to(device)
            

            # ---- Update critic first ----
            if self.log_alpha is not None:
                self.alpha = torch.exp(self.log_alpha.detach())
            else:
                self.alpha = torch.tensor(float(self.ent_coef), dtype=torch.float32, device=device)

            with torch.no_grad():
                new_next_action, next_log_prob, _, _, _ = self.policy_net.evaluate(next_state)
                target_q_min = torch.min(self.target_soft_q_net1(next_state, new_next_action),self.target_soft_q_net2(next_state, new_next_action))
                target_q_min = target_q_min - self.alpha * next_log_prob
                target_q_value = reward + (1 - done) * self.gamma * target_q_min # if done==1, only reward

            predicted_q_value1 = self.soft_q_net1(state, action)
            predicted_q_value2 = self.soft_q_net2(state, action)

            critic_loss = F.mse_loss(predicted_q_value1, target_q_value) + F.mse_loss(predicted_q_value2, target_q_value)

            self.soft_q_optimizer.zero_grad(set_to_none=True)
            critic_loss.backward()
            self.soft_q_optimizer.step()

            # ---- Update actor and alpha together (single fresh forward pass) ----
            new_action, log_prob, _, _, _ = self.policy_net.evaluate(state)
            predicted_new_q_value = torch.min(self.soft_q_net1(state, new_action),self.soft_q_net2(state, new_action))
            policy_loss = (self.alpha.detach() * log_prob - predicted_new_q_value).mean()

            self.policy_optimizer.zero_grad()
            policy_loss.backward()
            self.policy_optimizer.step()

            if self.log_alpha is not None:
                self.alpha_optimizer.zero_grad()
                alpha_loss = (self.log_alpha.exp() * (-log_prob - self.target_entropy).detach()).mean()
                alpha_loss.backward()
                self.alpha_optimizer.step()
            
        # Soft update the target value net
            self._update_step += 1
            if self._update_step % self.critic_target_update_frequency == 0:
                with torch.no_grad():
                    for p, tp in zip(self.soft_q_net1.parameters(), self.target_soft_q_net1.parameters()):
                        tp.mul_(1 - self.soft_tau).add_(p, alpha=self.soft_tau)
                    for p, tp in zip(self.soft_q_net2.parameters(), self.target_soft_q_net2.parameters()):
                        tp.mul_(1 - self.soft_tau).add_(p, alpha=self.soft_tau)


    def save_model(self, path):
        torch.save(self.soft_q_net1.state_dict(), path+'_q1')
        torch.save(self.soft_q_net2.state_dict(), path+'_q2')
        torch.save(self.policy_net.state_dict(), path+'_policy')

    def load_model(self, path):
        self.soft_q_net1.load_state_dict(torch.load(path+'_q1'))
        self.soft_q_net2.load_state_dict(torch.load(path+'_q2'))
        self.policy_net.load_state_dict(torch.load(path+'_policy'))

        self.soft_q_net1.eval()
        self.soft_q_net2.eval()
        self.policy_net.eval()
