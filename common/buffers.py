from __future__ import annotations

import math
import random
import numpy as np
import torch

class LiveEpisodeSequenceReplayBuffer:
    """Episode-based replay buffer with **immediate availability** of
    in-progress episodes.

    Instead of waiting for an episode to finish before it becomes
    sampleable, the training loop calls:

        eid = buffer.begin_episode()          # reserve a slot
        buffer.update_episode(eid, ...)       # called every step (or every few steps)
        buffer.finalize_episode(eid)          # mark complete on done

    As soon as the partial episode has >= K transitions (where K =
    ``seq_len``), its sub-sequences appear in the sampling index.

    Each episode is stored **once** and updated in-place — no
    duplicated data, no sampling bias.

    The ``sample`` and ``sample_sequences`` methods are identical in
    semantics to ``EpisodeSequenceReplayBuffer``.
    """

    def __init__(self, capacity: int, seq_len: int = 5):
        self.capacity = capacity          # max transitions (soft limit)
        self.seq_len = seq_len            # K – prediction horizon
        # Storage: list of episode dicts (or None for recycled slots)
        self.episodes: list[dict | None] = []
        self._total_steps = 0
        # Flat sampling index: list of (episode_idx, start_step)
        self._index: list[tuple[int, int]] = []

        # Per-episode bookkeeping for incremental index updates
        # Maps episode list-index -> number of valid sample starts
        # already contributed to self._index.
        self._ep_n_indexed: dict[int, int] = {}

        # Set of episode indices that are still being written to
        self._live_eids: set[int] = set()

    # ── lifecycle ─────────────────────────────────────────────────────

    def begin_episode(self) -> int:
        """Reserve a new slot and return its episode id."""
        eid = len(self.episodes)
        self.episodes.append(None)  # placeholder
        self._ep_n_indexed[eid] = 0
        self._live_eids.add(eid)
        return eid

    def update_episode(
        self,
        eid: int,
        states: np.ndarray,                       # (T+1, obs_dim)  – accumulated so far
        actions: np.ndarray,                      # (T,   act_dim)
        rewards: np.ndarray,                      # (T,)
        dones: np.ndarray,                        # (T,)
        prev_actions: np.ndarray | None = None,   # (T, act_dim), optional
    ):
        """Overwrite the episode data in-place and patch the index.

        The caller passes the *entire* accumulated episode-so-far
        (not just the new step).  Internally we compute how many
        *new* valid sample starts appeared since the last update and
        append only those to ``self._index``.

        ``prev_actions`` is optional and kept only for backward
        compatibility with callers that explicitly track a one-step
        previous-action history.  When omitted, zeros are stored so the
        buffer's sampling outputs keep a consistent shape.
        """
        T = len(rewards)
        old_ep = self.episodes[eid]
        old_T = len(old_ep["rewards"]) if old_ep is not None else 0

        if prev_actions is None:
            prev_actions = np.zeros_like(actions)

        ep = dict(
            states=states,
            actions=actions,
            rewards=rewards,
            dones=dones,
            prev_actions=prev_actions,
        )
        self.episodes[eid] = ep
        self._total_steps += (T - old_T)

        # How many valid starts does this episode now have?
        K = self.seq_len
        n_valid_now = max(0, T - K + 1)
        n_valid_before = self._ep_n_indexed[eid]
        if n_valid_now > n_valid_before:
            for t in range(n_valid_before, n_valid_now):
                self._index.append((eid, t))
            self._ep_n_indexed[eid] = n_valid_now

    def finalize_episode(self, eid: int):
        """Mark an episode as complete.  No data change — just removes
        from the live set so we know it won't grow further."""
        self._live_eids.discard(eid)

    # ── push_episode (batch compat) ──────────────────────────────────

    def push_episode(
        self,
        states: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        dones: np.ndarray,
        prev_actions: np.ndarray | None = None,
    ):
        """One-shot push of a complete episode (same API as
        ``EpisodeSequenceReplayBuffer``).  Useful for flushing
        leftover partial episodes at the end of training.

        ``prev_actions`` is optional; see :meth:`update_episode`.
        """
        eid = self.begin_episode()
        self.update_episode(eid, states, actions, rewards, dones, prev_actions)
        self.finalize_episode(eid)

    # ── sampling ──────────────────────────────────────────────────────

    def sample(self, batch_size):
        """Single-step tuple ``(s, a, r, s', d, prev_a)``."""
        indices = random.sample(self._index, min(batch_size, len(self._index)))
        s_list, a_list, r_list, ns_list, d_list, pa_list = [], [], [], [], [], []
        for ep_i, t in indices:
            ep = self.episodes[ep_i]
            s_list.append(ep["states"][t])
            a_list.append(ep["actions"][t])
            r_list.append(ep["rewards"][t])
            ns_list.append(ep["states"][t + 1])
            d_list.append(ep["dones"][t])
            pa_list.append(ep["prev_actions"][t])
        return (
            np.stack(s_list),
            np.stack(a_list),
            np.array(r_list, dtype=np.float32),
            np.stack(ns_list),
            np.array(d_list, dtype=np.float32),
            np.stack(pa_list),
        )

    def sample_sequences(self, batch_size):
        """Sub-sequences of length ``seq_len`` for multi-step learning.

        Returns dict with keys:
            states       : (B, K+1, obs_dim)
            actions      : (B, K,   act_dim)
            rewards      : (B, K)
            dones        : (B, K)
            prev_actions : (B, act_dim)
        """
        K = self.seq_len
        indices = random.sample(self._index, min(batch_size, len(self._index)))

        s_list, a_list, r_list, d_list, pa_list = [], [], [], [], []
        for ep_i, t in indices:
            ep = self.episodes[ep_i]
            s_list.append(ep["states"][t : t + K + 1])
            a_list.append(ep["actions"][t : t + K])
            r_list.append(ep["rewards"][t : t + K])
            d_list.append(ep["dones"][t : t + K])
            pa_list.append(ep["prev_actions"][t])
        return dict(
            states=np.stack(s_list),
            actions=np.stack(a_list),
            rewards=np.stack(r_list),
            dones=np.stack(d_list),
            prev_actions=np.stack(pa_list),
        )

    def __len__(self):
        return self._total_steps

    def get_length(self):
        return self._total_steps


class ReplayBuffer_actioninclude:
    def __init__(self, capacity):
        self.capacity = capacity
        self.buffer = []
        self.position = 0

    def push(self, state, action, reward, next_state, done, prev_action=None):
        if len(self.buffer) < self.capacity:
            self.buffer.append(None)
        self.buffer[self.position] = (state, action, reward, next_state, done, prev_action)
        self.position = int((self.position + 1) % self.capacity)  # as a ring buffer

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        state, action, reward, next_state, done, prev_action = map(np.stack,
                                                      zip(*batch))  # stack for each element
        return state, action, reward, next_state, done, prev_action

    def __len__(
            self):  # cannot work in multiprocessing case, len(replay_buffer) is not available in proxy of manager!
        return len(self.buffer)

    def get_length(self):
        return len(self.buffer)
    
class ReplayBuffer:
    def __init__(self, capacity):
        self.capacity = capacity
        self.buffer = []
        self.position = 0

    def push(self, state, action, reward, next_state, done):
        if len(self.buffer) < self.capacity:
            self.buffer.append(None)
        self.buffer[self.position] = (state, action, reward, next_state, done)
        self.position = int((self.position + 1) % self.capacity)  # as a ring buffer

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        state, action, reward, next_state, done = map(np.stack,
                                                      zip(*batch))  # stack for each element
        ''' 
        the * serves as unpack: sum(a,b) <=> batch=(a,b), sum(*batch) ;
        zip: a=[1,2], b=[2,3], zip(a,b) => [(1, 2), (2, 3)] ;
        the map serves as mapping the function on each list element: map(square, [2,3]) => [4,9] ;
        np.stack((1,2)) => array([1, 2])
        '''
        return state, action, reward, next_state, done

    def __len__(
            self):  # cannot work in multiprocessing case, len(replay_buffer) is not available in proxy of manager!
        return len(self.buffer)

    def get_length(self):
        return len(self.buffer)

class ReplayBufferPER:
    """ 
    Replay buffer with Prioritized Experience Replay (PER),
    TD error as sampling weights. This is a simple version without sumtree.

    Reference:
    https://github.com/Felhof/DiscreteSAC/blob/main/utilities/ReplayBuffer.py
    """
    def __init__(self, capacity):
        self.capacity = capacity
        self.buffer = []
        self.position = 0
        self.weights = np.zeros(int(capacity))
        self.max_weight = 10**-2
        self.delta = 10**-4

    def push(self, state, action, reward, next_state, done):
        if len(self.buffer) < self.capacity:
            self.buffer.append(None)
        self.buffer[self.position] = (state, action, reward, next_state, done)
        self.weights[self.position] = self.max_weight  # new sample has max weights

        self.position = int((self.position + 1) % self.capacity)  # as a ring buffer

    def sample(self, batch_size):
        set_weights = self.weights[:self.position] + self.delta
        probabilities = set_weights / sum(set_weights)
        self.indices = np.random.choice(range(self.position), batch_size, p=probabilities, replace=False)
        batch = np.array(self.buffer)[list(self.indices)]
        state, action, reward, next_state, done = map(np.stack,
                                                      zip(*batch))  # stack for each element
        ''' 
        the * serves as unpack: sum(a,b) <=> batch=(a,b), sum(*batch) ;
        zip: a=[1,2], b=[2,3], zip(a,b) => [(1, 2), (2, 3)] ;
        the map serves as mapping the function on each list element: map(square, [2,3]) => [4,9] ;
        np.stack((1,2)) => array([1, 2])
        '''
        return state, action, reward, next_state, done

    def update_weights(self, prediction_errors):
        max_error = max(prediction_errors)
        self.max_weight = max(self.max_weight, max_error)
        self.weights[self.indices] = prediction_errors

    def __len__(
            self):  # this is a stupid func! cannot work in multiprocessing case, len(replay_buffer) is not available in proxy of manager!
        return len(self.buffer)

    def get_length(self):
        return len(self.buffer)

class ReplayBufferLSTM:
    """ 
    Replay buffer for agent with LSTM network additionally using previous action, can be used 
    if the hidden states are not stored (arbitrary initialization of lstm for training).
    And each sample contains the whole episode instead of a single step.
    """
    def __init__(self, capacity):
        self.capacity = capacity
        self.buffer = []
        self.position = 0

    def push(self, state, action, last_action, reward, next_state, done):
        if len(self.buffer) < self.capacity:
            self.buffer.append(None)
        self.buffer[self.position] = (state, action, last_action, reward, next_state, done)
        self.position = int((self.position + 1) % self.capacity)  # as a ring buffer

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        state, action, last_action, reward, next_state, done = map(np.stack,
                                                      zip(*batch))  # stack for each element
        ''' 
        the * serves as unpack: sum(a,b) <=> batch=(a,b), sum(*batch) ;
        zip: a=[1,2], b=[2,3], zip(a,b) => [(1, 2), (2, 3)] ;
        the map serves as mapping the function on each list element: map(square, [2,3]) => [4,9] ;
        np.stack((1,2)) => array([1, 2])
        '''
        return state, action, last_action, reward, next_state, done

    def __len__(
            self):  # cannot work in multiprocessing case, len(replay_buffer) is not available in proxy of manager!
        return len(self.buffer)

    def get_length(self):
        return len(self.buffer)

class ReplayBufferLSTM2:
    """ 
    Replay buffer for agent with LSTM network additionally storing previous action, 
    initial input hidden state and output hidden state of LSTM.
    And each sample contains the whole episode instead of a single step.
    'hidden_in' and 'hidden_out' are only the initial hidden state for each episode, for LSTM initialization.

    """
    def __init__(self, capacity):
        self.capacity = capacity
        self.buffer = []
        self.position = 0

    def push(self, hidden_in, hidden_out, state, action, last_action, reward, next_state, done):
        if len(self.buffer) < self.capacity:
            self.buffer.append(None)
        self.buffer[self.position] = (hidden_in, hidden_out, state, action, last_action, reward, next_state, done)
        self.position = int((self.position + 1) % self.capacity)  # as a ring buffer

    def sample(self, batch_size):
        s_lst, a_lst, la_lst, r_lst, ns_lst, hi_lst, ci_lst, ho_lst, co_lst, d_lst=[],[],[],[],[],[],[],[],[],[]
        batch = random.sample(self.buffer, batch_size)
        for sample in batch:
            (h_in, c_in), (h_out, c_out), state, action, last_action, reward, next_state, done = sample
            s_lst.append(state) 
            a_lst.append(action)
            la_lst.append(last_action)
            r_lst.append(reward)
            ns_lst.append(next_state)
            d_lst.append(done)
            hi_lst.append(h_in)  # h_in: (1, batch_size=1, hidden_size)
            ci_lst.append(c_in)
            ho_lst.append(h_out)
            co_lst.append(c_out)
        hi_lst = torch.cat(hi_lst, dim=-2).detach() # cat along the batch dim
        ho_lst = torch.cat(ho_lst, dim=-2).detach()
        ci_lst = torch.cat(ci_lst, dim=-2).detach()
        co_lst = torch.cat(co_lst, dim=-2).detach()

        hidden_in = (hi_lst, ci_lst)
        hidden_out = (ho_lst, co_lst)

        return hidden_in, hidden_out, s_lst, a_lst, la_lst, r_lst, ns_lst, d_lst

    def __len__(
            self):  # cannot work in multiprocessing case, len(replay_buffer) is not available in proxy of manager!
        return len(self.buffer)

    def get_length(self):
        return len(self.buffer)


class ReplayBufferGRU:
    """ 
    Replay buffer for agent with GRU network additionally storing previous action, 
    initial input hidden state and output hidden state of GRU.
    And each sample contains the whole episode instead of a single step.
    'hidden_in' and 'hidden_out' are only the initial hidden state for each episode, for GRU initialization.

    """
    def __init__(self, capacity):
        self.capacity = capacity
        self.buffer = []
        self.position = 0

    def push(self, hidden_in, hidden_out, state, action, last_action, reward, next_state, done):
        if len(self.buffer) < self.capacity:
            self.buffer.append(None)
        self.buffer[self.position] = (hidden_in, hidden_out, state, action, last_action, reward, next_state, done)
        self.position = int((self.position + 1) % self.capacity)  # as a ring buffer

    def sample(self, batch_size):
        s_lst, a_lst, la_lst, r_lst, ns_lst, hi_lst, ho_lst, d_lst=[],[],[],[],[],[],[],[]
        batch = random.sample(self.buffer, batch_size)
        for sample in batch:
            h_in, h_out, state, action, last_action, reward, next_state, done = sample
            s_lst.append(state) 
            a_lst.append(action)
            la_lst.append(last_action)
            r_lst.append(reward)
            ns_lst.append(next_state)
            d_lst.append(done)
            hi_lst.append(h_in)  # h_in: (1, batch_size=1, hidden_size)
            ho_lst.append(h_out)
        hi_lst = torch.cat(hi_lst, dim=-2).detach() # cat along the batch dim
        ho_lst = torch.cat(ho_lst, dim=-2).detach()

        return hi_lst, ho_lst, s_lst, a_lst, la_lst, r_lst, ns_lst, d_lst

    def __len__(
            self):  # cannot work in multiprocessing case, len(replay_buffer) is not available in proxy of manager!
        return len(self.buffer)

    def get_length(self):
        return len(self.buffer)
