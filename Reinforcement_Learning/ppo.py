"""Gymnasium grammar environment and shared Transformer for SB3 Maskable PPO."""
from __future__ import annotations

import hashlib

import gymnasium as gym
import numpy as np
import torch
from sb3_contrib import MaskablePPO
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from torch import nn


class FormulaEnv(gym.Env):
    def __init__(self, grammar, pool, emit=None, schedule=None):
        self.grammar = grammar
        self.pool = pool
        self.emit = emit
        # Optional per-episode task scheduler; StructuredEnv overrides reset to
        # keep template selection visible in the observation.
        self.schedule = schedule
        self.action_space = gym.spaces.Discrete(len(grammar.actions))
        self.observation_space = gym.spaces.Box(
            low=0, high=grammar.beg_id, shape=(grammar.max_tokens + 2,), dtype=np.int32
        )
        self.token_steps = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.tokens = [self.grammar.beg_id]
        self.stack = []
        self.ended = False
        return self._observation(), {}

    def _observation(self):
        obs = np.full(self.observation_space.shape, self.grammar.pad_id, dtype=np.int32)
        obs[:len(self.tokens)] = self.tokens
        return obs

    def action_masks(self):
        if self.grammar.completion_mask:
            remaining = self.grammar.max_tokens - (len(self.tokens) - 1)
            return self.grammar.mask(self.stack, remaining=remaining)
        return self.grammar.mask(self.stack)

    def step(self, action):
        if self.ended or not self.action_space.contains(action) or not self.action_masks()[action]:
            raise ValueError(f"illegal action {action}, tokens={self.tokens}")
        self.token_steps += 1
        self.tokens.append(int(action))
        self.grammar.push(self.stack, action)
        self.ended = action == 0 or len(self.tokens) - 1 == self.grammar.max_tokens
        if not self.ended:
            return self._observation(), 0.0, False, False, {}
        if self.grammar.is_complete(self.stack):
            info = self.pool.propose(self.stack[0])
        else:
            info = {"reason": "length_incomplete", "reward": -1.0, "formula": None}
        info.update(token_step=self.token_steps, action_ids=self.tokens[1:],
                    end="sep" if action == 0 else "length")
        if self.emit is not None:
            self.emit(info)
        return self._observation(), float(info["reward"]), True, False, info


class TokenTransformer(BaseFeaturesExtractor):
    def __init__(self, observation_space, *, pad_id, d_model, heads, ffn, layers, dropout):
        super().__init__(observation_space, features_dim=d_model)
        self.pad_id = pad_id
        self.embedding = nn.Embedding(pad_id + 2, d_model, padding_idx=pad_id)
        self.position = nn.Embedding(observation_space.shape[0], d_model)
        layer = nn.TransformerEncoderLayer(d_model, heads, ffn, dropout=dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)

    def forward(self, observations):
        tokens = observations.long()
        occupied = tokens != self.pad_id
        lengths = occupied.sum(dim=1)
        # Crop fully padded columns shared by each batch.
        tokens = tokens[:, :int(lengths.max())]
        positions = torch.arange(tokens.shape[1], device=tokens.device)
        embedded = self.embedding(tokens) + self.position(positions)
        encoded = self.encoder(embedded, src_key_padding_mask=tokens == self.pad_id)
        return encoded[torch.arange(len(tokens), device=tokens.device), lengths - 1]


def build_model(env, config, seed):
    torch.set_num_threads(config["torch_threads"])
    n_steps = min(config["ppo"]["n_steps"], config["steps"])
    params = {**config["ppo"], "n_steps": n_steps, "batch_size": min(config["ppo"]["batch_size"], n_steps)}
    return MaskablePPO(
        "MlpPolicy", env, seed=seed, device="cpu", verbose=0, **params,
        policy_kwargs={
            "features_extractor_class": TokenTransformer,
            "features_extractor_kwargs": {"pad_id": env.grammar.pad_id, **config["transformer"]},
            "net_arch": {"pi": [64, 64], "vf": [64, 64]},
            "share_features_extractor": True,
            "activation_fn": nn.Tanh,
            "ortho_init": False,
        },
    )


def learn_rollout(model, size, batch_size):
    if size < 2:
        raise ValueError("a PPO rollout requires at least two steps")
    # SB3 rounds the requested total up to a full rollout by default.
    # Resize just the final rollout buffer to enforce the same exact budget in both arms.
    if size != model.n_steps:
        model.n_steps = size
        model.rollout_buffer = model.rollout_buffer_class(
            size, model.observation_space, model.action_space, model.device, gamma=model.gamma,
            gae_lambda=model.gae_lambda, n_envs=model.n_envs, **model.rollout_buffer_kwargs)
    model.batch_size = min(size, batch_size)
    if size % model.batch_size == 1:
        # Avoid singleton advantage normalization at the end of a rollout.
        model.batch_size = size
    before = model.num_timesteps
    model.learn(total_timesteps=size, reset_num_timesteps=False, log_interval=None)
    if model.num_timesteps - before != size:
        raise RuntimeError("PPO token budget mismatch")


def parameter_hash(model):
    h = hashlib.sha256()
    for name, value in model.policy.named_parameters():
        h.update(name.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def random_rollout(env, rng, size, obs=None):
    if obs is None:
        obs, _ = env.reset()
    for _ in range(size):
        action = int(rng.choice(np.flatnonzero(env.action_masks())))
        obs, _, done, _, _ = env.step(action)
        if done:
            obs, _ = env.reset()
    return obs
