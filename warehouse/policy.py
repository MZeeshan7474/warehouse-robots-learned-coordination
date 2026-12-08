"""A small actor-critic network written in plain NumPy.

Copyright (c) 2026 Muhammad Zeeshan Younas

Two multilayer perceptrons (policy and value) with tanh units. Forward pass,
backpropagation and the Adam optimiser are written out by hand, so the project
needs no deep learning library and the trained weights are one small .npz file.
"""
from __future__ import annotations

import numpy as np


class MLP:
    def __init__(self, sizes, rng, out_scale=0.01):
        self.W, self.b = [], []
        for k, (a, c) in enumerate(zip(sizes[:-1], sizes[1:])):
            scale = out_scale if k == len(sizes) - 2 else np.sqrt(2.0 / (a + c))
            self.W.append((rng.standard_normal((a, c)) * scale).astype(np.float32))
            self.b.append(np.zeros(c, dtype=np.float32))

    def forward(self, x, cache=False):
        hs = [x]
        for k in range(len(self.W)):
            x = x @ self.W[k] + self.b[k]
            if k < len(self.W) - 1:
                x = np.tanh(x)
            hs.append(x)
        return (x, hs) if cache else x

    def backward(self, hs, grad_out):
        """Gradients of the loss with respect to every weight and bias."""
        gW, gb = [None] * len(self.W), [None] * len(self.W)
        g = grad_out
        for k in reversed(range(len(self.W))):
            gW[k] = hs[k].T @ g
            gb[k] = g.sum(0)
            if k > 0:
                g = (g @ self.W[k].T) * (1.0 - hs[k] ** 2)
        return gW + gb

    def params(self):
        return self.W + self.b


class Adam:
    def __init__(self, params, lr=3e-4):
        self.p, self.lr, self.t = params, lr, 0
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]

    def step(self, grads, max_norm=0.5):
        norm = np.sqrt(sum(float((g * g).sum()) for g in grads))
        scale = min(1.0, max_norm / (norm + 1e-8))
        self.t += 1
        for p, g, m, v in zip(self.p, grads, self.m, self.v):
            g = g * scale
            m *= 0.9
            m += 0.1 * g
            v *= 0.999
            v += 0.001 * g * g
            mh = m / (1 - 0.9 ** self.t)
            vh = v / (1 - 0.999 ** self.t)
            p -= self.lr * mh / (np.sqrt(vh) + 1e-8)


def log_softmax(z):
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


class ActorCritic:
    def __init__(self, obs_dim, n_actions, hidden=64, seed=0):
        rng = np.random.default_rng(seed)
        self.actor = MLP([obs_dim, hidden, hidden, n_actions], rng, 0.01)
        self.critic = MLP([obs_dim, hidden, hidden, 1], rng, 1.0)
        self.actor.b[-1][0] = 2.0   # start close to "follow the path"

    def act(self, obs, rng, greedy=False):
        logp = log_softmax(self.actor.forward(obs))
        if greedy:
            a = logp.argmax(1)
        else:
            u = rng.random((obs.shape[0], 1))
            a = (np.exp(logp).cumsum(1) < u).sum(1).clip(0, logp.shape[1] - 1)
        return a, logp[np.arange(len(a)), a]

    def value(self, obs):
        return self.critic.forward(obs)[:, 0]

    def get_weights(self):
        return [p.copy() for p in self.actor.params() + self.critic.params()]

    def set_weights(self, weights):
        for p, w in zip(self.actor.params() + self.critic.params(), weights):
            p[...] = w

    def save(self, path):
        np.savez(path, *self.get_weights())

    @classmethod
    def load(cls, path, obs_dim, n_actions, hidden=64):
        model = cls(obs_dim, n_actions, hidden)
        data = np.load(path)
        model.set_weights([data[k] for k in data.files])
        return model
