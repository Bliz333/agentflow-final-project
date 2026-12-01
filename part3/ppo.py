"""The week 7 PPO on the five week 5 environments, unchanged, except that it also saves the final
policy of every run (week 7 saved only the returns). Same code, settings and seeds, so it reproduces
the week 7 numbers; writes checkpoints/ppo.pt. About 15 minutes on 24 CPU threads for the five,
20 more for HalfCheetah, Part 3's sixth environment.

    python ppo.py [CartPole LunarLander ...]   # default: all"""
import math
import multiprocessing as mp
import os
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, TypeAlias

import gymnasium as gym
import numpy as np
import numpy.typing as npt
import torch
from torch import Tensor

Returns: TypeAlias = npt.NDArray[np.float64]  # [runs, episodes]: total reward of every episode

RUNS: Final[int] = 100           # independent runs per environment, as in weeks 5 and 7
RUNS_PER_BATCH: Final[int] = 10  # runs trained together in one process
WORKERS: Final[int] = os.cpu_count() or 1
CHECKPOINTS: Final[Path] = Path(__file__).resolve().parent / "checkpoints"


class MLPs(torch.nn.Module):
    """`runs` independent multilayer perceptrons with the same layer sizes, stored as stacked
    weight tensors so that one batched matrix multiply per layer evaluates all of them."""

    def __init__(self, runs: int, sizes: Sequence[int], output_scale: float, generator: torch.Generator) -> None:
        super().__init__()
        self.weights = torch.nn.ParameterList()
        self.biases = torch.nn.ParameterList()
        for layer, (n_in, n_out) in enumerate(zip(sizes[:-1], sizes[1:])):
            bound = 1.0 / math.sqrt(n_in)  # the default initialisation of torch.nn.Linear
            if layer == len(sizes) - 2:
                bound *= output_scale
            self.weights.append(torch.nn.Parameter((torch.rand(runs, n_in, n_out, generator=generator) * 2 - 1) * bound))
            self.biases.append(torch.nn.Parameter((torch.rand(runs, 1, n_out, generator=generator) * 2 - 1) * bound))

    def forward(self, x: Tensor) -> Tensor:
        """x: [runs, inputs] -> [runs, outputs], or [runs, batch, inputs] -> [runs, batch, outputs]"""
        single = x.dim() == 2
        if single:
            x = x[:, None, :]
        for layer, (w, b) in enumerate(zip(self.weights, self.biases)):
            x = torch.baddbmm(b, x, w)
            if layer < len(self.weights) - 1:
                x = torch.tanh(x)
        return x[:, 0, :] if single else x


class Policy:
    """pi(a | s, theta) of every run: softmax over action preferences (discrete actions) or a
    Gaussian with state-dependent mean and standard deviation (continuous actions)."""

    def __init__(self, space: gym.Space, runs: int, features: int, hidden: Sequence[int], generator: torch.Generator) -> None:
        self.discrete = isinstance(space, gym.spaces.Discrete)
        self.n = int(space.n) if self.discrete else int(space.shape[0])
        outputs = self.n if self.discrete else 2 * self.n
        self.net = MLPs(runs, [features, *hidden, outputs], 0.01, generator)
        self.generator = generator
        self.diverged = np.zeros(runs, dtype=bool)  # runs whose weights have become inf / NaN

    def sample(self, x: Tensor) -> Tensor:
        """A ~ pi(. | S, theta) for every run (x: [runs, features]). A diverged run acts at random."""
        with torch.no_grad():
            out = self.net(x)
            if self.discrete:
                probs = torch.softmax(out, dim=-1)
                bad = ~torch.isfinite(probs).all(dim=-1)
                probs[bad] = 1.0 / self.n
                actions = torch.multinomial(probs, 1, generator=self.generator)[:, 0]
            else:
                noise = torch.randn(out.shape[0], self.n, generator=self.generator)
                actions = out[:, : self.n] + out[:, self.n :].exp() * noise
                bad = ~torch.isfinite(actions).all(dim=-1)
                actions[bad] = noise[bad]
        self.diverged |= bad.numpy()
        return actions

    def log_prob_entropy(self, x: Tensor, actions: Tensor) -> tuple[Tensor, Tensor]:
        """ln pi(A | S, theta) and the entropy of pi(. | S, theta), for any leading batch shape."""
        out = self.net(x)
        if self.discrete:
            log_p = torch.log_softmax(out, dim=-1)
            return log_p.gather(-1, actions[..., None])[..., 0], -(log_p.exp() * log_p).sum(dim=-1)
        mean, log_std = out[..., : self.n], out[..., self.n :]
        z = (actions - mean) / log_std.exp()
        log_prob = (-0.5 * z**2 - log_std - 0.5 * math.log(2 * math.pi)).sum(dim=-1)
        return log_prob, (log_std + 0.5 * math.log(2 * math.pi * math.e)).sum(dim=-1)


@dataclass(frozen=True)
class PPOSettings:
    n_steps: int          # time steps per run collected before each update
    epochs: int           # passes over each batch
    minibatch: int        # time steps per minibatch
    lr: float = 3e-4      # Adam step size
    clip: float = 0.2     # epsilon
    lam: float = 0.95     # GAE lambda
    value_coef: float = 0.5
    entropy_coef: float = 0.0


@dataclass(frozen=True)
class EnvSpec:
    env_id: str
    features: Callable[[Any], npt.NDArray[np.float32]]  # observation -> network input x(s), as in week 5
    n_features: int
    hidden: tuple[int, ...]
    gamma: float
    episodes: int
    ppo: PPOSettings
    make_kwargs: dict[str, Any] = field(default_factory=dict)
    runs: int = RUNS

    def make(self) -> gym.Env:
        return gym.make(self.env_id, disable_env_checker=True, **self.make_kwargs)


def scaled(scale: Sequence[float]) -> Callable[[Any], npt.NDArray[np.float32]]:
    s = np.asarray(scale, dtype=np.float32)
    return lambda obs: np.asarray(obs, dtype=np.float32) / s


def one_hot(*sizes: int) -> Callable[[Any], npt.NDArray[np.float32]]:
    """One-hot code of a Discrete observation, or concatenated one-hot codes of a Tuple of them."""
    offsets = np.cumsum((0, *sizes[:-1]))

    def encode(obs: Any) -> npt.NDArray[np.float32]:
        x = np.zeros(sum(sizes), dtype=np.float32)
        x[offsets + np.atleast_1d(np.asarray(obs, dtype=np.int64))] = 1.0
        return x

    return encode


DISCRETE_PPO: Final[PPOSettings] = PPOSettings(n_steps=512, epochs=4, minibatch=64, entropy_coef=0.01)

ENVS: Final[dict[str, EnvSpec]] = {
    "CartPole": EnvSpec(
        "CartPole-v1", scaled([2.4, 3.0, 0.21, 3.0]), 4, (64,), 0.99, 1000,
        PPOSettings(n_steps=512, epochs=4, minibatch=64, lr=2.5e-4, entropy_coef=0.01)),
    "LunarLander": EnvSpec(
        "LunarLander-v3", scaled([1.0] * 8), 8, (128,), 0.99, 500,
        PPOSettings(n_steps=1024, epochs=4, minibatch=64, entropy_coef=0.01)),
    "InvertedPendulum": EnvSpec(
        "InvertedPendulum-v5", scaled([1.0] * 4), 4, (64,), 0.99, 1000,
        PPOSettings(n_steps=512, epochs=10, minibatch=64)),
    "CliffWalking": EnvSpec(
        "CliffWalking-v1", one_hot(48), 48, (32,), 1.0, 1000, DISCRETE_PPO, make_kwargs={"max_episode_steps": 200}),
    "Blackjack": EnvSpec(
        "Blackjack-v1", one_hot(32, 11, 2), 45, (32,), 1.0, 50_000, DISCRETE_PPO),
    # Part 3's sixth environment (not in weeks 5 and 7): 1,000 episodes of 1,000 steps = the usual 1M-step
    # MuJoCo budget, the usual PPO settings for it, 10 seeds (the blog takes the best of 3 to 10)
    "HalfCheetah": EnvSpec(
        "HalfCheetah-v5", scaled([1.0] * 17), 17, (64,), 0.99, 1000,
        PPOSettings(n_steps=2048, epochs=10, minibatch=64), runs=10),
}

Weights: TypeAlias = dict[str, Tensor]  # W1, b1, W2, b2 of every run, each [runs, ...]


def ppo_train(name: str, runs: int, seed: int) -> tuple[Returns, Weights]:
    """Train `runs` independent PPO agents on ENVS[name] until every run has finished
    ENVS[name].episodes episodes; returns the total reward of those episodes, [runs, episodes],
    and the final policy weights."""
    torch.set_num_threads(1)
    spec, cfg = ENVS[name], ENVS[name].ppo
    generator = torch.Generator().manual_seed(seed)
    envs = [spec.make() for _ in range(runs)]
    space = envs[0].action_space
    pi = Policy(space, runs, spec.n_features, spec.hidden, generator)
    v = MLPs(runs, [spec.n_features, *spec.hidden, 1], 1.0, generator)
    optimizer = torch.optim.Adam([*pi.net.parameters(), *v.parameters()], lr=cfg.lr, eps=1e-5)

    def features(observations: Sequence[Any]) -> Tensor:
        return torch.as_tensor(np.stack([spec.features(o) for o in observations]), dtype=torch.float32)

    observations = [env.reset(seed=seed * 10_007 + r)[0] for r, env in enumerate(envs)]
    episode_totals = np.zeros(runs)
    finished: list[list[float]] = [[] for _ in range(runs)]
    n = cfg.n_steps
    while min(len(f) for f in finished) < spec.episodes:
        # 1. Run the old policy for n_steps time steps in every run
        X = torch.zeros(runs, n, spec.n_features)
        A = torch.zeros(runs, n, dtype=torch.long) if pi.discrete else torch.zeros(runs, n, pi.n)
        rewards = torch.zeros(runs, n)
        terminal = torch.zeros(runs, n)
        ended = torch.zeros(runs, n)
        next_X = torch.zeros(runs, n, spec.n_features)  # S_{t+1}; the final state if the episode ended
        for t in range(n):
            x = features(observations)
            a = pi.sample(x)
            X[:, t], A[:, t] = x, a
            for r, env in enumerate(envs):
                action = int(a[r]) if pi.discrete else np.clip(a[r].numpy(), space.low, space.high)
                obs, reward, term, trunc, _ = env.step(action)
                rewards[r, t], terminal[r, t], ended[r, t] = reward, term, term or trunc
                next_X[r, t] = torch.as_tensor(spec.features(obs))
                episode_totals[r] += reward
                if term or trunc:
                    finished[r].append(episode_totals[r])
                    episode_totals[r] = 0.0
                    obs = env.reset()[0]
                observations[r] = obs
        # 2. Advantages (GAE) and value targets with the old networks
        with torch.no_grad():
            old_log_prob, _ = pi.log_prob_entropy(X, A)
            values = v(X)[..., 0]
            next_values = v(next_X)[..., 0] * (1.0 - terminal)
            deltas = rewards + spec.gamma * next_values - values
            advantages = torch.zeros_like(deltas)
            gae = torch.zeros(runs)
            for t in reversed(range(n)):
                gae = deltas[:, t] + spec.gamma * cfg.lam * (1.0 - ended[:, t]) * gae
                advantages[:, t] = gae
            targets = advantages + values
        # 3. Several epochs of minibatch updates of the clipped objective
        for _ in range(cfg.epochs):
            order = torch.randperm(n, generator=generator)
            for start in range(0, n, cfg.minibatch):
                idx = order[start : start + cfg.minibatch]
                log_prob, entropy = pi.log_prob_entropy(X[:, idx], A[:, idx])
                ratio = (log_prob - old_log_prob[:, idx]).exp()
                adv = advantages[:, idx]
                adv = (adv - adv.mean(dim=1, keepdim=True)) / (adv.std(dim=1, keepdim=True) + 1e-8)
                clipped = torch.minimum(ratio * adv, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * adv)
                value_loss = 0.5 * (v(X[:, idx])[..., 0] - targets[:, idx]) ** 2
                per_run = (-clipped + cfg.value_coef * value_loss - cfg.entropy_coef * entropy).mean(dim=1)
                optimizer.zero_grad()
                per_run.sum().backward()
                optimizer.step()
    returns = np.array([f[: spec.episodes] for f in finished])
    returns[pi.diverged] = np.nan  # a run that diverged is reported as diverged, not plotted
    (w1, w2), (b1, b2) = pi.net.weights, pi.net.biases
    return returns, {"W1": w1.detach(), "b1": b1.detach()[:, 0], "W2": w2.detach(), "b2": b2.detach()[:, 0]}


def _ppo_job(job: tuple[str, int, int]) -> tuple[tuple[str, int], tuple[Returns, Weights]]:
    name, seed, runs = job
    return (name, seed), ppo_train(name, runs, seed)


def main(names: list[str]) -> None:
    """All PPO runs of the given environments, RUNS_PER_BATCH runs per process, on all CPU cores."""
    jobs = [(name, int(chunk[0]), len(chunk)) for name in names
            for chunk in np.array_split(np.arange(ENVS[name].runs), math.ceil(ENVS[name].runs / RUNS_PER_BATCH))]
    started = time.perf_counter()
    results = {}
    with mp.get_context("fork").Pool(min(WORKERS, len(jobs))) as pool:
        for done, (key, result) in enumerate(pool.imap_unordered(_ppo_job, jobs), 1):
            results[key] = result
            if done % max(1, len(jobs) // 10) == 0 or done == len(jobs):
                print(f"  {done}/{len(jobs)} batches done after {time.perf_counter() - started:.0f} s", flush=True)
    path = CHECKPOINTS / "ppo.pt"
    checkpoints = torch.load(path) if path.exists() else {}
    for name in names:
        parts = [results[(n, s)] for n, s, _ in jobs if n == name]
        returns = np.concatenate([r for r, _ in parts])
        checkpoints[name] = {k: torch.cat([w[k] for _, w in parts]) for k in ("W1", "b1", "W2", "b2")}
        last = returns[:, -returns.shape[1] // 10 :]
        print(f"{ENVS[name].env_id}: mean over the last 10 % of the episodes {np.nanmean(last):.3f}, "
              f"diverged runs {int(np.isnan(returns[:, 0]).sum())} of {ENVS[name].runs}")
    CHECKPOINTS.mkdir(exist_ok=True)
    torch.save(checkpoints, path)


if __name__ == "__main__":
    main(sys.argv[1:] or list(ENVS))
