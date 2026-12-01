"""Scores PPO's networks and the written ones the same way: the mean total reward over 1,000 episodes
(100,000 for Blackjack, whose returns of -1/0/+1 need them), every action sampled from the network.

    python score.py                 # every environment that has a written network in networks/
PPO: the best of the first 10 seeds (the blog takes the best of 3 to 10), picked on a tenth as many other
episodes (100; 10,000 for Blackjack)."""
import json
import multiprocessing as mp
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

from ppo import CHECKPOINTS, ENVS

HERE = Path(__file__).resolve().parent
EPISODES = {"Blackjack": 100_000}  # the others: 1,000, as in the blog
SEEDS = 10                         # PPO seeds the best one is picked from
PICK, TEST = 1, 2                  # episode seeds of the pick and of the final score (the same for every network)


def act(net: dict[str, np.ndarray], x: np.ndarray, space: gym.Space, rng: np.random.Generator):
    """h = tanh(x W1 + b1), out = h W2 + b2: softmax over the actions, or the mean and log standard
    deviation of a Gaussian (clipped to the action bounds), as the week 7 Policy."""
    out = np.tanh(x @ net["W1"] + net["b1"]) @ net["W2"] + net["b2"]
    if isinstance(space, gym.spaces.Discrete):
        p = np.exp(out - out.max())
        return int(rng.choice(len(p), p=p / p.sum()))
    n = space.shape[0]
    return np.clip(out[:n] + np.exp(out[n:]) * rng.standard_normal(n), space.low, space.high)


def returns(env: gym.Env, features, net: dict[str, np.ndarray], episodes: int, seed: int) -> np.ndarray:
    """The total reward of each of `episodes` episodes; episode e starts from reset(seed=seed * 1_000_003 + e)."""
    rng = np.random.default_rng(seed)
    totals = np.zeros(episodes)
    for e in range(episodes):
        obs, done = env.reset(seed=seed * 1_000_003 + e)[0], False
        while not done:
            obs, reward, term, trunc, _ = env.step(act(net, features(obs), env.action_space, rng))
            totals[e] += reward
            done = term or trunc
    return totals


def ppo_net(checkpoint: dict, run: int) -> dict[str, np.ndarray]:
    return {k: checkpoint[k][run].double().numpy() for k in ("W1", "b1", "W2", "b2")}


def _job(job):
    name, net, episodes, seed = job
    return returns(ENVS[name].make(), ENVS[name].features, net, episodes, seed)


def summary(r: np.ndarray) -> dict[str, float]:
    return {"mean": float(r.mean()), "se": float(r.std(ddof=1) / np.sqrt(len(r))), "episodes": len(r)}


def main(names: list[str]) -> None:
    out, checkpoints = {}, torch.load(CHECKPOINTS / "ppo.pt")
    with mp.get_context("fork").Pool() as pool:
        for name in names:
            written = dict(np.load(HERE / "networks" / f"{name}.npz"))
            episodes = EPISODES.get(name, 1000)
            nets = [ppo_net(checkpoints[name], run) for run in range(SEEDS)]
            finite = [run for run, net in enumerate(nets) if all(np.isfinite(w).all() for w in net.values())]
            picks = pool.map(_job, [(name, nets[run], 100 * episodes // 1000, PICK) for run in finite])
            best = finite[int(np.argmax([p.mean() for p in picks]))]
            ppo, wsp = pool.map(_job, [(name, nets[best], episodes, TEST), (name, written, episodes, TEST)])
            out[name] = {"ppo": {**summary(ppo), "seed": best}, "written": summary(wsp)}
            print(f"{ENVS[name].env_id}: PPO (seed {best}) {ppo.mean():.3f} ± {summary(ppo)['se']:.3f}, "
                  f"written {wsp.mean():.3f} ± {summary(wsp)['se']:.3f}", flush=True)
    path = HERE / "results" / "scores.json"
    path.parent.mkdir(exist_ok=True)
    old = json.loads(path.read_text()) if path.exists() else {}
    path.write_text(json.dumps({**old, **out}, indent=1) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:] or [p.stem for p in sorted((HERE / "networks").glob("*.npz"))])
