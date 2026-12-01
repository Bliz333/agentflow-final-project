"""The training and evaluation tasks of the weight-space-programming trainer (trainer.py), and its reward.

A task is a game plus the network the model must write for it from scratch, in the prompt of
experiment 5 (write.py). The reward of a reply is the written network's score, normalised:
    (score - score of the zero network) / (reference - score of the zero network), clipped to [-1, 1],
and -1 if the reply has no readable edits block.

train (2,000 tasks), from families the evaluation does not use, with the input layout and the network
randomised so that a task cannot be solved by recalling a network:
  - FrozenLake-v1 on a random map (4x4 to 8x8, slippery or not), one-hot input; reference: the optimum,
    by value iteration over the time limit
  - Acrobot-v1, MountainCar-v0, MountainCarContinuous-v0, Pendulum-v1 with the observation permuted and
    rescaled; reference: Gymnasium's "solved" threshold (-100, -110, 90; -200 for Pendulum, which has none)
  every task with a hidden layer of 16, 32 or 64 tanh units
eval:
  - in distribution: 100 new tasks of the same families (other seeds, none equal to a training task):
    has it learnt the skill?
  - out of distribution: the five week 5 environments exactly as in write.py, never trained on (Part 3,
    deliverable 1), scored on 1,000 episodes (Blackjack 100,000) as their prompts say: does it transfer?
    Reference: the week 5 optimum or threshold.

    python tasks.py   # writes data/train.jsonl and data/eval.jsonl
"""
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium.envs.toy_text.frozen_lake import generate_random_map

import score
import write
from ppo import ENVS, one_hot

HERE = Path(__file__).resolve().parent
EPISODES = 8  # episodes per reply during training

CLASSIC = {  # env id: (rules, observation names, action names or None if continuous, reference)
    "Acrobot-v1": (
        "Acrobot-v1 from Gymnasium. Two links hang in a chain from a fixed pivot; only the joint between them "
        "is actuated. The goal is to swing the free end above a line one link length above the pivot: the "
        "reward is -1 for every step until it gets there, when the episode ends; it is cut off after 500 steps.",
        ["cos of the first link's angle", "sin of the first link's angle", "cos of the second link's angle "
         "relative to the first", "sin of the same angle", "angular velocity of the first link",
         "angular velocity of the second link"],
        ["torque -1 on the joint", "no torque", "torque +1"], -100.0),
    "MountainCar-v0": (
        "MountainCar-v0 from Gymnasium. A car in a valley must reach the flag on top of the right hill "
        "(position 0.5 or more); its engine is too weak to drive straight up, so it has to build momentum. "
        "The reward is -1 for every step; the episode ends at the flag and is cut off after 200 steps.",
        ["position of the car", "velocity of the car"],
        ["accelerate to the left", "do not accelerate", "accelerate to the right"], -110.0),
    "MountainCarContinuous-v0": (
        "MountainCarContinuous-v0 from Gymnasium. A car in a valley must reach the flag on top of the right "
        "hill (position 0.45 or more); its engine is too weak to drive straight up, so it has to build "
        "momentum. The action is a force in [-1, 1]; the reward is -0.1 * force^2 for every step and +100 "
        "at the flag, where the episode ends; it is cut off after 999 steps.",
        ["position of the car", "velocity of the car"], None, 90.0),
    "Pendulum-v1": (
        "Pendulum-v1 from Gymnasium. A pendulum on a pivot starts at a random angle and must be swung up and "
        "kept upright with a torque in [-2, 2]. The reward for every step is -(theta^2 + 0.1 * theta_dot^2 + "
        "0.001 * torque^2), with theta in [-pi, pi] and 0 upright; an episode lasts 200 steps.",
        ["cos of the angle (1 upright)", "sin of the angle", "angular velocity"], None, -200.0),
}
SOURCES = {"Acrobot-v1": "classic_control/acrobot.py", "MountainCar-v0": "classic_control/mountain_car.py",
           "MountainCarContinuous-v0": "classic_control/continuous_mountain_car.py",
           "Pendulum-v1": "classic_control/pendulum.py", "FrozenLake-v1": "toy_text/frozen_lake.py"}
WEEK5_REFERENCE = {"CartPole": 500.0, "LunarLander": 200.0, "InvertedPendulum": 1000.0,
                   "CliffWalking": -13.0, "Blackjack": -0.043}  # the dashed lines of the week 5 charts


def make(task: dict) -> gym.Env:
    if task["family"] == "week5":
        return ENVS[task["name"]].make()
    return gym.make(task["env_id"], disable_env_checker=True, **task.get("kwargs", {}))


def features(task: dict):
    if task["family"] == "week5":
        return ENVS[task["name"]].features
    if task["family"] == "frozenlake":
        return one_hot(len(task["kwargs"]["desc"]) ** 2)
    perm, scale = np.array(task["perm"]), np.array(task["scale"])
    return lambda obs: np.asarray(obs, dtype=np.float64)[perm] / scale


def shapes(task: dict) -> dict[str, tuple[int, ...]]:
    if task["family"] == "week5":
        return write.shapes(task["name"])
    space, n_in = make(task).action_space, (len(task["perm"]) if "perm" in task else len(task["kwargs"]["desc"]) ** 2)
    n_out = int(space.n) if isinstance(space, gym.spaces.Discrete) else 2 * space.shape[0]
    return {"W1": (n_in, task["hidden"]), "b1": (task["hidden"],), "W2": (task["hidden"], n_out), "b2": (n_out,)}


def prompt(task: dict) -> str:
    if task["family"] == "week5":
        return write.prompt(task["name"])
    s, steps = shapes(task), make(task).spec.max_episode_steps
    if task["family"] == "frozenlake":
        desc, n = task["kwargs"]["desc"], len(task["kwargs"]["desc"])
        slip = ("The ice is slippery: the player moves in the intended direction with probability 1/3 and in "
                "each of the two perpendicular directions with probability 1/3." if task["kwargs"]["is_slippery"]
                else "The ice is not slippery: every move goes where it is meant to.")
        game = (f"FrozenLake-v1 from Gymnasium on this {n} x {n} map (rows 0 top to {n - 1} bottom, columns 0 left "
                f"to {n - 1} right; S start, F frozen, H hole, G goal):\n" + "\n".join(desc) + "\nThe player "
                f"starts at S and must reach G without falling into a hole. {slip} The reward is 1 at the goal and "
                f"0 otherwise; the episode ends at the goal or in a hole and is cut off after {steps} steps.\n"
                "Actions: 0 left, 1 down, 2 right, 3 up (moving into the edge of the map leaves the player in place).")
        inputs = (f"THE INPUT ({n * n} numbers, each 0 or 1): a one-hot code of the player's cell: input i = row * {n} "
                  "+ column is 1 for the player's cell and every other input is 0.")
        actions = ["left", "down", "right", "up"]
    else:
        rules, names, actions, _ = CLASSIC[task["env_id"]]
        game = rules + ("\nActions: " + ", ".join(f"{i} {a}" for i, a in enumerate(actions)) + "." if actions else "")
        inputs = (f"THE INPUT ({len(task['perm'])} numbers): " + ", ".join(
            f"input {i} = {names[p]} / {scale:g}" for i, (p, scale) in enumerate(zip(task["perm"], task["scale"]))) + ".")
    if actions:
        output = (f"THE OUTPUT ({len(actions)} numbers, logits) for the actions " + ", ".join(
            f"{i} {a}" for i, a in enumerate(actions)) + "; the action is sampled from the softmax of the logits.")
    else:
        space = make(task).action_space
        output = ("THE OUTPUT (2 numbers): output 0 is the mean and output 1 the natural log of the standard "
                  "deviation of a Gaussian; the action is mean + exp(output 1) * z with z drawn from a standard "
                  f"normal, clipped to [{space.low[0]:g}, {space.high[0]:g}].")
    baseline = ("the best possible policy's success probability" if task["family"] == "frozenlake"
                else f"the score at which Gymnasium counts {task['env_id']} as solved, {task['ref']:g}"
                if task["env_id"] != "Pendulum-v1" else "a good controller's score, -200")
    return write.render(game, [SOURCES[task["env_id"]]], inputs, output, s, f"{EPISODES}",
                        f"; an episode also stops after {steps:,} steps", baseline)


def frozenlake_values(task: dict) -> tuple[float, float]:
    """The success probability within the time limit of the optimal policy and of the uniform random one
    (the zero network), by dynamic programming over the remaining steps."""
    env = make(task)
    P, steps = env.unwrapped.P, env.spec.max_episode_steps
    best, rand = np.zeros(len(P)), np.zeros(len(P))
    for _ in range(steps):
        q = lambda v: np.array([[sum(p * (r + (0 if done else v[s2])) for p, s2, r, done in P[s][a])
                                 for a in range(4)] for s in range(len(P))])
        best, rand = q(best).max(axis=1), q(rand).mean(axis=1)
    return float(best[0]), float(rand[0])


def zero_score(task: dict) -> float:
    net = {k: np.zeros(v) for k, v in shapes(task).items()}
    return float(score.returns(make(task), features(task), net, task.get("episodes", 20), seed=0).mean())


def sample(rng: np.random.Generator, seed: int) -> dict:
    """One random task of the training families."""
    hidden = int(rng.choice([16, 32, 64]))
    if rng.random() < 0.5:
        size = int(rng.integers(4, 9))
        kwargs = {"desc": generate_random_map(size, p=0.8, seed=seed), "is_slippery": bool(rng.random() < 0.5),
                  "max_episode_steps": 100 if size == 4 else 200}  # as FrozenLake-v1 and FrozenLake8x8-v1
        task = {"family": "frozenlake", "env_id": "FrozenLake-v1", "kwargs": kwargs, "hidden": hidden}
        task["ref"], task["zero"] = frozenlake_values(task)
    else:
        env_id = str(rng.choice(list(CLASSIC)))
        n = len(CLASSIC[env_id][1])
        task = {"family": "classic", "env_id": env_id, "perm": rng.permutation(n).tolist(),
                "scale": rng.choice([0.25, 0.5, 1.0, 2.0, 4.0, 10.0], n).tolist(), "hidden": hidden,
                "ref": CLASSIC[env_id][3]}
        task["zero"] = zero_score(task)
    return {"id": f"{task['family']}-{seed}", **task}


def reward(task: dict, reply: str, seed: int = 0) -> float:
    net, n, bad = write.read(shapes(task), reply)
    if n == len(bad):
        return -1.0  # no edits block, or nothing in it could be read
    mean = score.returns(make(task), features(task), net, task.get("episodes", EPISODES), seed).mean()
    return float(np.clip((mean - task["zero"]) / (task["ref"] - task["zero"]), -1.0, 1.0))


def main() -> None:
    rng = np.random.default_rng(0)
    train = [sample(rng, seed) for seed in range(2000)]
    same = lambda t: json.dumps({k: v for k, v in t.items() if k not in ("id", "zero", "ref")}, sort_keys=True)
    seen, held_out, seed = {same(t) for t in train}, [], 100_000
    while len(held_out) < 100:  # new tasks only: small maps and two-input cars repeat
        task = sample(rng, seed)
        seed += 1
        if same(task) not in seen:
            held_out.append(task)
    week5 = [{"id": f"week5-{name}", "family": "week5", "name": name, "ref": ref,  # scored as their prompts say
              "episodes": score.EPISODES.get(name, 1000)} for name, ref in WEEK5_REFERENCE.items()]
    for task in week5:
        task["zero"] = zero_score(task)
    (HERE / "data").mkdir(exist_ok=True)
    for name, tasks in [("train", train), ("eval", held_out + week5)]:
        with open(HERE / "data" / f"{name}.jsonl", "w") as f:
            f.writelines(json.dumps(t) + "\n" for t in tasks)
        print(name, len(tasks), "tasks")


if __name__ == "__main__":
    main()
