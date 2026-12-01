"""Tests without any LLM: the edits reader, the prompt, and the scorer on hand-made networks."""
import numpy as np
import pytest

import score
import tasks
import write

EXAMPLE = write.prompt("CartPole").split("```edits\n")[1].split("```")[0]


def test_the_prompts_example_block_is_read_in_full():
    net, n, bad = write.read(write.shapes("CartPole"), f"design...\n```edits\n{EXAMPLE}```\n")
    assert (n, bad) == (6, [])
    assert net["W1"][2, 0] == 2.5 and list(net["W1"][0:4, 3]) == [1, 0, -1, 2]
    assert list(net["b1"][:5]) == [-1, -1, -1, -1, 0]
    assert net["W1"][0, 1] == 1 and net["W1"][2, 1] == -1
    assert net["W2"][0:2, 0:2].tolist() == [[1, -2], [0.5, 0]]  # the 2-D block, then column 1 doubled


def test_only_the_last_block_counts_and_bad_statements_are_skipped():
    reply = ("```edits\nb2[0] = 5\n```\ntext\n```edits\nb2[1] = 1  # ok\nb2[0] = [1, 2]\nb3[0] = 1\n"
             "W1[0, 0] = 1e7\nW1[0, 0] = __import__('os')\nW2[0:3, 0] = [1,\n  2, 3]\nb1 += 0.5\n```")
    net, n, bad = write.read(write.shapes("CartPole"), reply)
    assert n == 7 and len(bad) == 4
    assert net["b2"].tolist() == [0, 1] and net["W2"][0:3, 0].tolist() == [1, 2, 3]
    assert (net["b1"] == 0.5).all() and net["W1"][0, 0] == 0


def test_shapes_follow_the_week_5_networks():
    assert write.shapes("LunarLander") == {"W1": (8, 128), "b1": (128,), "W2": (128, 4), "b2": (4,)}
    assert write.shapes("InvertedPendulum")["W2"] == (64, 2)  # mean and log standard deviation
    assert write.shapes("Blackjack")["W1"] == (45, 32)


def test_a_hand_written_cartpole_controller_scores_500():
    net = {k: np.zeros(v) for k, v in write.shapes("CartPole").items()}
    net["W1"][:, 0] = [0.5, 1.0, 2.0, 1.5]  # unit 0 ~ push right when the pole falls right
    net["W2"][0] = [-20, 20]
    assert score.returns(write.ENVS["CartPole"].make(), write.ENVS["CartPole"].features, net, 10, seed=0).mean() == 500


def test_a_zero_network_acts_uniformly_at_random():
    net = {k: np.zeros(v) for k, v in write.shapes("CliffWalking").items()}
    rng = np.random.default_rng(0)
    space = write.ENVS["CliffWalking"].make().action_space
    actions = [score.act(net, np.eye(48)[36], space, rng) for _ in range(4000)]
    assert np.bincount(actions, minlength=4) == pytest.approx([1000] * 4, rel=0.1)


def test_a_missing_bracket_loses_only_its_own_statement():
    net, n, bad = write.read(write.shapes("CartPole"), "```edits\nW1[0:4, 0] = [1, 2, 3, 4\nb2[1] = 3\n```")
    assert n == 2 and len(bad) == 1 and net["b2"][1] == 3


def test_frozenlake_reference_is_the_optimum_within_the_time_limit():
    task = {"family": "frozenlake", "env_id": "FrozenLake-v1", "hidden": 16,
            "kwargs": {"desc": ["SFFF", "FHFH", "FFFH", "HFFG"], "is_slippery": False, "max_episode_steps": 6}}
    best, rand = tasks.frozenlake_values(task)
    assert best == 1.0 and 0 < rand < 0.05  # random play rarely finds the 6-step path
    task["kwargs"]["max_episode_steps"] = 5  # the shortest path takes 6 steps
    assert tasks.frozenlake_values(task)[0] == 0.0


def test_the_reward_is_minus_one_without_edits_and_zero_for_the_zero_network():
    task = {"family": "classic", "env_id": "MountainCar-v0", "perm": [1, 0], "scale": [1.0, 1.0], "hidden": 16,
            "ref": -110.0, "zero": -200.0}
    assert tasks.reward(task, "no block") == -1.0
    assert tasks.reward(task, "```edits\nb1[0] = 0\n```") == 0.0
    assert "MountainCar-v0 as solved, -110" in tasks.prompt(task)
