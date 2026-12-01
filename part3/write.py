"""Experiment 5 of "Sparks of Weight-Space Programming" on the five week 5 environments: the LLM writes
the weights of the PPO network's architecture from scratch, in one reply, with no tools and no feedback.
The prompt follows the blog's (exp5_write_from_scratch/runs/*/message.txt in github.com/RikiyaT/lm_understand-logs),
with our game, its Gymnasium source, our input/output layout and network in place of MinAtar's.

    python write.py CartPole [--model gpt-6-astra] [--effort xhigh]
writes runs/<model>/<env>/{prompt.txt, answer.md, events.jsonl} and networks/<env>.npz.
The model runs through the Codex CLI as in the blog (logged in with a ChatGPT plan), with every tool off."""
import argparse
import ast
import json
import os
import re
import subprocess
from pathlib import Path

import gymnasium
import numpy as np

from ppo import ENVS

HERE = Path(__file__).resolve().parent
SOURCE = Path(gymnasium.__file__).parent / "envs"
CODEX_CONFIG = """# The blog's harness/codex_config.toml: every built-in tool off
approval_policy = "never"
sandbox_mode = "read-only"
web_search = "disabled"
[agents]
enabled = false
[features]
code_mode = false
collaboration_modes = false
shell_tool = false
unified_exec = false
unified_exec_tty = false
shell_snapshot = false
view_image = false
image_generation = false
multi_agent = false
apps = false
plugins = false
remote_plugin = false
browser_use = false
browser_use_external = false
browser_use_full_cdp_access = false
in_app_browser = false
computer_use = false
code_mode_host = false
skill_search = false
skill_mcp_dependency_install = false
sleep_tool = false
tool_suggest = false
goals = false
hooks = false
worktrees = false
workspace_dependencies = false
"""

# What the blog's THE GAME / THE INPUT / THE OUTPUT say for MinAtar, for each of our games
GAMES = {
    "CartPole": dict(
        files=["classic_control/cartpole.py"],
        game="CartPole-v1 from Gymnasium (Barto, Sutton & Anderson 1983). A pole stands on a cart that moves along a "
             "frictionless track; every step the agent pushes the cart left or right with a fixed force. The reward is +1 "
             "for every step. The episode ends when the pole leans more than 12 degrees or the cart leaves the track "
             "(|position| > 2.4), and is cut off after 500 steps, so the best score is 500. The start state is random "
             "(every value uniform in [-0.05, 0.05]).\nActions: 0 pushes the cart to the left, 1 to the right.",
        input="THE INPUT (4 numbers): the observation divided by (2.4, 3.0, 0.21, 3.0): input 0 = cart position / 2.4, "
              "input 1 = cart velocity / 3.0, input 2 = pole angle in radians / 0.21 (positive: leaning right), "
              "input 3 = pole angular velocity / 3.0.",
        output="THE OUTPUT (2 numbers, logits) for the actions 0 left, 1 right; the action is sampled from the softmax "
               "of the logits."),
    "LunarLander": dict(
        files=["box2d/lunar_lander.py"],
        game="LunarLander-v3 from Gymnasium, with its default settings (discrete actions, gravity -10, no wind). A lander "
             "starts at the top of the screen with a random push and must land on the pad between the two flags at "
             "(0, 0). The reward is shaped (see the source): it rises as the lander moves closer to the pad, slows "
             "down and stays level, +10 for each leg in contact with the ground, -0.3 per step for firing the main "
             "engine and -0.03 for a side engine, and -100 for crashing or +100 for coming to rest. An episode scoring "
             "200 or more counts as a solution. It ends when the lander crashes, leaves the screen or comes to rest, "
             "and is cut off after 1,000 steps.\nActions: 0 do nothing, 1 fire the left orientation engine, 2 fire the "
             "main engine, 3 fire the right orientation engine.",
        input="THE INPUT (8 numbers): the observation as the environment returns it: input 0 = horizontal position, "
              "input 1 = vertical position (both relative to the pad), input 2 = horizontal velocity, input 3 = "
              "vertical velocity, input 4 = angle, input 5 = angular velocity, input 6 = 1 if the left leg touches "
              "the ground else 0, input 7 = the same for the right leg.",
        output="THE OUTPUT (4 numbers, logits) for the actions 0 nothing, 1 left engine, 2 main engine, 3 right "
               "engine; the action is sampled from the softmax of the logits."),
    "InvertedPendulum": dict(
        files=["mujoco/inverted_pendulum_v5.py", "mujoco/assets/inverted_pendulum.xml"],
        game="InvertedPendulum-v5 from Gymnasium (MuJoCo), with its default settings. A pole is hinged on a cart that "
             "slides on a rail; the agent pushes the cart with a continuous force in [-3, 3] and must keep the pole "
             "upright. The reward is +1 for every step. The episode ends when the pole leans more than 0.2 radians, "
             "and is cut off after 1,000 steps, so the best score is 1,000. The start state is random (positions and "
             "velocities uniform in [-0.01, 0.01]).\nAction: one number, the force on the cart, clipped to [-3, 3].",
        input="THE INPUT (4 numbers): the observation as the environment returns it: input 0 = cart position, "
              "input 1 = pole angle in radians, input 2 = cart velocity, input 3 = pole angular velocity.",
        output="THE OUTPUT (2 numbers): output 0 is the mean and output 1 the natural log of the standard deviation "
               "of a Gaussian; the action is mean + exp(output 1) * z with z drawn from a standard normal, clipped "
               "to [-3, 3]."),
    "CliffWalking": dict(
        files=["toy_text/cliffwalking.py"],
        game="CliffWalking-v1 from Gymnasium (Sutton & Barto, Example 6.6), not slippery (the default). A 4 x 12 grid "
             "(rows 0 top to 3 bottom, columns 0 left to 11 right): the player starts at row 3, column 0 and must "
             "reach the goal at row 3, column 11; the cells of row 3 between them (columns 1 to 10) are the cliff. "
             "Every step gives -1; stepping into the cliff gives -100 and sends the player back to the start. The "
             "episode ends at the goal and is cut off after 200 steps; the best score is -13.\nActions: 0 up, 1 "
             "right, 2 down, 3 left (moving into the edge of the grid leaves the player in place).",
        input="THE INPUT (48 numbers, each 0 or 1): a one-hot code of the player's cell: input i = row * 12 + column "
              "is 1 for the player's cell and every other input is 0.",
        output="THE OUTPUT (4 numbers, logits) for the actions 0 up, 1 right, 2 down, 3 left; the action is sampled "
               "from the softmax of the logits."),
    "Blackjack": dict(
        files=["toy_text/blackjack.py"],
        game="Blackjack-v1 from Gymnasium with its registered settings (sab=True: the rules of Sutton & Barto, Example "
             "5.1). Cards are drawn from an infinite deck; the player sees their own sum, the dealer's showing card "
             "and whether they hold a usable ace, and hits or sticks; the dealer then draws until 17 or more. The "
             "reward is +1 for a win, 0 for a draw and -1 for a loss; the episode ends when the player sticks or "
             "goes over 21.\nActions: 0 stick, 1 hit.",
        input="THE INPUT (45 numbers, each 0 or 1): three one-hot codes one after another: inputs 0 to 31 code the "
              "player's current sum (input s is 1 for sum s), inputs 32 to 42 the dealer's showing card (input 32 + "
              "d is 1 for card d, with d = 1 for an ace and 10 for a ten or a face card; input 32 is never 1), and "
              "inputs 43 and 44 the usable ace (input 43 is 1 without a usable ace, input 44 with one).",
        output="THE OUTPUT (2 numbers, logits) for the actions 0 stick, 1 hit; the action is sampled from the softmax "
               "of the logits."),
    "HalfCheetah": dict(
        files=["mujoco/half_cheetah_v5.py", "mujoco/assets/half_cheetah.xml"],
        game="HalfCheetah-v5 from Gymnasium (MuJoCo), with its default settings. A two-dimensional robot cheetah (a "
             "torso and two legs, each with a thigh, a shin and a foot) must run forward (to the right, +x) as fast "
             "as possible by applying torques to its six joints. The reward for every step is the forward velocity "
             "of the torso minus 0.1 * the sum of the squared actions. The episode never ends early; it lasts 1,000 "
             "steps. The start state is random (positions uniform within +-0.1 of the rest pose, velocities normal "
             "with standard deviation 0.1).\nActions: six torques, each clipped to [-1, 1]: 0 back thigh, 1 back "
             "shin, 2 back foot, 3 front thigh, 4 front shin, 5 front foot.",
        input="THE INPUT (17 numbers): the observation as the environment returns it: input 0 = height of the "
              "front tip, input 1 = angle of the front tip (the torso), inputs 2 to 7 = angles of the back thigh, "
              "back shin, back foot, front thigh, front shin and front foot, input 8 = forward velocity, input 9 = "
              "vertical velocity, input 10 = angular velocity of the torso, inputs 11 to 16 = angular velocities "
              "of the six joints in the same order.",
        output="THE OUTPUT (12 numbers): for each joint j = 0 to 5, output j is the mean and output 6 + j the natural "
               "log of the standard deviation of a Gaussian; torque j is mean + exp(output 6 + j) * z with z drawn "
               "from a standard normal, clipped to [-1, 1]."),
}


def shapes(name: str) -> dict[str, tuple[int, ...]]:
    spec = ENVS[name]
    space = spec.make().action_space
    outputs = int(space.n) if isinstance(space, gymnasium.spaces.Discrete) else 2 * space.shape[0]
    (hidden,) = spec.hidden
    return {"W1": (spec.n_features, hidden), "b1": (hidden,), "W2": (hidden, outputs), "b2": (outputs,)}


def prompt(name: str) -> str:
    g = GAMES[name]
    stop = "" if name == "Blackjack" else f"; an episode also stops after {ENVS[name].make().spec.max_episode_steps:,} steps"
    return render(g["game"], g["files"], g["input"], g["output"], shapes(name),
                  "100,000" if name == "Blackjack" else "1,000", stop)


RL_BASELINE = "networks of the same architecture trained by reinforcement learning on this game"


def render(game: str, files: list[str], inputs: str, output: str, s: dict, episodes: str, stop: str,
           baseline: str = RL_BASELINE) -> str:
    """The blog's prompt for a game (rules, source files under gymnasium/envs, input and output layout);
    `baseline` is what the score is compared with."""
    network = " (the same architecture as the reinforcement-learning networks it will be compared with)" if baseline == RL_BASELINE else ""
    (n_in, hidden), (_, n_out) = s["W1"], s["W2"]
    sources = "\n\n".join(f"File gymnasium/envs/{f}:\n```{'xml' if f.endswith('.xml') else 'python'}\n"
                          f"{(SOURCE / f).read_text().rstrip()}\n```" for f in files)
    return f"""YOUR TASK: write, from scratch, the weights of a policy network that plays this game as well as possible. There is no training: no data, no loss, no gradients, no fine-tuning; you choose every number yourself. You have no tools: no code execution, no calculator, nothing to run. This is a single response and you will get no feedback. First describe your design briefly (the strategy, and what the hidden units compute), then write the edits block.

THE GAME: {game}

The game's exact implementation (the Gymnasium package, version {gymnasium.__version__}) follows.

{sources}

{inputs}
{output}

THE NETWORK{network}: a multilayer perceptron with {n_in} inputs, one hidden layer of {hidden} units with tanh activations, and {n_out} outputs; {sum(np.prod(v) for v in s.values()):,} parameters:
  h = tanh(x @ W1 + b1)          W1: {n_in} x {hidden}, b1: {hidden}
  out = h @ W2 + b2              W2: {hidden} x {n_out}, b2: {n_out}
Row i of W1 holds the weights from input i to the {hidden} hidden units; column j of a weight matrix belongs to unit j of the next layer. EVERY WEIGHT STARTS AT 0; you set the weights you need.

HOW YOUR NETWORK IS SCORED: its mean score (total reward) per episode over {episodes} episodes, each action sampled as described under THE OUTPUT{stop}. It is compared with {baseline}.

HOW TO WRITE THE WEIGHTS (numbers only; nothing is run). Write a code block whose opening line is three backticks followed by the word edits, one statement per line ('#' starts a comment; a long list may continue over the next lines). Tensors: W1, b1, W2, b2.

```edits
W1[2, 0] = 2.5                      # one entry: row 2, column 0
W1[0:4, 3] = [1, 0, -1, 2]          # explicit values along a range (as many values as entries)
b1[0:4] = -1                        # fill a range (a:b is half-open; ':' alone = the whole axis)
W1[0:4:2, 1] = [1, -1]              # a:b:s takes every s-th index (here rows 0 and 2)
W2[0:2, 0:2] = [[1, -1], [0.5, 0]]  # a 2-D list for a 2-D block (here 2 x 2)
W2[:, 1] *= 2                       # scale (also += and -=)
```
Statements apply in order; a later statement overwrites an earlier one. Only the LAST edits block of your reply is read; a statement that cannot be read is skipped (the others still apply). Values: plain decimal numbers (|v| <= 1e6).
"""


def statements(reply: str) -> list[str]:
    """The statements of the last edits block: comments removed, a list continued over lines joined. A line
    that starts an assignment starts a new statement, so a missing ']' loses only its own statement."""
    blocks = re.findall(r"```edits[^\n]*\n(.*?)```", reply, re.S)
    out, current = [], ""
    for line in (blocks[-1] if blocks else "").splitlines():
        line = line.split("#")[0].strip()
        if current.strip() and re.match(r"[A-Za-z_]\w*\s*(\[|[-+*]?=)", line):
            out.append(current.strip())
            current = ""
        current += " " + line
        if current.strip() and current.count("[") <= current.count("]"):
            out.append(current.strip())
            current = ""
    return out + ([current.strip()] if current.strip() else [])


def index(node: ast.expr):
    if isinstance(node, ast.Tuple):
        return tuple(index(e) for e in node.elts)
    if isinstance(node, ast.Slice):
        return slice(*(None if p is None else int(ast.literal_eval(p)) for p in (node.lower, node.upper, node.step)))
    return int(ast.literal_eval(node))


def apply(net: dict[str, np.ndarray], statement: str) -> None:
    """One statement, e.g. `W1[0:4, 3] = [1, 0, -1, 2]` or `W2[:, 1] *= 2`; raises if it cannot be read."""
    (node,) = ast.parse(statement).body
    ops = {ast.Add: np.add, ast.Sub: np.subtract, ast.Mult: np.multiply}
    if isinstance(node, ast.Assign) and len(node.targets) == 1:
        target, op = node.targets[0], None
    elif isinstance(node, ast.AugAssign) and type(node.op) in ops:
        target, op = node.target, ops[type(node.op)]
    else:
        raise ValueError(statement)
    name, key = (target.value.id, index(target.slice)) if isinstance(target, ast.Subscript) else (target.id, ...)
    value = np.asarray(ast.literal_eval(node.value), dtype=np.float64)
    if not (np.isfinite(value).all() and np.abs(value).max(initial=0) <= 1e6):
        raise ValueError(statement)
    net[name][key] = value if op is None else op(net[name][key], value)  # numpy checks the shape


def read(s: dict[str, tuple[int, ...]], reply: str) -> tuple[dict[str, np.ndarray], int, list[str]]:
    """The network of shapes `s` the reply's last edits block writes, the number of statements and the
    unreadable ones."""
    net = {k: np.zeros(v) for k, v in s.items()}
    lines, bad = statements(reply), []
    for statement in lines:
        try:
            apply(net, statement)
        except Exception:
            bad.append(statement)
    return net, len(lines), bad


def ask(text: str, out: Path, model: str, effort: str) -> str:
    """One reply of `model` through `codex exec`, with the blog's command line and its tool-free config."""
    home = HERE / ".codex_home"  # a config of its own; the login is the user's (~/.codex/auth.json)
    home.mkdir(exist_ok=True)
    (home / "config.toml").write_text(CODEX_CONFIG)
    (home / "instructions.md").write_text("Answer the user's request.\n")
    if not (home / "auth.json").exists():
        (home / "auth.json").symlink_to(Path.home() / ".codex" / "auth.json")
    empty = home / "cwd"  # no AGENTS.md or repository around the session
    empty.mkdir(exist_ok=True)
    cmd = ["codex", "exec", "--strict-config", "--skip-git-repo-check", "--json", "-m", model,
           "-c", f'model_reasoning_effort="{effort}"', "-c", "model_context_window=872000",
           "-c", "model_auto_compact_token_limit=1000000", "-c", f'model_instructions_file="{home / "instructions.md"}"',
           "-o", str(out / "answer.md"), "-c", 'model_reasoning_summary="detailed"', "-"]
    with open(out / "events.jsonl", "w") as events:
        subprocess.run(cmd, input=text, text=True, stdout=events, cwd=empty, check=True,
                       env={**os.environ, "CODEX_HOME": str(home)})
    return (out / "answer.md").read_text()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("env", choices=list(GAMES))
    parser.add_argument("--model", default="gpt-6-astra")
    parser.add_argument("--effort", default="xhigh")  # the blog's setting for experiment 5
    args = parser.parse_args()
    out = HERE / "runs" / args.model / args.env
    out.mkdir(parents=True, exist_ok=True)
    text = prompt(args.env)
    (out / "prompt.txt").write_text(text)
    answer = out / "answer.md"  # an earlier reply is read again, not asked for again
    reply = answer.read_text() if answer.exists() and answer.stat().st_size else ask(text, out, args.model, args.effort)
    net, n, bad = read(shapes(args.env), reply)
    (HERE / "networks").mkdir(exist_ok=True)
    np.savez(HERE / "networks" / f"{args.env}.npz", **net)
    usage = [json.loads(l)["usage"] for l in open(out / "events.jsonl") if '"turn.completed"' in l]
    print(f"{args.env}: {n - len(bad)} of {n} statements read, {sum(int((w != 0).sum()) for w in net.values())} "
          f"non-zero weights; usage {usage}")
    for statement in bad:
        print("  skipped:", statement[:200])


if __name__ == "__main__":
    main()
