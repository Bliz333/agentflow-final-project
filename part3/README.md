# Part 3 — Weight-Space Programming

Experiment 5 of **Sparks of Weight-Space Programming** (Takehi, Teoh, Zhang & Khattab, November 2026,
[blog](https://rikiyat.github.io/blog/weight-space-programming/), [logs](https://github.com/RikiyaT/lm_understand-logs))
on the five environments of weeks 5 and 7: GPT-6 Astra writes a policy network's weights from scratch, in one
reply, with no tools and without ever running the network, and we score it against the week 7 PPO networks
of the same architecture. Then a sixth environment where Astra does not beat PPO, and a PyTorch trainer that
would teach an open 7B model to do the same; for extra credit, an experiment of WeightCode replicated on the CPU.

| File | What it is |
|---|---|
| [`ppo.py`](ppo.py) | The week 7 PPO, unchanged except that it saves every run's final policy (`checkpoints/ppo.pt`); plus HalfCheetah |
| [`write.py`](write.py) | Experiment 5: the blog's prompt for our games, the call to Astra through the Codex CLI, the reader of the reply's `edits` block |
| [`score.py`](score.py) | Scores PPO's and Astra's networks the same way (`results/scores.json`) |
| [`tasks.py`](tasks.py) | Weight-space programming as an RL environment: training and evaluation tasks (`data/`) and the reward |
| [`trainer.py`](trainer.py) | PPO with LoRA on Qwen2.5-7B-Instruct over those tasks; [`trainer.sbatch`](trainer.sbatch) runs it on Explorer |
| [`runs/gpt-6-astra/`](runs/gpt-6-astra/) | Every prompt sent to Astra, its reply and the Codex event log (reasoning summaries, token counts) |
| [`networks/`](networks/) | The networks Astra wrote |
| [`test_part3.py`](test_part3.py) | Tests without an LLM: the reader, the prompt, the scorer, the reward |
| [`weightcode/`](weightcode/) | Extra credit: a new WeightCode session on SCAN with Claude Opus 5.5, its test reading, and the script that imports the paper's network |

## 1. Astra against PPO on the five week 5 environments

**Setup** (the blog's, item by item):

- **Games**: CartPole-v1, LunarLander-v3, InvertedPendulum-v5, CliffWalking-v1 (cut off at 200 steps) and
  Blackjack-v1 from Gymnasium 1.4.0, with the week 5 input features, instead of the blog's three MinAtar games.
- **Network**: the week 5 policy network of each game, the same shape as the PPO networks, every weight starting
  at 0: one tanh hidden layer, 4 → 64 → 2, 8 → 128 → 4, 4 → 64 → 2 (mean and log standard deviation of a
  Gaussian), 48 → 32 → 4 and 45 → 32 → 2.
- **Astra gets** the blog's prompt with our game in place of MinAtar's: the rules, the environment's full
  Gymnasium source, the input and output layout, how the network is scored and how to write the weights (the
  blog's `edits` syntax). The five prompts are in `runs/gpt-6-astra/*/prompt.txt`.
- **Training: none.** One reply, no data, no loss, no gradients, no tools, and the network never plays before it
  is scored. The model is `gpt-6-astra` at reasoning effort `xhigh`, called with the blog's `codex exec` command
  line and its configuration with every tool off, logged in with a ChatGPT Plus plan. One attempt per game, as in
  the blog.
- **PPO**: the week 7 networks. Week 7 kept only the returns, so `ppo.py` trains them again with the same code,
  settings and seeds; it reproduces the week 7 numbers to the last digit (378, −35.5, 967, −42.4, −0.076). As in
  the blog, PPO is its best seed: the best of the first 10 of the 100 runs, picked on a tenth as many separate
  episodes as the score (100; 10,000 for Blackjack).
- **Scoring**: the mean total reward over 1,000 episodes (100,000 for Blackjack, whose −1/0/+1 returns are too noisy
  with 1,000), every action sampled from the network, the environment's own time limit. Both networks play the same
  episodes (same reset seeds).

| Environment | PPO, week 7 (mean of 100 runs) | PPO, best of 10 seeds | **Astra, one-shot** | Weights Astra set | Astra beats PPO? |
|---|---|---|---|---|---|
| CartPole-v1 | 378 | 500.0 ± 0.0 | **500.0** ± 0.0 | 6 of 450 | tie (both at the maximum) |
| LunarLander-v3 | −35.5 | 1.8 ± 2.7 | **238.5** ± 3.3 | 719 of 1,668 | **yes** |
| InvertedPendulum-v5 | 967 | 1000.0 ± 0.0 | **1000.0** ± 0.0 | 7 of 450 | tie (both at the maximum) |
| CliffWalking-v1 | −42.4 | −13.6 ± 0.2 | **−13.0** ± 0.0 (optimal) | 8 of 1,700 | **yes** |
| Blackjack-v1 | −0.076 | −0.076 ± 0.003 | **−0.051** ± 0.003 | 41 of 1,538 | **yes** |

± is the standard error of the mean. "PPO, week 7" is the week 7 table (mean over the last 10 % of the training
episodes, all 100 runs), for reference.

**How Astra did it** (from its replies, `runs/gpt-6-astra/*/answer.md`):

- **CartPole**: one hidden unit computes a linear switching signal of the four inputs ("a centered bang-bang
  controller") and huge opposite output weights make the push nearly deterministic.
- **LunarLander**: it encodes the heuristic controller that is part of the Gymnasium source it was given, with
  banks of tanh units approximating its clipping and absolute values and the leg contacts gating the steering.
  238 is above the 200 "solved" threshold; PPO's best seed averages 1.8 after its 500 training episodes.
- **InvertedPendulum**: one near-linear unit computes a PD feedback on the angle and the cart, and the log standard
  deviation is set to −30, so the force is deterministic.
- **CliffWalking**: "up once, right 11 times, then down": the optimal path along the cliff, with one unit that
  detects the start cell and one that detects the last column.
- **Blackjack**: five units detect the cases in which to stick (a hand-written basic strategy). −0.051 is close to
  the optimum of −0.043 (week 5, dynamic programming).

So Astra beats PPO on three of the five games and ties it on the other two, where both reach the maximum score.
It used far fewer tokens than in the blog: 950 to 10,000 output tokens per reply (reasoning included), against
20,000 to 29,000 for the MinAtar games.

## 2. A sixth environment where Astra does not beat PPO

Astra did not strictly beat PPO on all five (two ties at the maximum score), but a tie at the ceiling says little,
so we add a sixth game in which it clearly loses: **HalfCheetah-v5** (MuJoCo), where the cheetah must learn to run.

- **Network**: 17 → 64 → 12 (tanh; the means and log standard deviations of six Gaussian torques), in the style
  of the week 5 networks.
- **PPO**: `ppo.py` with the usual MuJoCo settings (2,048 steps per update, 10 epochs, minibatches of 64, step
  size 3·10⁻⁴, no entropy bonus) for the usual 1M steps (1,000 episodes of 1,000 steps), 10 seeds.
- **Astra**: the same prompt and setup as section 1 (`runs/gpt-6-astra/HalfCheetah/`).

| Environment | PPO, 1M steps (mean of 10 runs) | PPO, best of 10 seeds | **Astra, one-shot** | Weights Astra set | Zero network |
|---|---|---|---|---|---|
| HalfCheetah-v5 | 1,379 | 1,594.9 ± 10.1 | **−753.1** ± 1.5 | 96 of 1,932 | −357 |

Astra designed "a self-excited, alternating gait" in which "differential hip motion supplies phase without a
clock", with 17 hidden units for an oscillator, phase features, damping and posture, and said itself that the
weights were "untested". It thought for longer than in any other game (23,479 output tokens), but its cheetah
moves backwards, about 30 m per episode, and scores below the zero network, which only pays the control cost of
its random torques.

In the five week 5 games the right behaviour is a short program: a linear feedback law, a path, a table, and for
LunarLander one that is already in the source it was given. A gait is not: it comes out of contact dynamics that
cannot be worked out without simulating them, and PPO learns it from 1M steps of experience. This matches the
blog, where Astra reached only 60 % of PPO's score in Seaquest.

## 3. A trainer for open models: weight-space programming as an RL environment

Open models are weak at this, so `trainer.py` is a PyTorch program that trains one (Qwen2.5-7B-Instruct,
LoRA) to write networks from scratch, with PPO, and `tasks.py` makes writing a network an RL environment:

```
            ┌──────────── task: a game + a network shape (tasks.py, data/*.jsonl) ────────────┐
            │                                                                                 │
   state ── the experiment 5 prompt: rules, Gymnasium source, input/output layout,           │
            the network with every weight 0                                                   │
            │                                                                                 │
   action ─ the reply, one token at a time (LLM with LoRA = the policy)                       │
            │                                                                                 │
            ▼                                                                                 │
   edits block ──read──▶ weights W1 b1 W2 b2 ──play K episodes in the game (CPU)──▶ score     │
            │                                                                                 │
   reward ─ (score − zero network's) / (reference − zero network's), clipped to [−1, 1];      │
            −1 if no edits block can be read; one reward per reply, at its last token ────────┘
```

**The datasets** (`python tasks.py`, written to `data/`):

| Split | Tasks | What | Reference for the reward |
|---|---|---|---|
| train | 2,000 | FrozenLake-v1 on a random map (4×4 to 8×8, slippery or not; 1,022), and Acrobot-v1, MountainCar-v0, MountainCarContinuous-v0, Pendulum-v1 with the observation randomly permuted and rescaled (978); a hidden layer of 16, 32 or 64 units | FrozenLake: the optimal success probability within the time limit, by dynamic programming; the others: Gymnasium's "solved" threshold (−100, −110, 90), −200 for Pendulum |
| eval, in distribution | 100 | new tasks of the same families, none equal to a training task | the same |
| eval, out of distribution | 5 | the five week 5 environments exactly as in section 1, never trained on | the week 5 optimum or threshold (500, 200, 1,000, −13, −0.043) |

The randomised maps, input orders, scales and widths mean a task can only be solved by reading its prompt, not
by recalling a network; the out-of-distribution split asks whether the skill transfers to new games, which is
what Astra showed in section 1. Every prompt is the experiment 5 prompt, with the game's Gymnasium source; a
training prompt says what its score is compared with (the optimum, or the "solved" threshold) instead of RL
networks. `trainer.py --eval data/eval.jsonl` scores one greedy reply per evaluation task after training.

**One PPO step** (Schulman et al. 2017, applied to language models as in Ouyang et al. 2022):

```
sample 16 training tasks
replies  = policy.generate(prompts, temperature 1)          # LoRA on
rewards  = [tasks.reward(task, reply) for each]               # play the written networks, CPU processes
logp_old, V = policy(prompt + reply)                          # value head on the last hidden state
logp_ref    = policy(prompt + reply) with the LoRA off        # the reference model costs no memory
r_t = −β (logp_old − logp_ref)_t  for every reply token,  + reward on the last one   (β = 0.05)
A_t = GAE(r, V; γ = 1, λ = 0.95), normalised;  R_t = A_t + V_t
for 2 epochs, minibatches of 2 replies:
    ratio = exp(logp − logp_old)
    loss  = −min(ratio·A, clip(ratio, 0.8, 1.2)·A) + 0.5·max((V − R)², (clip(V, V_old ± 0.2) − R)²)
    AdamW step on the LoRA weights (r 16, α 32, all projections) and the value head
```

**One full step** of Qwen2.5-7B-Instruct on one H200 of the Explorer cluster
(`trainer.sbatch --steps 1 --eval data/eval.jsonl`, 27 minutes for the job; metrics in
[`results/trainer_step1.jsonl`](results/trainer_step1.jsonl) and [`results/trainer_eval.jsonl`](results/trainer_eval.jsonl)):

- **The step** (252 s): 16 replies of 535 tokens on average, every one with a readable edits block; mean reward
  −0.04, none above 0 (the best, 0.0, a MountainCar task); KL 0, as the LoRA starts as the identity; 0.6 % of the
  reply tokens clipped in the update.
- **The evaluation** after it (one greedy reply per task; 8 episodes per held-out task, so a single one of them is
  noisy, and the week 5 games scored as in section 1): 82 of the 105 replies readable; mean reward −0.28 on the
  held-out FrozenLake tasks, −0.13 on the held-out control tasks and −0.23 on the five week 5 games (CartPole
  −0.02, LunarLander −0.11, InvertedPendulum −0.01, Blackjack 0.00, CliffWalking −1: no readable edits block).

An open 7B writes networks that play no better than the zero network (a little worse on average), against Astra's in section 1: that is
the gap the trainer is for. As the assignment asks, we stopped after one step.

## 4. Extra credit: a WeightCode experiment on the CPU

**WeightCode** (arXiv [2611.25476](https://arxiv.org/abs/2611.25476), code
[Gen-Verse/WeightCode](https://github.com/Gen-Verse/WeightCode) at 297c24d): a frozen LLM writes a Python *weight
program* that reads a trained network's weights and returns edited ones, in a NumPy-only sandbox, with at most 8
checks of a candidate on held-out inputs. We replicate its cheapest experiment, which needs no GPU: **SCAN
add-primitive "jump"** (Sec. 4.1, Table 2). A small Transformer (803,975 weights) trained on SCAN has seen "jump"
only alone, so it gets every command such as "jump twice" wrong; the editor is given SCAN's grammar, 64 old
commands and the "jump" training row.

- **First, without an LLM**: `uv run weightcode reproduce scan` reruns the paper's published program; it rebuilt the
  paper's edited network bit for bit (sha256 6c9bc3bdaf34) and its numbers (0.0 % → 99.8 %, 257 weights).
- **Then a new session** with the paper's settings: the public harness, the paper's system and task prompts byte
  for byte, the same network (instance `ncc5c260f`) and data splits (SCAN at the paper's commit; split and test-set
  hashes equal to the paper's), Claude Opus 5.5 at effort `max` through `claude -p`, a 120-minute limit, 8 checks
  and the same keep rule; billed to a Claude subscription. What differs from the paper's own run: the public
  harness (297c24d) is not the authors' internal one, so its tools are named `mcp__weightcode__*` instead of
  `mcp__wrsi__*`, two of the files the editor reads carry `weightcode.*` instead of `wrsi.*` schema names, and
  the program driver differs; Claude Code is 2.1.332 instead of 2.1.318.
- **Test reading**: exact match on the paper's held-out test commands, by
  [`weightcode/read_test.py`](weightcode/read_test.py) with WeightCode's own readout.

| | Paper (session s9be29c2c302e4daa) | **Ours (session s1c042f98d0452e97)** |
|---|---|---|
| New commands with "jump" (2,568) | 0.0 % → 99.8 % | 0.0 % → **99.8 %** (99.77) |
| Old commands (1,000) | 99.6 % → 99.6 % | 99.6 % → 99.5 % |
| Weights changed | 257 of 803,975 | **129** of 803,975 |
| Checks used, of 8 | 3 | 1 |
| Session | 31 minutes, 129k output tokens, $5.11 at list price | 26.5 minutes, 137k output tokens (108k thinking), $4.98 at list price |

The program Claude wrote, [`weightcode/center_jump_bias.py`](weightcode/center_jump_bias.py), finds what the
paper's program found: "jump" lies far from the cluster of walk, look and run, so it replaces the embedding of
"jump" with the mean of theirs (128 weights), then raises the JUMP output bias (1 weight) by the midpoint between
the largest lead of walk/look/run at jump's slots and the smallest margin of a known command. The paper's program
moves the same embedding to the same centroid and rewrites JUMP's output row as well as its bias (128 + 128 + 1 =
257 weights); ours gets the same gain without the output row. It broke no old command of the check set (the keep
rule allows 5) and one of the 1,000 test commands (−0.1 point). The harness's audit raised two soft flags, both for
the editor saving its own program to a file and loading it to test it. The record is in
[`weightcode/`](weightcode/): the program, its weight changes (`deltas.npz`), `run.json`, the keep decision, the test
reading and the full session transcript.

To rerun it, in a clone of WeightCode at 297c24d (Linux; the store is three empty directories):

```bash
uv sync --locked && uv run weightcode reproduce scan   # the paper's program, no LLM, ~2 minutes
uv sync --locked --extra train                          # prepare_scan.py records torch's version; use .venv/bin/python from here
export WEIGHTCODE_PRIVATE=$STORE/private WEIGHTCODE_SEALED=$STORE/sealed WEIGHTCODE_RUNS=$STORE/runs
for step in --install-raw --base "--condition addprim_jump" --verify; do .venv/bin/python scripts/prepare_scan.py $step; done
.venv/bin/python <this repo>/part3/weightcode/import_instance.py out/scan/downloads/hf/weights/instances/ncc5c260f
.venv/bin/python scripts/run_editor_session.py --instance ncc5c260f --arm LEARN --repeat 0 --model claude-opus-5-5 \
  --effort max --wall-timeout-min 120 --retention-floor-frac 0.005 --seqskill-variant scan_rule --lift-rel-frob
.venv/bin/python <this repo>/part3/weightcode/read_test.py . $WEIGHTCODE_RUNS/sessions/<session id>
```

The paper's network is not rebuilt by WeightCode's own scripts (training gives another network, and building an
instance needs the trained model's own private record, which the dataset does not publish), so `import_instance.py` copies it from the dataset, renaming only the
`wrsi.*` schema names and paths, and checks every rewritten file against what the current code builds.

## 5. How to run

Python 3.12, CPU only except for `trainer.py`:

```bash
cd part3
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python ppo.py                # PPO for the six games: checkpoints/ppo.pt (about 25 minutes on 24 threads)
.venv/bin/python write.py CartPole     # one reply of gpt-6-astra (needs `codex login` with a ChatGPT plan);
                                       #   an existing runs/gpt-6-astra/<game>/answer.md is read, not asked again
.venv/bin/python score.py              # results/scores.json (about 2 minutes)
.venv/bin/python tasks.py              # data/train.jsonl and data/eval.jsonl (about 4 minutes)
.venv/bin/python trainer.py --steps 1 --eval data/eval.jsonl   # one PPO step of Qwen2.5-7B-Instruct on
                                       #   one GPU, then one greedy reply per evaluation task
.venv/bin/python -m pytest test_part3.py
```

On Explorer, with the team's environment at `/scratch/$USER/envs/agentflow` plus `pip install -r requirements.txt`
in it (it lacks Gymnasium) and Qwen2.5-7B-Instruct in `/scratch/$USER/hf-home`:

```bash
mkdir -p /scratch/$USER/info7375-p3/logs      # Slurm writes the job's log there
rsync -a part3 /scratch/$USER/info7375-p3/
cd /scratch/$USER/info7375-p3 && sbatch -J wsp part3/trainer.sbatch --steps 1 --eval data/eval.jsonl
```

## 6. Differences from the blog

| | Blog (experiment 5) | Here | Why |
|---|---|---|---|
| Games | MinAtar Breakout, Seaquest, Asterix | the five Gymnasium games of weeks 5 and 7, and HalfCheetah | the assignment |
| Network | 600 → 32 → 32 → 6, logits | the week 5 network of each game (one hidden layer); a Gaussian for continuous actions | the same architecture as the PPO networks it is compared with |
| Prompt | rules, MinAtar source, input/output layout, scoring, `edits` syntax | the same sections and wording, with our game, its Gymnasium source, one hidden layer in the formulas and examples | |
| Sticky actions | 0.1 | none | not part of Gymnasium; the PPO networks were trained without them |
| Model | `gpt-6-astra`, `xhigh`, `codex exec`, every tool off, one attempt | the same (Codex CLI 0.172.0, ChatGPT Plus) | |
| Scoring | 1,000 episodes, at most 10,000 steps | 1,000 episodes (100,000 for Blackjack), the game's own time limit | Blackjack's −1/0/+1 returns; the time limits are part of these games |
| PPO | 100M and 500M steps, best of 3 to 10 seeds | the week 7 runs and budgets (500 to 50,000 episodes), best of the first 10 of 100 seeds; HalfCheetah 1M steps, best of 10 | the assignment uses the week 7 checkpoints |
| Reply length | 20,567 to 28,993 output tokens | 954 to 23,479 | simpler games |

The blog's "we provide Astra ... the corresponding network" means the network's shape: its logs show that every
prompt says "EVERY WEIGHT STARTS AT 0" and gives no weight values, and this is what we do.
