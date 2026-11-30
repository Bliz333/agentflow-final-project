# AgentFlow + Flow-GRPO with LoRA (Qwen2.5-7B-Instruct) — INFO 7375 final project

**Team**: Tianyue Gao, Shizhao Han, Shancheng Mi, Hoi Shan Tang. Team repository:
[Bliz333/agentflow-final-project](https://github.com/Bliz333/agentflow-final-project) (public; submitted on
Canvas by its link).

**Part 3** (weight-space programming: GPT-6 Astra writes policy networks from scratch against the week 7 PPO, and
a PPO trainer for an open 7B model) is self-contained in [`part3/`](part3/README.md).

## Part 1 — Bamboogle

Replication of three Bamboogle rows of Table 1 of **AgentFlow** (Li et al., 2025,
[arXiv 2510.05592](https://arxiv.org/abs/2510.05592)): *Qwen-2.5-7B-Instruct*, *AgentFlow* (untrained)
and *AgentFlow w/ Flow-GRPO*, training the planner with **LoRA** instead of full fine-tuning. Part 2, on a
2025 dataset with train and test splits (KGQAGen-10k), is the last section.

| File | What it is |
|---|---|
| [`agentflow.py`](agentflow.py) | The AgentFlow loop (planner → executor → tool → verifier, then the solution generator), the official prompts, the tools and the judge |
| [`train.py`](train.py) | Flow-GRPO: 32 questions × 8 rollouts per step, outcome reward broadcast to every planner turn, group-normalised advantage, clipped objective + KL, LoRA |
| [`evaluate.py`](evaluate.py) | Bamboogle, KGQAGen-10k or LiveSearchBench (`--dataset`): `direct` (the base model alone) and `agentflow` (untrained or with an adapter, 3 trials) |
| [`retriever.py`](retriever.py) | Search-R1's E5 search over the 2018 Wikipedia dump (from our Search-R1 replication) |
| [`prep_index.py`](prep_index.py) | Builds `data/retrieval` from the files Search-R1 publishes (run once) |
| [`wikipedia.py`](wikipedia.py) | The official Wikipedia_Search_Tool on live Wikipedia (`--search wikipedia`, section 1) |
| [`google_search.py`](google_search.py) | The official Google_Search_Tool with DeepSeek's web search in place of Gemini (`--google-search`, section 1) |
| [`diagnose.py`](diagnose.py) | Where the reward differences within a group come from (section 1) |
| [`modal_app.py`](modal_app.py) | Runs `evaluate.py` and `train.py` on one Modal GPU, and prepares their data there |
| [`results/`](results/) | Evaluation results (without the per-question memory, 5 MB each) and training metrics per step |
| [`test_agentflow.py`](test_agentflow.py) | Tests without a GPU model: the loop with a scripted LLM, parsers, judge, the Flow-GRPO update on a tiny random model, checkpoints |
| [`cluster/`](cluster/) | Slurm scripts for the NEU Explorer cluster (1-hour links that resume from the last step) |

## 1. Results

Bamboogle, 125 questions. **Accuracy** is the official judge prompt run by DeepSeek V4.1 Flash, mean ±
standard deviation over 3 trials (temperature 0.7, at most 10 turns); exact match (EM) in brackets.

With the paper's tools except `Python_Coder_Tool` (`Base_Generator_Tool`, `Google_Search_Tool`,
`Wikipedia_Search_Tool`), in training and evaluation alike. Google Search is DeepSeek's web search in place of Gemini 2.5 Flash with Google
grounding, which is retired (end of this section); Wikipedia is Search-R1's local retriever over the 2018
dump:

| | paper | this replication |
|---|---|---|
| Qwen-2.5-7B-Instruct (no tools) | 12.0 | 18.4 [EM 10.4] |
| AgentFlow, untrained | 58.4 | **68.0 ± 1.7** [EM 22.1] |
| AgentFlow w/ Flow-GRPO (LoRA), step 30 | 69.6 | **71.2 ± 3.0** [EM 26.1] |
| (the paper's released planner, AgentFlow/agentflow-planner-7b, in our system) | 69.6 | 70.4 ± 1.7 [EM 21.3] |

- **Qwen-2.5-7B-Instruct**: the paper's 12.0 is Search-R1's exact-match number for this prompt; our
  exact match is 10.4 (13 of 125 against 15). The judge also accepts answers like "1837" for
  "20 June 1837", hence 18.4.
- **AgentFlow** is 9.6 points above the paper (`results/agentflow_google_local.json`); possible reasons, not
  tested: DeepSeek V4.1 Flash with its web search may be a stronger tool than Gemini 2.5 Flash was, and
  the judge is DeepSeek instead of GPT-4o.
- **Flow-GRPO** (`results/flow_grpo_google_step_0030.json`, run `flow_grpo_google`): +3.2 points paired by
  question (95 % bootstrap interval −1.9 to +8.3; 35 questions better, 22 worse), EM +4.0. The paper
  gains 11.2 from a lower start. The training reward stayed level (0.66 / 0.67 / 0.64 over steps 1–10 /
  11–20 / 21–30) while the planner moved from the base model (KL 0.15 per token at step 30); the trained
  planner calls Wikipedia more (505 instead of 286 calls over the 3 trials) and takes more turns (2.4
  instead of 1.9). Training stopped at 30 steps because of the search cost (steps 21–30 and the step-30
  evaluation together cost ¥8.2 of DeepSeek tokens at off-peak prices). Steps 1–20 ran on Explorer, 21–30
  on Modal (both one H200, same data). From step 20 on, rollouts of a step that send the same query share
  one search (steps 1–19 searched every query; the untrained evaluation too), to save tokens.
- **The paper's released planner** (`--planner-model AgentFlow/agentflow-planner-7b`: the authors' fully
  fine-tuned planner runs the next-step calls, the other modules stay on Qwen2.5-7B-Instruct;
  `results/agentflow_paper_planner.json`) gains as little in our system: +2.4 paired over the untrained
  planner (−2.7 to +7.5), the same as our 30-step LoRA (difference −0.8, −6.1 to +4.5). So the short
  training is not what keeps the gain small here. With today's strong search tool, a well-trained planner
  adds little over the untrained one, which already answers 68 %.
  - It was trained with gpt-4o-mini as the frozen modules and with the official tools' training names
    (`Ground_Google_Search_Tool`, `Wikipedia_RAG_Search_Tool`).
  - 25 of its 779 tool calls named no tool that our parser matched.

**Without the Google Search tool** (our first setup: `Base_Generator_Tool` and the local
`Wikipedia_Search_Tool` only):

| | paper | this replication |
|---|---|---|
| AgentFlow, untrained | 58.4 | 43.7 ± 2.0 [EM 14.7] |
| (AgentFlow, untrained, only the planner sampling) | | 45.3 ± 2.0 [EM 20.8] |
| AgentFlow w/ Flow-GRPO (LoRA), step 30 / 60 / 90 | 69.6 | 46.1 ± 1.0 / 46.9 ± 1.4 / 44.3 ± 1.6 [EM 14.9 / 17.9 / 15.5] |
| (Flow-GRPO with the frozen modules greedy in training, step 60) | | 44.5 ± 3.1 [EM 16.8] |
| (same with 96 questions per step, step 30 / 60) | | 46.7 ± 2.6 / 45.3 ± 1.4 [EM 17.6 / 15.5] |

- **AgentFlow** is then 15 points below the paper because its search tool is not the paper's: the official
  Bamboogle setup's "Google Search" is Gemini 2.5 Flash answering with Google grounding, ours is
  Search-R1's top-3 passages from the 2018 Wikipedia dump. Our teammates' independent TRL
  implementation with the same retriever gets 41–43 % (judged by Qwen2.5-7B-Instruct). With live
  Wikipedia and a Google Search tool (DeepSeek's web search standing in for Gemini, end of this section)
  untrained AgentFlow gets 65.1, 6.7 points above the paper.
- **Flow-GRPO** did not measurably improve AgentFlow within 100 steps. Paired by question against the
  untrained system, steps 30 / 60 / 90 are +2.4 / +3.2 / +0.5 points, every 95 % bootstrap interval
  includes 0 (step 60: −2.1 to +8.8). The training reward stayed flat (about 0.59) while the planner
  moved away from the base model (KL to the base 0.45 per token at step 100), and runs with learning
  rates 1e-4 and 3e-5, which see the same questions at every step, got the same rewards (mean paired
  difference −0.004 over 37 steps). Training with the frozen modules greedy, so that the reward
  differences within a group come from the planner alone (below), did not help either: +0.8 at step 60,
  and with 96 questions per step (about 24 groups with a training signal per step instead of 8) +2.9 / +1.6
  at steps 30 / 60, again with intervals that include 0.

| Run (`results/metrics/`) | Setting | Steps |
|---|---|---|
| `flow_grpo_google` | the main run, with Google Search: every module at 0.7, learning rate 1e-4 | 30 |
| `flow_grpo_lr1e-4` | without Google Search: every module at 0.7, learning rate 1e-4 | 101 |
| `flow_grpo_lr3e-5` | learning rate 3e-5, stopped when its rewards matched the 1e-4 run | 37 |
| `flow_grpo_lr1e-4_greedy` | frozen modules greedy (`--module-temperature 0`) | 75 |
| `flow_grpo_greedy_q96` | frozen modules greedy, 96 questions per step | 72 |

The first three runs used the reward rule on substrings, the last one whole words, as `train.py` now does (a
golden "8" no longer matches "1988"), which changes the reward only for the 3.4 % of training
questions with a golden answer of at most two characters.

**Why the planner does not learn here** (`diagnose.py`, `results/diagnose.json`: 64 unseen training
questions × 8 rollouts, at most 3 turns; run while the reward still matched substrings, not whole words):

| | reward | groups with equal rewards | best of 8 |
|---|---|---|---|
| A every module samples at 0.7 (training default) | 0.578 | 53 % | 0.766 |
| B only the planner samples | 0.594 | 64 % | 0.734 |
| C the planner is greedy, the other modules sample | 0.574 | 53 % | 0.797 |
| D as A, planner after 30 steps at 1e-4 | 0.576 | 64 % | 0.734 |

- GRPO learns only from groups whose 8 rollouts get different rewards. With the planner greedy (C)
  as many groups differ as with everything sampled (A), more than with only the planner sampling (B):
  a large part of the reward differences the planner is credited with comes from the frozen executor,
  verifier and generator, which it cannot learn from.
- The trained planner changed its behaviour (5.1 instead of 3.6 distinct first tool calls per group)
  but not the reward on these questions (D − A = −0.002 ± 0.020 per question).
- The room is small: best of 8 is 0.77 against a mean of 0.58, and the planner picks the Wikipedia
  search for 98 % of its tool calls. Choosing a tool, which in the paper's setup decides between
  Wikipedia and the Gemini-backed Google Search, leaves it little to improve here.

**Is a better Wikipedia tool the missing piece? No.** `wikipedia.py` implements the official
`Wikipedia_Search_Tool` as its code intends: Wikipedia's search (10 titles), the LLM picks up to 3 pages
from the titles, each page is cut into 200-word chunks, the 10 chunks closest to the query (E5) are kept,
and the LLM answers from them, all with the official prompts and Qwen2.5-7B-Instruct as the tool's LLM.
(In the released official code the per-page step never runs: the tool's `model_string` is never set,
creating the page tool raises, and the tool returns only titles with 100-character abstracts.) Untrained
AgentFlow with it, on live Wikipedia (`results/agentflow_live_wikipedia.json`):

| Untrained AgentFlow, Wikipedia_Search_Tool | Bamboogle accuracy | EM | turns |
|---|---|---|---|
| Search-R1's local retriever (2018 dump, top 3 passages) | 43.7 ± 2.0 | 14.7 | 5.5 |
| Official tool on live Wikipedia | 44.3 ± 1.9 (45.6 / 41.6 / 45.6) | 16.8 | 2.6 |

The two tools are equally accurate (paired by question +0.5 points, 95 % interval −6.4 to +7.5). The
official tool's synthesized answer lets the verifier stop earlier (25 instead of 107 of the 375 runs use
all 10 turns), but it does not answer more questions; 5 % of its searches find nothing, nearly all
queries written as whole questions. (Wikimedia refuses bursts of requests with HTTP 429; a first run that
counted refused requests as empty searches scored 39.5 and is discarded.) So the gap to the paper's 58.4
is not the Wikipedia tool but the paper's Google Search tool, Gemini 2.5 Flash answering with Google
grounding, a much stronger model than any module here.

**With the paper's Google Search tool: 65.1.** `google_search.py` is the official `Google_Search_Tool`,
which sends the query unchanged to Gemini 2.5 Flash with Google Search grounding and returns its answer
with "[n](url)" citations. Gemini 2.5 Flash is closed to new API users and retired on 1 December 2026, so
DeepSeek's server-side web search stands in for it (`deepseek-flash`, i.e. DeepSeek-V4.1-Flash, thinking
off; the query goes to it unchanged, the citations are added the same way, and the planner sees the
official tool description). Untrained AgentFlow with both search tools
(`--search wikipedia --google-search`, `results/agentflow_google_search.json`):

| Untrained AgentFlow | Bamboogle accuracy | EM | turns |
|---|---|---|---|
| Wikipedia_Search_Tool only (live Wikipedia, above) | 44.3 ± 1.9 | 16.8 | 2.6 |
| + Google_Search_Tool (DeepSeek web search) | **65.1 ± 2.9** (61.6 / 68.8 / 64.8) | 19.2 | 1.6 |

- Paired by question +20.8 points (95 % interval +13.6 to +28.0; 60 questions better, 14 worse), and
  +18.1 over the best Flow-GRPO adapter (step 60, trained without this tool).
- The planner calls Google Search for 59 % of its tool calls (Wikipedia 40 %). 283 of the 375 runs use
  it and are right 70 % of the time, against 49 % for the runs that do not.
- Leakage: 3 of the 359 Google Search results cite a page that contains Bamboogle's answers (a GitHub
  commit, a copy of the dataset on Hugging Face); counting those 3 runs as wrong gives 64.3.
- So the paper's numbers rest mostly on this tool: a strong model searching the web answers most of
  Bamboogle's two-hop questions in one call. Without it the planner had little to choose (98 % of its
  calls went to Wikipedia); with it, which tool to call and what to ask become real choices, the ones
  Flow-GRPO trains. Flow-GRPO with this tool: the first table of this section.

## 2. Setup

**As in the paper**: four modules on Qwen2.5-7B-Instruct with the official prompts (text-only branch,
"direct" final output); only the planner's next-step calls are trained; Flow-GRPO with 32 questions × 8
rollouts per step, 4 updates per step, clip 0.2 / 0.3, KL 0.001 to the base model, token-mean loss over
the minibatch, temperature 0.7 in training, at most 2048 planner tokens, at most 3 turns in training and
10 in evaluation, the official judge prompt.

**Different from the paper or its official code**. The paper is arXiv 2510.05592; the code is
[lupantech/AgentFlow](https://github.com/lupantech/AgentFlow), `train/config.yaml` and `test/bamboogle/run.sh`.
Where the paper and its code disagree we follow the paper, except for Google Search, which the paper does
not specify.

| | paper | official code | ours | why |
|---|---|---|---|---|
| Training | full fine-tuning | learning rate 1e-6 | LoRA (r 16, α 32, all linear layers), learning rate 1e-4 | the assignment asks for LoRA; 1e-5 barely moved the LoRA policy in our team's runs |
| Training data | Search-R1 + DeepMath | FlashRAG's NQ train + DeepMath-103K, about 180k questions | Search-R1's NQ + HotpotQA, no DeepMath | the benchmarks are search questions |
| Training length | not stated | 5 epochs, about 28,000 steps of 32 questions | 30 steps, 960 questions | DeepSeek's search costs about ¥0.6 per step |
| Frozen modules in training | Qwen2.5-7B-Instruct | gpt-4o-mini | Qwen2.5-7B-Instruct | as the paper; gpt-4o-mini is paid and leaves OpenAI's API on 14 January 2027 |
| Frozen modules in evaluation | Qwen2.5-7B-Instruct | Qwen2.5-7B-Instruct through DashScope | the same weights through vLLM | |
| Base_Generator_Tool | Qwen2.5-7B-Instruct | gpt-4o-mini | Qwen2.5-7B-Instruct | as the paper |
| Python_Coder_Tool | Qwen2.5-7B-Instruct | Qwen2.5-Coder-7B through DashScope | left out | Bamboogle and LiveSearchBench are fact lookups |
| Google_Search_Tool | "searches the web and returns a summarization of Top-K search results" | Gemini 2.5 Flash with Google Search grounding (thinking on by default), from the first commit; no other search API in the repository | DeepSeek V4.1 Flash with its server-side web search, thinking off | Gemini 2.5 Flash is closed to new API users and retired on 1 December 2026; DeepSeek's thinking search costs several times more |
| Wikipedia_Search_Tool | | Wikipedia search, gpt-4o-mini picks pages, OpenAI text-embedding-3-small ranks chunks, gpt-4o-mini answers; the page step never runs (`model_string` is not set) | Search-R1's local E5 retriever over the 2018 dump; the official design with E5 and Qwen on live Wikipedia is `--search wikipedia` | live Wikipedia refuses training-scale traffic (HTTP 429); untrained, both score the same (43.7 / 44.3) |
| Judge | an LLM judge | GPT-4o, official prompt | DeepSeek V4.1 Flash, official prompt, thinking off | GPT-4o left ChatGPT in February 2026, leaves the API on 14 January 2027 and needs a paid key |
| Training reward | correctness of the final answer (0 / 1) | not checked | whole-word match of a golden answer (FlashRAG's accuracy rule) | the DeepSeek judge answers only about 40 requests a minute (below) |
| Evaluation sampling | not stated | temperature 0, one run | temperature 0.7 in every module, mean ± standard deviation of 3 runs | to see the spread: the search tool is random by itself (4 identical requests to DeepSeek's web search gave 4 different answers, also at temperature 0) |
| The web | Google in 2025 | | DeepSeek's search in November 2026 | the web changes; some of the benchmarks' answers are now online, and under 1 % of search results cite them |

**Training reward**: the reward is a rule, not an LLM judge. The DeepSeek API answers only about 40
requests a minute, which made judging 75 % of a training step. The local Qwen2.5-7B-Instruct as judge
rejected 39 % of the answers DeepSeek accepts. On 500 Bamboogle answers the rule agrees with DeepSeek 92 %
of the time (Qwen as judge: 86 %, exact match: 80 %).

## 3. How to run

Tests need no GPU: `python -m pytest -q test_agentflow.py`. Training and evaluation need one GPU with
141 GB (H200) for training, 80 GB for evaluation, and about 110 GB of disk for the retrieval data.

**Environment** (cluster nodes have CUDA 12.x drivers, hence the `cu129` builds):

```bash
uv venv --seed --python 3.12 /scratch/$USER/envs/agentflow   # the path cluster/env.sh uses
uv pip install --python /scratch/$USER/envs/agentflow/bin/python --index-strategy unsafe-best-match \
  --extra-index-url https://download.pytorch.org/whl/cu129 \
  "torch==2.13.0+cu129" "torchvision==0.28.0+cu129" "torchaudio==2.11.0+cu129" \
  "vllm @ https://github.com/vllm-project/vllm/releases/download/v0.32.0/vllm-0.32.0+cu129-cp38-abi3-manylinux_2_28_x86_64.whl" \
  -r requirements.txt
```

**Data** (in `data/` next to the code):

```bash
hf download --repo-type dataset PeterJinGo/nq_hotpotqa_train --local-dir data/nq_hotpotqa_train
hf download --repo-type dataset PeterJinGo/wiki-18-corpus --local-dir data/wiki-18-corpus
hf download --repo-type dataset PeterJinGo/wiki-18-e5-index --local-dir data/wiki-18-e5-index
curl -L -o data/bamboogle.csv "https://docs.google.com/spreadsheets/d/1jwcsA5kE4TObr9YHn9Gc-wQHYjTbLhDGx6tmIzMhl_U/export?format=csv&gid=0"
python prep_index.py --index-dir data/wiki-18-e5-index --corpus data/wiki-18-corpus/wiki-18.jsonl.gz --out data/retrieval
export HF_HOME=/scratch/$USER/hf-home    # the jobs run with HF_HUB_OFFLINE=1 and read the models from here
hf download Qwen/Qwen2.5-7B-Instruct
hf download intfloat/e5-base-v2
```

**Judge**: an OpenCode Go key in `~/.config/info7375/judge.env` as `OPENCODE_GO_API_KEY=...` (any
OpenAI-compatible API works by changing `JUDGE_URL` / `JUDGE_MODEL` in `agentflow.py`).
`--google-search` needs a DeepSeek key (platform.deepseek.com) in `~/.config/info7375/deepseek.env` as
`DEEPSEEK_API_KEY=...`; OpenCode Go does not pass DeepSeek's web search through.

**On the NEU Explorer cluster** the scripts expect `/scratch/$USER/info7375-w9/{code,data,runs,results,logs}`
(code = this repository, `code/data` a link to `../data`); set your Slurm account (`-A`) in
`cluster/*.sbatch`.

On Modal (an H100 for evaluation, an H200 for training; the 16-minute live-Wikipedia evaluation cost
about $1.1). The judge key, and for `--google-search` the DeepSeek key, must be in the environment, e.g.
`set -a; . ~/.config/info7375/judge.env; . ~/.config/info7375/deepseek.env; set +a`. Google Search costs
about 5k DeepSeek tokens per search (about ¥5 per 1,000 off-peak, twice that in Beijing's working hours;
in training, a step makes about 260 calls, fewer after repeated queries are merged); DeepSeek lowers the
allowed concurrency when the balance is low:

```bash
modal run modal_app.py::check                     # CPU only: build the image, run the tests
modal run modal_app.py::prep                      # CPU only, once (10 minutes): retrieval data, training questions
modal run modal_app.py --args "--mode agentflow --search wikipedia --vllm-mem 0.85" --out results/agentflow_live_wikipedia.json
modal run modal_app.py --args "--mode agentflow --search wikipedia --google-search" --out results/agentflow_google_search.json
modal run modal_app.py::train --args "--out /runs/flow_grpo_google --resume --steps 30 --google-search"
modal run modal_app.py --args "--mode agentflow --google-search --retrieval /data/retrieval \
  --adapter /runs/flow_grpo_google/adapters/step_0030" --out results/flow_grpo_google_step_0030.json
```

```bash
W=/scratch/$USER/info7375-w9
sbatch -J eval cluster/eval.sbatch --mode direct --out $W/results/direct.json
sbatch -J eval cluster/eval.sbatch --mode agentflow --out $W/results/agentflow.json
sbatch -J flow_grpo cluster/train.sbatch --steps 200 --lr 1e-4   # a chain of 1-hour links
sbatch -J flow_grpo_google cluster/train.sbatch --steps 30 --lr 1e-4 --google-search
sbatch -J eval cluster/eval.sbatch --mode agentflow --google-search --planner-model AgentFlow/agentflow-planner-7b \
  --vllm-mem 0.3 --out $W/results/agentflow_paper_planner.json   # two models: H200
sbatch -J flow_grpo_greedy cluster/train.sbatch --steps 200 --lr 1e-4 --module-temperature 0
sbatch -J eval cluster/eval.sbatch --mode agentflow --adapter $W/runs/flow_grpo/adapters/step_XXXX \
  --out $W/results/flow_grpo.json
python diagnose.py --adapter $W/runs/flow_grpo/adapters/step_0030 --out $W/results/diagnose.json   # one GPU
```

## Part 2 — KGQAGen-10k

**Dataset**: KGQAGen-10k (Zhang et al., 2025, [arXiv 2505.23495](https://arxiv.org/abs/2505.23495), NeurIPS 2025
Datasets and Benchmarks, CC BY 4.0), which the AgentFlow paper does not use. Its multi-hop questions are
generated from Wikidata around Wikipedia's vital articles, and each answer is a short list of entity names
(1.4 on average). We use its official splits ([lianglz/KGQAGen-10k](https://huggingface.co/datasets/lianglz/KGQAGen-10k)
at commit `145034b`): train 8,629 and test 1,079 questions, with no question in both. Example: "Which film,
directed and written by a male Chinese citizen from Shanghai who is part of the second generation of Chinese
cinema, fits these criteria?" → Confucius.

**What we ran**, with the same system as Part 1's main table (Google Search through DeepSeek, the local
2018 Wikipedia retriever, the same judge):

1. **Training**: Flow-GRPO on KGQAGen's train split from the base model, with Part 1's settings
   (32 questions × 8 rollouts, 30 steps, LoRA, learning rate 1e-4); run `flow_grpo_kgqa`.
2. **Evaluation** on the first 500 test questions, at temperature 0 with one run, as the official
   evaluation script does.

| KGQAGen-10k test, first 500 questions | accuracy | EM | turns |
|---|---|---|---|
| 1. Qwen-2.5-7B-Instruct (no tools) | 30.8 | 25.0 | |
| 2. AgentFlow, untrained | 70.0 | 16.8 | 2.56 |
| 3. AgentFlow w/ Flow-GRPO, Part 1 checkpoint (NQ + HotpotQA, step 30) | 72.6 | 25.8 | 2.80 |
| 4. AgentFlow w/ Flow-GRPO, Part 2 checkpoint (KGQAGen train, step 30) | **73.4** | 17.4 | 1.58 |

(`results/kgqa_direct.json`, `kgqa_agentflow.json`, `kgqa_part1_step_0030.json`, `kgqa_part2_step_0030.json`;
the training metrics are `results/metrics/flow_grpo_kgqa.jsonl`.) Paired by question, with 95 % bootstrap
intervals:

| | accuracy | EM |
|---|---|---|
| row 3 − row 2 (Flow-GRPO trained on generic data) | +2.6 (−0.6 to +5.8) | +9.0 (+4.8 to +13.2) |
| row 4 − row 2 (Flow-GRPO trained on this task) | +3.4 (+0.0 to +6.8) | +0.6 (−3.0 to +4.2) |
| row 4 − row 3 | +0.8 (−2.2 to +3.8) | −8.4 (−12.2 to −4.6) |

- **Generalization**: the checkpoint trained on generic search data (row 3) is as accurate as the one
  trained on this task (row 4), 0.8 points apart. That is the assignment's sign that Flow-GRPO
  generalizes to a new task.
- **Training changed how the planner works.** Both trained planners gain 3 points over the untrained one;
  only row 4's gain reaches the edge of significance. The task-trained planner (row 4) learned to rely on
  Google Search: it makes 102 Wikipedia calls instead of 477 and stops after 1.6 turns instead of 2.6,
  for slightly higher accuracy. The generic checkpoint (row 3) instead raises exact match by 9 points.
- **Training reward**: flat at the level of the untrained system. It averaged 0.61 / 0.58 / 0.62 over
  steps 1–10 / 11–20 / 21–30; a linear fit gives +0.0007 per step (95 % interval −0.0018 to +0.0032). As in
  Part 1, 61 % of the groups of 8 rollouts had equal rewards and gave no training signal.
- **Tool results are cut at 8,000 characters** (`agentflow.RESULT_CHARS`). Row 4's first evaluation
  crashed because a few web search answers (up to 36,000 characters) overflowed the 32k-token context;
  the official code cuts at 100,000 characters, for engines with 128k-token contexts. Rows 2 and 3 ran
  before the cut; 5 and 4 of their roughly 1,300 tool results were longer.
- **Cost**: about ¥86 of DeepSeek tokens in total, including one crashed evaluation. Training took about
  ¥2 per step: KGQAGen's long multi-hop questions make DeepSeek search several times per call. GPUs were
  Explorer H200s.

```bash
W=/scratch/$USER/info7375-w9
K="--dataset kgqagen --limit 500 --trials 1 --temperature 0"
sbatch -J flow_grpo_kgqa cluster/train.sbatch --dataset kgqagen --steps 30 --lr 1e-4 --google-search
sbatch -J eval cluster/eval.sbatch $K --mode direct --out $W/results/kgqa_direct.json
sbatch -J eval cluster/eval.sbatch $K --mode agentflow --google-search --out $W/results/kgqa_agentflow.json
sbatch -J eval cluster/eval.sbatch $K --mode agentflow --google-search \
  --adapter $W/runs/flow_grpo_google/adapters/step_0030 --out $W/results/kgqa_part1_step_0030.json
sbatch -J eval cluster/eval.sbatch $K --mode agentflow --google-search \
  --adapter $W/runs/flow_grpo_kgqa/adapters/step_0030 --out $W/results/kgqa_part2_step_0030.json
```

### Also: LiveSearchBench 2025 (evaluation only)

We first ran Part 2 on this benchmark, before the assignment asked for a dataset with a train split.
LiveSearchBench has only test sets, so it is kept here as an extra evaluation of Part 1's checkpoint.

**Dataset**: LiveSearchBench (Zhou et al., 2025, [arXiv 2511.01409](https://arxiv.org/abs/2511.01409), November
2025, CC BY 4.0), which the AgentFlow paper does not use. Its questions are generated from changes in
Wikidata, and each has one answer checked with SPARQL. We use its 2025 set: 300 questions from the
[repository](https://github.com/hengzzzhou/LiveSearchbench) at commit `e0286dc`, split into level 1 (150
single-fact questions), level 2 (100 questions with several constraints) and level 3 (50 questions with
obfuscated descriptions). Level 1 is adversarial: 83 of its 150 questions are ones the authors' models
never answered correctly in 4 tries.

**Same system as Part 1's main table**:
- the same tools (Google Search through DeepSeek, Search-R1's local 2018 Wikipedia retriever);
- the same judge, 3 trials at temperature 0.7, at most 10 turns;
- the same Flow-GRPO adapter: step 30, trained on NQ + HotpotQA.

| LiveSearchBench 2025, 300 questions | accuracy | EM | level 1 / 2 / 3 |
|---|---|---|---|
| Qwen-2.5-7B-Instruct (no tools) | 10.7 | 4.3 | 14.7 / 6.0 / 8.0 |
| AgentFlow, untrained | 56.7 ± 0.7 | 9.9 | 59.6 / 61.0 / 39.3 |
| AgentFlow w/ Flow-GRPO (LoRA), step 30 | **58.4 ± 0.4** | 13.2 | 58.4 / 63.0 / 49.3 |

(`results/lsb_direct.json`, `results/lsb_agentflow.json`, `results/lsb_flow_grpo_step_0030.json`)

- **Qwen-2.5-7B-Instruct** knows few of these 2025 facts (10.7). With web search, the agent answers 57.
- **Flow-GRPO**: +1.8 points paired by question (95 % interval −1.2 to +4.8; 58 questions better, 52
  worse). It gains +10 on level 3 (50 questions) and +3.3 in exact match.
- **Over both datasets** (425 questions):
  - accuracy: +2.2 (−0.4 to +4.8), not significant;
  - exact match: +3.5 (+1.2 to +5.9).

  The trained planner's answers match the golden answer's wording more often, and the accuracy gain stays
  within noise after 30 steps.
- **Answers are Wikidata labels.** The judge rejects partial names, e.g. "Lambeth" when the question asks
  for the full official name ("London Borough of Lambeth"). Some facts may also have changed since the
  dataset was built (August–September 2025).
- **Leakage**: 4 of about 3,000 Google Search results cite the benchmark itself.
- **Cost**: each AgentFlow evaluation took about 45 minutes of an H100. The two together used about 3,000
  searches and ¥25 of DeepSeek tokens.

```bash
modal run modal_app.py --args "--dataset livesearchbench --mode direct" --out results/lsb_direct.json
modal run modal_app.py --args "--dataset livesearchbench --mode agentflow --google-search --retrieval /data/retrieval" \
  --out results/lsb_agentflow.json
modal run modal_app.py --args "--dataset livesearchbench --mode agentflow --google-search --retrieval /data/retrieval \
  --adapter /runs/flow_grpo_google/adapters/step_0030" --out results/lsb_flow_grpo_step_0030.json
```
