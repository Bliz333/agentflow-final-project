"""PPO with LoRA that trains an open model (~7B) to be a weight-space programmer: to write, from scratch,
the weights of a policy network that plays a game, the task of experiment 5 (write.py).

Weight-space programming as an RL environment (tasks.py):
  state   the prompt: the game, its source, the input/output layout and the network (every weight 0)
  action  the reply, one token at a time; the episode ends with the reply
  reward  the score of the network the reply's edits block writes, played in the game on the CPU and
          normalised against the zero network and a reference; -1 if no edits block can be read
One PPO step (Schulman et al. 2017, as used on language models by Ouyang et al. 2022):
  1. sample one reply for each task of a batch of training tasks from the policy (LoRA on, temperature 1)
  2. play every reply's network in its game -> reward
  3. per-token reward: -kl_coef * (log pi - log pi_ref) on every token, plus the reward on the last one;
     pi_ref is the same model with the LoRA switched off, so it costs no extra memory
  4. advantages by GAE (gamma 1, lambda 0.95) from a value head on the last hidden state
  5. a few epochs of the clipped surrogate and the clipped value loss on minibatches; only the LoRA
     weights and the value head are trained

    python trainer.py --model Qwen/Qwen2.5-7B-Instruct --steps 1          # one step on one 80 GB GPU
    python trainer.py --model Qwen/Qwen2.5-0.5B-Instruct --batch 2 --minibatch 1 --max-new 256   # smoke test
"""
import argparse
import json
import multiprocessing as mp
import random
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

import tasks

SYSTEM = "Answer the user's request."  # the blog's neutral instructions


def logprobs_values(model, head, seqs, mask, n):
    """log pi of each of the last n tokens of every sequence (the reply) and the value of the state before it."""
    positions = (mask.cumsum(1) - 1).clamp(min=0)  # left padding
    out = model(input_ids=seqs, attention_mask=mask, position_ids=positions, output_hidden_states=True,
                logits_to_keep=n + 1, use_cache=False)
    logp = torch.log_softmax(out.logits[:, :-1].float(), dim=-1).gather(-1, seqs[:, -n:, None])[..., 0]
    return logp, head(out.hidden_states[-1][:, -n - 1:-1].float())[..., 0]


def masked_mean(x, mask):
    return (x * mask).sum() / mask.sum()


def rollout(model, tok, batch, args, temperature):
    """Replies to the tasks of `batch` (greedy at temperature 0), as the prompt+reply token ids, their
    attention mask, the mask of the reply tokens up to the end of the reply, and the decoded text."""
    chats = [tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": tasks.prompt(t)}],
                                     tokenize=False, add_generation_prompt=True) for t in batch]
    enc = tok(chats, return_tensors="pt", padding=True, padding_side="left").to(model.device)
    model.eval()
    with torch.no_grad():
        seqs = model.generate(**enc, do_sample=temperature > 0, temperature=temperature or None, top_p=1.0, top_k=0,
                              repetition_penalty=1.0,  # Qwen's default 1.05 would sample from another distribution
                              max_new_tokens=args.max_new, pad_token_id=tok.pad_token_id)
    reply = seqs[:, enc.input_ids.shape[1]:]
    ended = torch.isin(reply, torch.tensor(model.generation_config.eos_token_id, device=reply.device))
    valid = (ended.cumsum(1) - ended.long() == 0).float()  # up to and including the first end token
    texts = tok.batch_decode(reply, skip_special_tokens=True)  # generate pads after the end token
    return seqs, torch.cat([enc.attention_mask, valid.long()], dim=1), valid, texts


def ppo_step(model, head, optimizer, tok, batch, pool, args) -> dict:
    started = time.time()
    seqs, mask, valid, texts = rollout(model, tok, batch, args, args.temperature)
    n = valid.shape[1]
    rewards = torch.tensor(pool.starmap(tasks.reward, [(t, r) for t, r in zip(batch, texts)]), device=valid.device)
    with torch.no_grad():  # in minibatches: the log-softmax over the vocabulary is large
        chunks = torch.arange(len(batch)).split(args.minibatch)
        old_logp, old_values = map(torch.cat, zip(*[logprobs_values(model, head, seqs[i], mask[i], n) for i in chunks]))
        with model.disable_adapter():
            ref_logp = torch.cat([logprobs_values(model, head, seqs[i], mask[i], n)[0] for i in chunks])
        kl = (old_logp - ref_logp) * valid
        per_token = -args.kl_coef * kl
        last = valid.sum(1).long().clamp(min=1) - 1
        per_token[torch.arange(len(batch), device=last.device), last] += rewards
        values = old_values * valid
        advantages, gae = torch.zeros_like(values), torch.zeros(len(batch), device=values.device)
        for t in reversed(range(n)):  # gamma = 1; zero values and rewards after the end of the reply
            next_value = values[:, t + 1] if t + 1 < n else torch.zeros_like(gae)
            gae = per_token[:, t] + next_value - values[:, t] + args.lam * gae
            advantages[:, t] = gae
        returns = advantages + values
        mean, std = advantages[valid > 0].mean(), advantages[valid > 0].std()
        advantages = (advantages - mean) / (std + 1e-8)
    model.train()
    stats = []
    for _ in range(args.epochs):
        for idx in torch.randperm(len(batch)).split(args.minibatch):
            logp, v = logprobs_values(model, head, seqs[idx], mask[idx], n)
            ratio = (logp - old_logp[idx]).exp()
            a, m = advantages[idx], valid[idx]
            pg = -torch.minimum(ratio * a, ratio.clamp(1 - args.clip, 1 + args.clip) * a)
            v_clipped = old_values[idx] + (v - old_values[idx]).clamp(-args.clip_value, args.clip_value)
            vf = 0.5 * torch.maximum((v - returns[idx]) ** 2, (v_clipped - returns[idx]) ** 2)
            loss = masked_mean(pg, m) + args.vf_coef * masked_mean(vf, m)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for g in optimizer.param_groups for p in g["params"]], 1.0)
            optimizer.step()
            stats.append([masked_mean(pg, m).item(), masked_mean(vf, m).item(),
                          masked_mean(((ratio - 1).abs() > args.clip).float(), m).item()])
    pg, vf, clipfrac = torch.tensor(stats).mean(0).tolist()
    return {"reward": rewards.mean().item(), "readable": (rewards > -1).float().mean().item(),
            "kl": (kl.sum(1)).mean().item(), "reply_tokens": valid.sum(1).mean().item(), "pg_loss": pg,
            "vf_loss": vf, "clipfrac": clipfrac, "seconds": time.time() - started,
            "rewards": {t["id"]: r for t, r in zip(batch, rewards.tolist())}}


def evaluate(model, tok, tasks_, pool, args) -> dict:
    """The mean reward of one greedy reply per task, by family (week5 = the five week 5 games)."""
    rewards = {}
    for i in range(0, len(tasks_), args.batch):
        batch = tasks_[i:i + args.batch]
        texts = rollout(model, tok, batch, args, 0.0)[3]
        rewards.update(zip([t["id"] for t in batch], pool.starmap(tasks.reward, [(t, r) for t, r in zip(batch, texts)])))
    families = sorted({t["family"] for t in tasks_})
    return {"eval": {f: sum(rewards[t["id"]] for t in tasks_ if t["family"] == f) /
                        sum(t["family"] == f for t in tasks_) for f in families}, "eval_rewards": rewards}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--tasks", default=str(Path(__file__).resolve().parent / "data" / "train.jsonl"))
    parser.add_argument("--out", default="runs/trainer")
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--batch", type=int, default=16)     # tasks (one reply each) per PPO step
    parser.add_argument("--minibatch", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--max-new", type=int, default=2048)  # Astra's replies: 150-1,430 tokens; prompts 3.6k-9.8k
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--kl-coef", type=float, default=0.05)
    parser.add_argument("--clip", type=float, default=0.2)
    parser.add_argument("--clip-value", type=float, default=0.2)
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument("--lam", type=float, default=0.95)
    parser.add_argument("--eval", help="evaluation tasks (data/eval.jsonl), scored after the last step")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to(device)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                                             "gate_proj", "up_proj", "down_proj"]))
    head = torch.nn.Linear(model.config.hidden_size, 1).to(device)
    torch.nn.init.zeros_(head.weight)
    torch.nn.init.zeros_(head.bias)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad] + list(head.parameters()),
                                  lr=args.lr)
    train = [json.loads(line) for line in open(args.tasks)]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with mp.get_context("spawn").Pool(min(args.batch, 16)) as pool:  # plays the written networks on the CPU
        for step in range(1, args.steps + 1):
            metrics = {"step": step, **ppo_step(model, head, optimizer, tok, random.sample(train, args.batch), pool, args)}
            print(json.dumps({k: v for k, v in metrics.items() if k != "rewards"}), flush=True)
            with open(out / "metrics.jsonl", "a") as f:
                f.write(json.dumps(metrics) + "\n")
            model.save_pretrained(out / f"step_{step:04d}")
            torch.save(head.state_dict(), out / f"step_{step:04d}" / "value_head.pt")
        if args.eval:
            result = {"step": args.steps, **evaluate(model, tok, [json.loads(l) for l in open(args.eval)], pool, args)}
            print(json.dumps(result["eval"]), flush=True)
            with open(out / "eval.jsonl", "a") as f:
                f.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
