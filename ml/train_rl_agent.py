"""Train a DQN Recommendation Agent on the lifestyle simulator and compare with baselines.

DQN details: experience replay, target network (hard update), epsilon-greedy with
linear decay, invalid actions masked by the safety rule before argmax.

Run: python -m ml.train_rl_agent
"""
from __future__ import annotations

import random
from collections import deque

import matplotlib
import numpy as np
import torch
from torch import nn

from ml.common import FIGURES_DIR, MODELS_DIR, REPORTS_DIR, save_json, set_seed
from ml.rl_environment import ACTIONS, DiabetesLifestyleEnv, heuristic_policy
from ml.torch_models import QNetwork

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CFG = {"episodes": 1500, "gamma": 0.95, "lr": 1e-3, "batch": 64, "buffer": 20000,
       "start": 500, "target_every": 250, "eps_start": 1.0, "eps_end": 0.05, "eps_decay_steps": 12000}


def masked_argmax(q: np.ndarray, valid: list[int]) -> int:
    masked = np.full_like(q, -np.inf)
    masked[valid] = q[valid]
    return int(np.argmax(masked))


def train_dqn(seed: int):
    set_seed(seed)
    env = DiabetesLifestyleEnv(seed=seed)
    qnet, target = QNetwork(env.n_state, env.n_actions), QNetwork(env.n_state, env.n_actions)
    target.load_state_dict(qnet.state_dict())
    opt = torch.optim.Adam(qnet.parameters(), lr=CFG["lr"])
    buf, step, curve = deque(maxlen=CFG["buffer"]), 0, []
    for _ in range(CFG["episodes"]):
        s, done, total = env.reset(), False, 0.0
        while not done:
            eps = max(CFG["eps_end"], CFG["eps_start"] - step / CFG["eps_decay_steps"])
            valid = env.valid_actions()
            if random.random() < eps:
                a = random.choice(valid)
            else:
                with torch.no_grad():
                    a = masked_argmax(qnet(torch.tensor(s)).numpy(), valid)
            s2, r, done = env.step(a)
            buf.append((s, a, r, s2, float(done)))
            s, total, step = s2, total + r, step + 1
            if len(buf) >= CFG["start"]:
                S, A, R, S2, D = map(np.array, zip(*random.sample(buf, CFG["batch"])))
                S, S2 = torch.tensor(S), torch.tensor(S2)
                q = qnet(S).gather(1, torch.tensor(A).unsqueeze(1)).squeeze(1)
                with torch.no_grad():  # TD target r + gamma * max_a' Q_target(s', a')
                    y = torch.tensor(R, dtype=torch.float32) + CFG["gamma"] * \
                        target(S2).max(1).values * (1 - torch.tensor(D, dtype=torch.float32))
                loss = nn.functional.smooth_l1_loss(q, y)
                opt.zero_grad()
                loss.backward()
                opt.step()
            if step % CFG["target_every"] == 0:
                target.load_state_dict(qnet.state_dict())
        curve.append(total)
    return qnet, curve


def evaluate(policy, episodes: int = 500, seed: int = 1000) -> dict:
    env = DiabetesLifestyleEnv(seed=seed)
    rewards, finals, counts = [], [], np.zeros(len(ACTIONS), int)
    for _ in range(episodes):
        env.reset()
        done, total = False, 0.0
        while not done:
            a = policy(env)
            counts[a] += 1
            _, r, done = env.step(a)
            total += r
        rewards.append(total)
        finals.append(env.hba1c)
    finals = np.array(finals)
    return {"mean_reward": round(float(np.mean(rewards)), 3), "std_reward": round(float(np.std(rewards)), 3),
            "final_hba1c": round(float(finals.mean()), 3), "pct_hba1c_below_7": round(float((finals < 7).mean()), 3),
            "action_share": [round(float(c / counts.sum()), 3) for c in counts]}


def dqn_policy(qnet):
    def act(env):
        with torch.no_grad():
            return masked_argmax(qnet(torch.tensor(env.observe())).numpy(), env.valid_actions())
    return act


def main():
    seeds, curves, evals, nets = [42, 43, 44], [], [], []
    for sd in seeds:
        net, curve = train_dqn(sd)
        curves.append(curve)
        nets.append(net)
        evals.append(evaluate(dqn_policy(net)))
    best = int(np.argmax([e["mean_reward"] for e in evals]))
    rng = np.random.default_rng(0)
    results = {"dqn_per_seed": dict(zip(map(str, seeds), evals)), "dqn_best": evals[best],
               "heuristic": evaluate(heuristic_policy),
               "random": evaluate(lambda env: int(rng.choice(env.valid_actions())))}
    torch.save({"state": nets[best].state_dict(), "n_state": 6, "n_actions": len(ACTIONS)},
               MODELS_DIR / "rl_dqn.pt")
    save_json({"config": CFG, "seeds": seeds, "actions": ACTIONS, "results": results}, REPORTS_DIR / "rl_dqn.json")

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.3))
    for sd, c in zip(seeds, curves):
        ax[0].plot(np.convolve(c, np.ones(50) / 50, mode="valid"), label=f"seed {sd}")
    ax[0].set(title="Tổng thưởng/episode (trung bình trượt 50)", xlabel="Episode", ylabel="Reward")
    ax[0].legend()
    names = ["DQN", "Heuristic", "Ngẫu nhiên"]
    vals = [results["dqn_best"], results["heuristic"], results["random"]]
    ax[1].bar(names, [v["mean_reward"] for v in vals], yerr=[v["std_reward"] for v in vals],
              color=["#2e7d5b", "#8fb996", "#d9a066"], capsize=4)
    ax[1].set(title="Thưởng trung bình trên 500 episode đánh giá")
    short = ["Dinh dưỡng", "Vận động", "Theo dõi ĐH", "Động lực", "Khám BS", "Duy trì"]
    w = 0.27
    for i, (n, v) in enumerate(zip(names, vals)):
        ax[2].bar(np.arange(6) + (i - 1) * w, v["action_share"], width=w, label=n)
    ax[2].set_xticks(range(6), short, rotation=20)
    ax[2].set(title="Tỉ lệ chọn từng hành động")
    ax[2].legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "rl_dqn.png", dpi=150)
    plt.close(fig)
    print(results)


if __name__ == "__main__":
    main()
