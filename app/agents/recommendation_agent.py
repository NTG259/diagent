"""Recommendation Agent: rolls out the trained DQN policy on the lifestyle simulator
to propose a month-by-month intervention plan. Safety rule = action mask."""
from __future__ import annotations

from functools import lru_cache

import torch

from app import config
from ml.rl_environment import ACTIONS, DiabetesLifestyleEnv
from ml.torch_models import QNetwork
from ml.train_rl_agent import masked_argmax


def profile_to_state(profile: dict, risk_probability: float | None = None) -> dict:
    """Map user inputs to simulator state; HbA1c estimated if not measured."""
    if profile.get("hba1c"):
        hba1c = float(profile["hba1c"])
    elif profile.get("glucose_fasting"):
        hba1c = (float(profile["glucose_fasting"]) + 46.7) / 28.7  # ADAG relation (approximation)
    else:
        hba1c = 5.4 + 3.0 * (risk_probability or 0.3)
    active = profile.get("PhysActivity", profile.get("active", 0))
    diet = (profile.get("Fruits", 0) + profile.get("Veggies", 0)) / 2
    return {"hba1c": round(hba1c, 2), "bmi": float(profile.get("BMI", profile.get("bmi", 25))),
            "activity": 0.55 if active else 0.15, "diet": 0.15 + 0.4 * diet,
            "motivation": float(profile.get("motivation", 0.6))}


class RecommendationAgent:
    name = "Recommendation Agent (DQN)"

    def __init__(self):
        ck = torch.load(config.MODELS_DIR / "rl_dqn.pt", weights_only=False)
        self.q = QNetwork(ck["n_state"], ck["n_actions"])
        self.q.load_state_dict(ck["state"])
        self.q.eval()

    def plan(self, state: dict, months: int = 6) -> dict:
        env = DiabetesLifestyleEnv(noise=0.0, seed=0)
        env.reset(state)
        steps = []
        for month in range(1, months + 1):
            with torch.no_grad():
                qv = self.q(torch.tensor(env.observe())).numpy()
            valid = env.valid_actions()
            a = masked_argmax(qv, valid)
            _, r, _ = env.step(a)
            steps.append({"month": month, "action_id": a, "action": ACTIONS[a],
                          "masked_by_rule": len(valid) < len(ACTIONS),
                          "sim_hba1c": round(env.hba1c, 2), "sim_bmi": round(env.bmi, 1),
                          "reward": round(r, 3)})
        # counterfactual: no intervention ("maintain"), still subject to the safety mask
        base_env = DiabetesLifestyleEnv(noise=0.0, seed=0)
        base_env.reset(state)
        baseline = []
        for _ in range(months):
            valid = base_env.valid_actions()
            base_env.step(5 if 5 in valid else valid[0])
            baseline.append(round(base_env.hba1c, 2))
        return {"initial_state": state, "steps": steps, "baseline_hba1c": baseline,
                "note": "Kế hoạch sinh từ môi trường mô phỏng giáo dục; giá trị HbA1c/BMI là mô phỏng, không phải dự báo y khoa."}


@lru_cache(maxsize=1)
def get_recommendation_agent() -> RecommendationAgent:
    return RecommendationAgent()
