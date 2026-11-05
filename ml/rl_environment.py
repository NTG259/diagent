"""Simulated lifestyle-intervention environment for the Recommendation (RL) agent.

EDUCATIONAL SIMULATOR ONLY - dynamics are hand-designed, not a clinical model.
One step = one month. The agent picks one intervention focus per month.

State (normalised to ~[0,1]): [hba1c, bmi, activity, diet, motivation, t/T]
Actions: see ACTIONS. Safety rule (from Rule Agent): when HbA1c >= 9% and the patient
has not seen a doctor yet in the episode, only "doctor visit" is allowed (action mask).
"""
from __future__ import annotations

import numpy as np

ACTIONS = [
    "Tư vấn dinh dưỡng (giảm tinh bột tinh chế, tăng rau xanh)",
    "Kế hoạch vận động (150 phút/tuần cường độ vừa)",
    "Tự theo dõi đường huyết tại nhà và ghi nhật ký",
    "Hỗ trợ động lực / tâm lý, đặt mục tiêu nhỏ",
    "Khám bác sĩ và xét nghiệm HbA1c để điều chỉnh điều trị",
    "Duy trì thói quen hiện tại (không thêm can thiệp)",
]
COST = np.array([0.05, 0.05, 0.05, 0.05, 0.30, 0.0])  # burden on the patient
DOCTOR = 4
HBA1C_MUST_SEE_DOCTOR = 9.0


class DiabetesLifestyleEnv:
    n_actions = len(ACTIONS)
    n_state = 6

    def __init__(self, horizon: int = 12, noise: float = 0.05, seed: int | None = None):
        self.T, self.noise = horizon, noise
        self.rng = np.random.default_rng(seed)

    # ---------- state handling ----------
    def reset(self, profile: dict | None = None) -> np.ndarray:
        r = self.rng
        p = profile or {}
        self.hba1c = float(p.get("hba1c", r.uniform(6.0, 11.0)))
        self.bmi = float(p.get("bmi", r.uniform(22, 38)))
        self.activity = float(p.get("activity", r.uniform(0.0, 0.6)))
        self.diet = float(p.get("diet", r.uniform(0.0, 0.6)))
        self.motivation = float(p.get("motivation", r.uniform(0.2, 0.9)))
        self.t, self.prev_action, self.saw_doctor = 0, None, False
        return self.observe()

    def observe(self) -> np.ndarray:
        return np.array([(self.hba1c - 5) / 7, (self.bmi - 18) / 22, self.activity, self.diet,
                         self.motivation, self.t / self.T], dtype=np.float32)

    def valid_actions(self) -> list[int]:
        """Action mask produced by the safety rule."""
        if self.hba1c >= HBA1C_MUST_SEE_DOCTOR and not self.saw_doctor:
            return [DOCTOR]
        return list(range(self.n_actions))

    # ---------- dynamics ----------
    def step(self, a: int):
        assert a in self.valid_actions(), "action violates safety rule"
        h0, b0, m = self.hba1c, self.bmi, self.motivation
        if a == 0:
            self.diet += 0.30 * m * (1 - self.diet)
        elif a == 1:
            self.activity += 0.30 * m * (1 - self.activity)
        elif a == 2:
            self.hba1c -= 0.12 * m
            self.motivation += 0.05
        elif a == 3:
            self.motivation += 0.30 * (1 - self.motivation)
        elif a == DOCTOR:
            self.hba1c -= 0.8 if self.hba1c >= 7.5 else 0.05  # treatment review by physician
            self.saw_doctor = True
        else:
            self.motivation += 0.03
        # fatigue when repeating the same focus, natural motivation decay, relapse of habits
        self.motivation -= 0.04 + (0.10 if a == self.prev_action else 0.0)
        relapse = 0.04 * (1 - self.motivation)
        self.diet = max(0.0, self.diet - relapse)
        self.activity = max(0.0, self.activity - relapse)
        # physiology (toy): good habits lower HbA1c and BMI, otherwise slow drift upward
        eps = self.rng.normal(0, self.noise)
        self.hba1c += 0.04 - 0.30 * (self.diet - 0.35) - 0.25 * (self.activity - 0.35) + eps
        self.bmi -= 0.35 * (self.diet + self.activity - 0.7)
        self.hba1c = float(np.clip(self.hba1c, 4.8, 13.0))
        self.bmi = float(np.clip(self.bmi, 17, 45))
        self.motivation = float(np.clip(self.motivation, 0.05, 1.0))
        self.diet, self.activity = min(self.diet, 1.0), min(self.activity, 1.0)
        self.t += 1
        self.prev_action = a
        reward = 2.0 * (h0 - self.hba1c) + 0.2 * (b0 - self.bmi) - COST[a]
        done = self.t >= self.T
        if done and self.hba1c < 7.0:
            reward += 1.0  # reached ADA general glycaemic target
        return self.observe(), float(reward), done


def heuristic_policy(env: DiabetesLifestyleEnv) -> int:
    """Hand-written baseline: doctor if poorly controlled, else fix the weakest habit."""
    if env.hba1c >= 7.5 and not env.saw_doctor:
        return DOCTOR
    if env.motivation < 0.4 and env.prev_action != 3:
        return 3
    order = [0, 1] if env.diet <= env.activity else [1, 0]
    return order[0] if env.prev_action != order[0] else order[1]
