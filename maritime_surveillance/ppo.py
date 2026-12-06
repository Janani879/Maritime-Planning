"""Genuine SB3 PPO controller for sequential dual-pheromone search."""
from dataclasses import dataclass
from time import perf_counter

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

from .phase2_problem import EPS, ratio
from .phase2_search import Budget, Parameters, Search

TRAIN_MONTHS = tuple(range(2, 9))
VALIDATION_MONTHS = (9, 10)
TEST_MONTHS = (11, 12)


@dataclass(frozen=True)
class ActionBounds:
    low: tuple[float, float, float] = (.05, .02, .02)
    high: tuple[float, float, float] = (.95, .50, .50)

    def __post_init__(self):
        lo, hi = np.asarray(self.low), np.asarray(self.high)
        if lo.shape != (3,) or hi.shape != (3,) or np.any(~np.isfinite(lo + hi)):
            raise ValueError("Specify three finite lower and upper action bounds.")
        if np.any(lo < 0) or np.any(hi > 1) or np.any(lo >= hi):
            raise ValueError("Invalid pheromone action bounds.")

    def map(self, action):
        low, high = np.asarray(self.low), np.asarray(self.high)
        action = np.asarray(action)
        if action.shape != (3,) or not np.isfinite(action).all():
            raise ValueError("The controller action must have three finite values.")
        return Parameters(*(low + (np.clip(action, -1, 1) + 1) * (high - low) / 2))


def _summary(values, scale=1.):
    values = np.asarray(values) / scale
    if not values.size:
        return np.zeros(5)
    return np.r_[values.mean(), values.max(), np.quantile(values, [.25, .5, .75])]


def encode_state(search, use_gat=True):
    """Fixed 83-feature state; the no-GAT ablation zeros only the embedding block."""
    p = search.problem
    eligible = p.eligible
    if not eligible.any():
        eligible = np.ones(len(p.priority), dtype=bool)
    pending = p.eligible & ~search.best.covered
    observed = p.observational_uncertainty if p.observational_uncertainty is not None else np.zeros_like(p.priority)
    predictive = p.predictive_variance if p.predictive_variance is not None else np.zeros_like(p.priority)
    persistent = p.persistence if p.persistence is not None else np.zeros_like(p.priority)
    counts = np.array([sum(t.category == name for t in p.tasks) for name in ("priority", "information", "mixed")])
    deadline = p.deadline[p.high & p.available]
    elapsed = min((v.available_at for v in p.vessels if v.endurance > EPS), default=0.)
    remaining_priority = ratio(float(p.priority[pending].sum()), p.reference.priority)
    remaining_information = ratio(float(p.information[pending].sum()), p.reference.information)
    embedding = (np.tanh(p.embeddings[eligible].mean(axis=0)) if use_gat and p.embeddings is not None
                 and eligible.any() else np.zeros(32))
    values = np.r_[
        _summary(p.priority[eligible]), _summary(np.sqrt(predictive[eligible]), .20),
        _summary(p.information[eligible], .50), _summary(observed[eligible]), _summary(persistent[eligible]),
        np.tanh(counts / 12), counts / max(1, len(p.tasks)),
        np.tanh(sum(v.endurance > EPS for v in p.vessels)/3),
        ratio(sum(v.endurance*v.speed for v in p.vessels), p.reference.distance),
        ratio(len(p.completed), len(p.tasks)), _summary(np.maximum(0., deadline-elapsed), p.reference.lateness_hours),
        remaining_priority, remaining_information,
        np.tanh(search.best.objective), np.tanh(10*search.recent_improvement),
        ratio(search.stagnation, search.budget.iterations), search.diversity(search.tau_p),
        search.diversity(search.tau_i), search.solution_diversity,
        ratio(search.iteration, search.budget.iterations), search.last.vector(),
        embedding,
    ]
    return np.clip(values, -1, 1).astype(np.float32)


class SearchEnv(gym.Env):
    """Each action governs a block of ACO iterations on a sampled scenario."""

    metadata = {"render_modes": []}

    def __init__(self, problems, budget=Budget(iterations=10, ants=3, local_evaluations=0), *, interval=2,
                 use_gat=True, bounds=ActionBounds(), compute_weight=.002, terminal_weight=.15):
        if not problems or not 1 <= interval < budget.iterations:
            raise ValueError("PPO needs scenarios and at least two sequential actions per episode.")
        if min(compute_weight, terminal_weight) < 0:
            raise ValueError("Reward coefficients must be nonnegative.")
        self.problems, self.budget, self.interval, self.use_gat = problems, budget, interval, use_gat
        self.bounds, self.compute_weight, self.terminal_weight = bounds, compute_weight, terminal_weight
        size = len(encode_state(Search(problems[0], "ppo_dual", budget, capture=False), use_gat))
        self.observation_space = gym.spaces.Box(-1., 1., shape=(size,), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1., 1., shape=(3,), dtype=np.float32)
        self.search = None

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        index = int((options or {}).get("scenario", self.np_random.integers(len(self.problems))))
        problem = self.problems[index]
        self.search = Search(problem, "ppo_dual", self.budget, int(self.np_random.integers(2**31)), capture=False)
        return encode_state(self.search, self.use_gat), {"month": problem.month, "scenario": index}

    def step(self, action):
        if self.search is None or self.search.iteration >= self.budget.iterations:
            raise RuntimeError("Reset the search environment before stepping.")
        params = self.bounds.map(action)
        old, count = self.search.best.objective, self.search.evaluations
        for _ in range(min(self.interval, self.budget.iterations-self.search.iteration)):
            self.search.step(params)
        cost = self.search.evaluations - count
        objective = self.search.best.objective
        terminated = self.search.iteration == self.budget.iterations
        scale = self.budget.iterations * (self.budget.ants + self.budget.local_evaluations)
        reward = objective - old - self.compute_weight*cost/scale + self.terminal_weight*objective*terminated
        info = {"month": self.search.problem.month, "objective": objective, "evaluations": cost,
                "iteration": self.search.iteration, **vars(params)}
        return encode_state(self.search, self.use_gat), float(reward), terminated, False, info


class TrainingHistory(BaseCallback):
    def __init__(self):
        super().__init__()
        self.rows = []

    def _on_step(self):
        for info, reward, terminated in zip(self.locals["infos"], self.locals["rewards"], self.locals["dones"]):
            self.rows.append({**{k: info[k] for k in ("month", "objective", "evaluations",
                                                      "iteration", "mixing", "priority_evaporation",
                                                      "information_evaporation")},
                              "step": self.num_timesteps, "reward": float(reward),
                              "episode_end": bool(terminated)})
        return True


def train_controller(problems, budget, *, steps, seed, use_gat, interval, bounds=ActionBounds(),
                     rollout=32, batch=16, learning_rate=.0007):
    if any(p.month not in TRAIN_MONTHS for p in problems):
        raise ValueError("PPO training is restricted to February–August.")
    if steps < rollout or rollout % batch or batch < 2:
        raise ValueError("Training must contain a complete rollout and divisible minibatches.")
    env = SearchEnv(problems, budget, interval=interval, use_gat=use_gat, bounds=bounds)
    torch.set_num_threads(1)
    model = PPO("MlpPolicy", env, n_steps=rollout, batch_size=batch, n_epochs=4, learning_rate=learning_rate,
                gamma=.97, gae_lambda=.95, clip_range=.20, ent_coef=.01, vf_coef=.5, seed=seed,
                policy_kwargs={"net_arch": {"pi": [32, 32], "vf": [32, 32]}}, device="cpu", verbose=0)
    original = {name: p.detach().clone() for name, p in model.policy.named_parameters()}
    history = TrainingHistory()
    start = perf_counter()
    model.learn(total_timesteps=steps, callback=history, progress_bar=False)
    change = {name: float((p.detach() - original[name]).norm()) for name, p in model.policy.named_parameters()}
    actor_change = sum(v for k, v in change.items() if "policy_net" in k or "action_net" in k or k == "log_std")
    critic_change = sum(v for k, v in change.items() if "value_net" in k)
    if min(actor_change, critic_change) <= 0:
        raise RuntimeError("PPO did not update both actor and critic parameters.")
    return model, history.rows, {"seed": seed, "steps": model.num_timesteps, "sgd_epochs": model._n_updates,
                                 "actor_parameter_change": actor_change, "critic_parameter_change": critic_change,
                                 "use_gat": use_gat, "seconds": perf_counter()-start,
                                 "training_months": sorted({p.month for p in problems}),
                                 "validation_months": list(VALIDATION_MONTHS), "test_months": list(TEST_MONTHS),
                                 "controller_interval": interval, "checks": "actor and critic changed"}


def controller(model, use_gat=True, bounds=ActionBounds()):
    def parameters(search):
        action, _ = model.predict(encode_state(search, use_gat), deterministic=True)
        return bounds.map(action)
    return parameters

