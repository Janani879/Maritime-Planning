import math
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np


EARTH_KM = 6371.0088


def haversine_km(a: Sequence[float], b: Sequence[float]) -> float:
    lat1, lon1 = map(math.radians, (a[0], a[1]))
    lat2, lon2 = map(math.radians, (b[0], b[1]))
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    h = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    return 2 * EARTH_KM * math.asin(math.sqrt(h))


@dataclass
class RouteResult:
    routes: list[list[int]]
    distances: list[float]
    priority_coverage: float
    information_acquisition: float
    parameter_values: dict


class MaritimeACO:
    def __init__(
        self,
        points: np.ndarray,
        priority: np.ndarray,
        information: np.ndarray,
        base: tuple[float, float],
        n_vessels: int = 3,
        max_route_km: float = 1800.0,
        seed: int = 42,
    ) -> None:
        self.points = points
        self.priority = priority
        self.information = information
        self.base = base
        self.n_vessels = n_vessels
        self.max_route_km = max_route_km
        self.rng = np.random.default_rng(seed)
        n = len(points)
        self.tau_priority = np.ones((n, n), dtype=float)
        self.tau_information = np.ones((n, n), dtype=float)

    def solve(
        self,
        iterations: int = 40,
        ants: int = 12,
        lambda_priority: float = 0.65,
        priority_evaporation: float = 0.20,
        information_evaporation: float = 0.20,
        algorithm: str = "dual",
    ) -> RouteResult:
        n = len(self.points)
        if n == 0:
            return RouteResult([], [], 0.0, 0.0, {})

        best_routes: list[list[int]] | None = None
        best_score = -np.inf
        all_coordinates = np.vstack([np.asarray(self.base), self.points])
        dist = np.zeros((n + 1, n + 1), dtype=float)
        for i in range(n + 1):
            for j in range(n + 1):
                dist[i, j] = haversine_km(all_coordinates[i], all_coordinates[j])

        for _ in range(iterations):
            candidates: list[list[list[int]]] = []
            candidate_scores: list[float] = []
            for _ in range(ants):
                if algorithm == "greedy":
                    routes = self._greedy_routes(dist)
                elif algorithm == "aco":
                    routes = self._construct_routes(dist, 1.0, 0.0)
                else:
                    routes = self._construct_routes(
                        dist, lambda_priority, 1.0 - lambda_priority
                    )
                routes = [self._two_opt(route, dist) for route in routes]
                score = self._objective(routes)
                candidates.append(routes)
                candidate_scores.append(score)
                if score > best_score:
                    best_score = score
                    best_routes = [route[:] for route in routes]

            if algorithm not in {"greedy"}:
                self.tau_priority *= 1.0 - priority_evaporation
                self.tau_information *= 1.0 - information_evaporation
                for routes, score in zip(candidates, candidate_scores):
                    if score <= 0:
                        continue
                    for route in routes:
                        if not route:
                            continue
                        indices = [0] + [i + 1 for i in route]
                        for a, b in zip(indices[:-1], indices[1:]):
                            if a > 0:
                                a -= 1
                            if b > 0:
                                b -= 1
                            if a < n and b < n:
                                self.tau_priority[a, b] += score * self.priority[b]
                                self.tau_information[a, b] += score * self.information[b]

        routes = best_routes or []
        route_distances = []
        for route in routes:
            distances = self._route_distance(route, dist)
            route_distances.append(float(distances[0]) if distances else 0.0)
        visited = {task for route in routes for task in route}
        priority_coverage = float(np.mean([self.priority[i] for i in visited])) if visited else 0.0
        info_acquisition = float(np.mean([self.information[i] for i in visited])) if visited else 0.0
        return RouteResult(
            routes=routes,
            distances=route_distances,
            priority_coverage=priority_coverage,
            information_acquisition=info_acquisition,
            parameter_values={
                "lambda_priority": lambda_priority,
                "priority_evaporation": priority_evaporation,
                "information_evaporation": information_evaporation,
            },
        )

    def _greedy_routes(self, dist: np.ndarray) -> list[list[int]]:
        remaining = set(range(len(self.points)))
        routes: list[list[int]] = []
        for vessel in range(self.n_vessels):
            route: list[int] = []
            current = 0
            distance = 0.0
            while remaining:
                choices = list(remaining)
                values = [
                    (0.65 * float(self.priority[i]) + 0.35 * float(self.information[i]))
                    / (0.25 + dist[current, i + 1])
                    for i in choices
                ]
                chosen = choices[int(np.argmax(values))]
                leg = dist[current, chosen + 1]
                if distance + leg + dist[chosen + 1, 0] > self.max_route_km:
                    break
                route.append(chosen)
                remaining.remove(chosen)
                distance += leg
                current = chosen + 1
            routes.append(route)
        return routes

    def _construct_routes(
        self, dist: np.ndarray, priority_weight: float, information_weight: float
    ) -> list[list[int]]:
        remaining = set(range(len(self.points)))
        routes: list[list[int]] = []
        for _ in range(self.n_vessels):
            route: list[int] = []
            current = 0
            route_km = 0.0
            while remaining:
                choices = list(remaining)
                values = np.zeros(len(choices), dtype=float)
                for pos, task in enumerate(choices):
                    p = priority_weight * float(self.priority[task])
                    ig = information_weight * float(self.information[task])
                    pheromone_task = current - 1
                    tau = (
                        priority_weight * self.tau_priority[pheromone_task, task]
                        if current > 0
                        else 1.0
                    )
                    tau += (
                        information_weight * self.tau_information[pheromone_task, task]
                        if current > 0
                        else 1.0
                    )
                    leg = dist[current, task + 1]
                    if route_km + leg + dist[task + 1, 0] <= self.max_route_km:
                        values[pos] = max(tau, 1e-9) * (p + ig + 0.05) ** 2 / (1.0 + leg)
                if not np.any(values > 0):
                    break
                probs = values / values.sum()
                chosen = choices[int(self.rng.choice(len(choices), p=probs))]
                leg = dist[current, chosen + 1]
                route.append(chosen)
                remaining.remove(chosen)
                route_km += leg
                current = chosen + 1
            if route:
                routes.append(route)
        return routes

    def _objective(self, routes: Iterable[list[int]]) -> float:
        visited: set[int] = set()
        distances: list[float] = []
        for route in routes:
            visited.update(route)
        all_coordinates = np.vstack([np.asarray(self.base), self.points])
        for route in routes:
            if not route:
                distances.append(0.0)
                continue
            path = [self.base] + [tuple(self.points[i]) for i in route] + [self.base]
            distances.append(sum(haversine_km(a, b) for a, b in zip(path[:-1], path[1:])))
        if not visited:
            return 0.0
        priority = sum(float(self.priority[i]) for i in visited)
        information = sum(float(self.information[i]) for i in visited)
        total_distance = sum(distances)
        balance = np.std(distances) / (1.0 + np.mean(distances))
        return 1.5 * priority + 1.0 * information - 0.0008 * total_distance - 0.25 * balance

    def _two_opt(self, route: list[int], dist: np.ndarray) -> list[int]:
        if len(route) < 3:
            return route
        best = route[:]
        best_distance = self._route_distance([best], dist)[0]
        for i in range(len(best) - 1):
            for j in range(i + 1, len(best)):
                candidate = best[:i] + best[i:j + 1][::-1] + best[j + 1:]
                candidate_distance = self._route_distance([candidate], dist)[0]
                if candidate_distance < best_distance:
                    best = candidate
                    best_distance = candidate_distance
        return best

    def _route_distance(self, route: list[int] | list[list[int]], dist: np.ndarray) -> list[float]:
        if route and isinstance(route[0], int):
            routes = [route]
        else:
            routes = route
        distances = []
        for r in routes:
            if not r:
                distances.append(0.0)
                continue
            task_indices = [i + 1 for i in r]
            distance = dist[0, task_indices[0]]
            distance += sum(dist[a, b] for a, b in zip(task_indices[:-1], task_indices[1:]))
            distance += dist[task_indices[-1], 0]
            distances.append(float(distance))
        return distances
