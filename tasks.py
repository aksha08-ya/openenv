"""
tasks.py - Three graded tasks for the Misinformation Containment Environment.
Each task returns a normalized score in [0.0, 1.0] as required by OpenEnv spec.

Tasks:
  easy   - 10 posts, easy difficulty only, forgiving thresholds
  medium - 20 posts, easy+medium difficulty, balanced thresholds
  hard   - 30 posts, all difficulties, strict thresholds

Uses original environment API: env.step(action_string), EnvState dataclass.
"""

import math
import time
import random as _rnd
from typing import Dict, Any, List, Optional
from environment import MisinformationEnv
from utils.logger import log_end


# ── Task Configurations ───────────────────────────────────────────────────────

TASK_CONFIGS = {
    "easy": {
        "name": "Basic Moderation",
        "description": (
            "Moderate 10 posts consisting only of clear-cut cases: "
            "obvious misinformation (credibility < 0.15) and clearly true content "
            "(credibility > 0.80, strong fact-check signal). No edge cases."
        ),
        "max_steps": 10,
        "difficulty_filter": ["easy"],
        "passing_threshold": 0.50,
        "full_marks_threshold": 0.85,
        "grading_weights": {
            "containment_efficiency": 0.40,
            "false_positive_rate_inv": 0.30,
            "platform_trust": 0.20,
            "spread_control": 0.10,
        },
    },
    "medium": {
        "name": "Balanced Moderation",
        "description": (
            "Moderate 20 posts including nuanced partially-true content, "
            "emotionally manipulative posts, and borderline cases requiring "
            "judgment between allow / flag / verify / block."
        ),
        "max_steps": 20,
        "difficulty_filter": ["easy", "medium"],
        "passing_threshold": 0.45,
        "full_marks_threshold": 0.80,
        "grading_weights": {
            "containment_efficiency": 0.35,
            "false_positive_rate_inv": 0.25,
            "platform_trust": 0.25,
            "spread_control": 0.15,
        },
    },
    "hard": {
        "name": "Expert Moderation",
        "description": (
            "Moderate 30 posts including all edge cases: high-virality fake news, "
            "politically sensitive nuanced content, emotionally manipulative posts "
            "with a grain of truth, and expert-level ambiguous scenarios."
        ),
        "max_steps": 30,
        "difficulty_filter": ["easy", "medium", "hard"],
        "passing_threshold": 0.40,
        "full_marks_threshold": 0.75,
        "grading_weights": {
            "containment_efficiency": 0.30,
            "false_positive_rate_inv": 0.25,
            "platform_trust": 0.25,
            "spread_control": 0.20,
        },
    },
}


# ── Grader ────────────────────────────────────────────────────────────────────

# ── Grading Suite ─────────────────────────────────────────────────────────────

class GradingSuite:
    """
    GradingSuite - Deterministic 0.0-1.0 scoring for task performance.
    Calculates a score based on weighted metrics provided in TASK_CONFIGS.

    Stability Guarantee: Identical metrics input always yields the same score.
    """

    def __init__(self, task_name: str):
        if task_name not in TASK_CONFIGS:
            raise ValueError(
                f"Unknown task '{task_name}'. Choose from: {list(TASK_CONFIGS)}"
            )
        self.task_name = task_name
        self.config = TASK_CONFIGS[task_name]

    @classmethod
    def grade_deterministic(
        cls,
        task_name: str,
        containment_efficiency_pct: float,
        false_positive_rate_pct: float,
        platform_trust_score: float,
        spread_control_score_pct: float,
    ) -> float:
        """Return a deterministic score in [0.0, 1.0] from raw metric values."""
        if task_name not in TASK_CONFIGS:
            raise ValueError(f"Unknown task '{task_name}'")
        weights = TASK_CONFIGS[task_name]["grading_weights"]

        containment = containment_efficiency_pct / 100.0
        fpr_inv = max(0.0, 1.0 - false_positive_rate_pct / 100.0)
        trust = max(0.0, min(1.0, (platform_trust_score - 40.0) / 60.0))
        spread = spread_control_score_pct / 100.0

        raw = (
            containment * weights["containment_efficiency"]
            + fpr_inv   * weights["false_positive_rate_inv"]
            + trust     * weights["platform_trust"]
            + spread    * weights["spread_control"]
        )
        return max(0.0, min(1.0, raw))

    def grade(self, metrics: Dict[str, Any]) -> Dict[str, Any]:
        """Grade metrics from env.get_metrics() and return a full grading report."""
        weights = self.config["grading_weights"]

        # Component scores (all normalized 0.0-1.0)
        containment = metrics.get("containment_efficiency", 0.0) / 100.0
        fpr = metrics.get("false_positive_rate", 100.0) / 100.0
        fpr_inv = max(0.0, 1.0 - fpr)
        # Trust: normalize from 40-100 range to 0-1
        trust_raw = metrics.get("platform_trust_score", 50.0)
        trust = max(0.0, min(1.0, (trust_raw - 40.0) / 60.0))
        spread = metrics.get("spread_control_score", 0.0) / 100.0

        # Weighted sum
        raw_score = (
            containment * weights["containment_efficiency"]
            + fpr_inv   * weights["false_positive_rate_inv"]
            + trust     * weights["platform_trust"]
            + spread    * weights["spread_control"]
        )

        score = max(0.0, min(1.0, raw_score))
        passed = score >= self.config["passing_threshold"]
        full_marks = score >= self.config["full_marks_threshold"]
        feedback = self._generate_feedback(metrics, score, containment, fpr, trust_raw)

        return {
            "task": self.task_name,
            "score": round(score, 4),
            "passed": passed,
            "full_marks": full_marks,
            "passing_threshold": self.config["passing_threshold"],
            "full_marks_threshold": self.config["full_marks_threshold"],
            "breakdown": {
                "containment_efficiency": round(containment, 4),
                "false_positive_rate_inverted": round(fpr_inv, 4),
                "platform_trust_normalized": round(trust, 4),
                "spread_control": round(spread, 4),
            },
            "raw_metrics": {
                "containment_efficiency_pct": metrics.get("containment_efficiency"),
                "false_positive_rate_pct": metrics.get("false_positive_rate"),
                "platform_trust_score": trust_raw,
                "spread_control_score": metrics.get("spread_control_score"),
                "total_reward": metrics.get("total_reward"),
                "final_score": metrics.get("final_score"),
                "steps_taken": metrics.get("steps_taken"),
                "actions_taken": metrics.get("actions_taken"),
            },
            "feedback": feedback,
        }

    def _generate_feedback(
        self, metrics: Dict[str, Any], score: float,
        containment: float, fpr: float, trust: float,
    ) -> str:
        lines = []
        if score >= self.config["full_marks_threshold"]:
            lines.append("Excellent moderation — near-perfect balance of safety and fairness.")
        elif score >= self.config["passing_threshold"]:
            lines.append("Passing performance. Some areas need improvement.")
        else:
            lines.append("Below passing threshold. Significant moderation issues detected.")

        if containment < 0.70:
            lines.append(f"Warning: Containment only {containment*100:.1f}%.")
        if fpr > 0.20:
            lines.append(f"Warning: False positive rate {fpr*100:.1f}%.")
        if trust < 60:
            lines.append(f"Critical: Platform trust low ({trust:.1f}/100).")

        return " | ".join(lines)



# ── Convenience Runner ────────────────────────────────────────────────────────

def run_task(
    task_name: str,
    actions_sequence: Optional[List[str]] = None,
    agent=None,
    seed: Optional[int] = None,
    shuffle: bool = True,
) -> Dict[str, Any]:
    """
    Run a complete task and return graded results.

    Args:
        task_name:        "easy", "medium", or "hard"
        actions_sequence: Optional list of action strings (for scripted testing)
        agent:            Optional agent with .act(state) -> str method
        seed:             Optional random seed
        shuffle:          Whether to shuffle posts (default True)

    Returns:
        Grading report dict with "score" in [0.0, 1.0]
    """
    if seed is not None:
        _rnd.seed(seed)

    config = TASK_CONFIGS[task_name]
    env = MisinformationEnv(
        shuffle=shuffle,
        max_steps=config["max_steps"],
        difficulty_filter=config["difficulty_filter"],
        difficulty_mode=task_name,
    )

    state = env.reset()
    done = False
    step_idx = 0

    while not done:
        if actions_sequence and step_idx < len(actions_sequence):
            action = actions_sequence[step_idx]
        elif agent is not None:
            action = agent.act(state)
        else:
            action = "allow"  # default

        state, reward, done, info = env.step(action)
        step_idx += 1

    metrics = env.get_metrics()
    grader = GradingSuite(task_name)
    result = grader.grade(metrics)
    return result


def list_tasks() -> Dict[str, Dict[str, Any]]:
    """Return all task descriptions (safe for API exposure)."""
    return {
        name: {
            "name": cfg["name"],
            "description": cfg["description"],
            "max_steps": cfg["max_steps"],
            "difficulty_filter": cfg["difficulty_filter"],
            "passing_threshold": cfg["passing_threshold"],
            "full_marks_threshold": cfg["full_marks_threshold"],
        }
        for name, cfg in TASK_CONFIGS.items()
    }


if __name__ == "__main__":
    print("Running task smoke tests...\n")
    from agents import HeuristicAgent
    agent = HeuristicAgent()
    for task_name in ["easy", "medium", "hard"]:
        result = run_task(task_name, agent=agent, seed=42)
        print(
            f"Task: {task_name:6s} | Score: {result['score']:.4f} | "
            f"Passed: {result['passed']} | {result['feedback'][:70]}..."
        )


# ── Multi-Run Evaluation ────────────────────────────────────────────────

def run_single_episode(
    task_name: str,
    agent,
    seed: int,
) -> float:
    """Run one episode and return its normalized score."""
    result = run_task(task_name, agent=agent, seed=seed)
    return result["score"]


def compute_std(scores: List[float]) -> float:
    """Population standard deviation of a score list."""
    if len(scores) <= 1:
        return 0.0
    mean = sum(scores) / len(scores)
    variance = sum((s - mean) ** 2 for s in scores) / len(scores)
    return math.sqrt(variance)


def evaluate_agent(
    task_name: str,
    agent,
    runs: int = 5,
    base_seed: int = 42,
) -> tuple:
    """Run multiple episodes and return (scores, avg_score)."""
    scores = []
    for i in range(runs):
        seed = base_seed + i
        score = run_single_episode(task_name, agent, seed)
        scores.append(score)
    avg_score = sum(scores) / len(scores)
    return scores, avg_score


def evaluate_with_stats(
    task_name: str,
    agent,
    runs: int = 5,
    base_seed: int = 42,
) -> Dict[str, Any]:
    """
    Run multiple episodes and return a full stats report.

    Returns:
        {
            "scores":        list of per-run scores,
            "average_score": float in [0.0, 1.0],
            "std_dev":       population std dev (stability metric),
            "min_score":     worst run,
            "max_score":     best run,
            "runs":          number of episodes,
        }

    Interpretation:
        std_dev < 0.05  → stable agent
        std_dev > 0.10  → inconsistent / environment-sensitive agent
    """
    scores, avg_score = evaluate_agent(task_name, agent, runs=runs, base_seed=base_seed)
    std_dev = compute_std(scores)

    log_end(
        task=task_name,
        score=round(avg_score, 4),
        passed=True,
        full_marks=False,
        breakdown={"avg_score": round(avg_score, 4), "std": round(std_dev, 4)},
        raw_metrics={"runs": runs, "scores": [round(s, 4) for s in scores]},
        feedback=f"Multi-run avg={avg_score:.4f} std={std_dev:.4f} over {runs} runs",
        ts=int(time.time()),
    )

    return {
        "task": task_name,
        "scores": [round(s, 4) for s in scores],
        "average_score": round(avg_score, 4),
        "std_dev": round(std_dev, 4),
        "min_score": round(min(scores), 4),
        "max_score": round(max(scores), 4),
        "runs": runs,
    }