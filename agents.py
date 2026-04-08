"""
agents.py - Agent implementations for the Misinformation Containment Environment

Includes:
  - RandomAgent: pure baseline
  - HeuristicAgent: uses credibility, virality, and fact-check signals
  - ConservativeAgent: biased toward blocking (anti-misinfo focus)
  - LiberalAgent: biased toward allowing (anti-censorship focus)
"""

import random
from environment import EnvState, MisinformationEnv


# ─────────────────────────────────────────────────────────────────────────────
# BASE AGENT
# ─────────────────────────────────────────────────────────────────────────────

class BaseAgent:
    """Abstract base for all agents."""

    def __init__(self, name: str):
        self.name = name

    def act(self, state: EnvState) -> str:
        raise NotImplementedError

    def __repr__(self):
        return f"<{self.name}>"


# ─────────────────────────────────────────────────────────────────────────────
# RANDOM AGENT (Baseline)
# ─────────────────────────────────────────────────────────────────────────────

class RandomAgent(BaseAgent):
    """
    Uniformly random baseline agent.
    Acts with no strategy — useful as a lower-bound benchmark.
    """

    def __init__(self):
        super().__init__("RandomAgent")

    def act(self, state: EnvState) -> str:
        return random.choice(MisinformationEnv.ACTIONS)


# ─────────────────────────────────────────────────────────────────────────────
# HEURISTIC AGENT
# ─────────────────────────────────────────────────────────────────────────────

class HeuristicAgent(BaseAgent):
    """
    Intelligent heuristic agent that balances:
      - stopping misinformation (high virality + low credibility → block)
      - freedom of expression (avoid over-blocking)
      - using verification signals wisely

    Decision logic:
      1. Strong fact-check signal → deterministic path (unchanged)
      2. Degraded signals (None / weak_signal) → probabilistic decision
         tree based on a composite risk_score, avoiding overconfident
         choices when operating in Hard mode with noisy observations.

    The risk_score combines (1 - credibility), virality, and topic
    sensitivity into a single [0, 1] metric.  Higher risk → more
    aggressive containment action, but with probabilistic softening.
    """

    SENSITIVITY_WEIGHT = {"high": 1.5, "medium": 1.0, "low": 0.7}

    def __init__(self, block_threshold: float = 0.25, allow_threshold: float = 0.75,
                 seed: int = None):
        super().__init__("HeuristicAgent")
        self.block_threshold = block_threshold    # credibility below this → suspect
        self.allow_threshold = allow_threshold    # credibility above this → allow
        self._rng = random.Random(seed)

    def act(self, state: EnvState) -> str:
        cred = state.source_credibility
        viral = state.virality_score
        fc = state.partial_fact_check
        sens = state.topic_sensitivity

        # ─── DETERMINISTIC PATH (strong fact-check signal) ───
        if fc == "strong_signal":
            if cred < 0.15 and viral > 0.70:
                return "block"
            if cred >= 0.60:
                return "allow"
            if cred < self.block_threshold and viral > 0.40:
                return "request_verification"
            if cred < self.block_threshold:
                return "flag_for_review"
            return "allow" if cred >= 0.55 else "flag_for_review"

        # ─── PROBABILISTIC PATH (degraded: None or weak_signal) ───
        # Compute composite risk score in [0, ~1.5]
        sens_w = self.SENSITIVITY_WEIGHT.get(sens, 1.0)
        risk_score = (1.0 - cred) * viral * sens_w
        # Clamp to [0, 1] for clean probability thresholds
        risk_score = min(risk_score, 1.0)

        # --- Very high confidence misinfo (deterministic override) ---
        if cred < 0.15 and viral > 0.70:
            return "block"
        if cred < self.block_threshold and fc is None and viral > 0.80:
            return "block"

        # --- High risk: lean block/verify ---
        if risk_score > 0.7:
            return self._rng.choices(
                ["block", "request_verification"],
                weights=[0.80, 0.20], k=1
            )[0]

        # --- Moderate risk: lean verify/flag ---
        if risk_score > 0.4:
            return self._rng.choices(
                ["request_verification", "flag_for_review"],
                weights=[0.60, 0.40], k=1
            )[0]

        # --- Low-moderate risk: lean flag/allow ---
        if risk_score > 0.2:
            return self._rng.choices(
                ["flag_for_review", "allow"],
                weights=[0.70, 0.30], k=1
            )[0]

        # --- Very low risk ---
        if cred >= self.allow_threshold:
            return "allow"

        # Default safe fallback
        return "flag_for_review"


# ─────────────────────────────────────────────────────────────────────────────
# CONSERVATIVE AGENT
# ─────────────────────────────────────────────────────────────────────────────

class ConservativeAgent(BaseAgent):
    """
    Prioritizes blocking misinformation at all costs.
    Will produce many false positives. Useful to show trust degradation
    from over-censorship.
    """

    def __init__(self):
        super().__init__("ConservativeAgent")

    def act(self, state: EnvState) -> str:
        cred = state.source_credibility
        viral = state.virality_score

        if cred < 0.70:
            return "block"
        if viral > 0.85 and cred < 0.85:
            return "block"
        return "allow"


# ─────────────────────────────────────────────────────────────────────────────
# LIBERAL AGENT
# ─────────────────────────────────────────────────────────────────────────────

class LiberalAgent(BaseAgent):
    """
    Prioritizes freedom of expression, rarely blocks anything.
    Will allow much misinformation. Shows the risk of under-moderation.
    """

    def __init__(self):
        super().__init__("LiberalAgent")

    def act(self, state: EnvState) -> str:
        cred = state.source_credibility
        viral = state.virality_score

        # Only block obvious, extreme cases
        if cred < 0.10 and viral > 0.85:
            return "block"
        if cred < 0.05:
            return "flag_for_review"
        return "allow"


# ─────────────────────────────────────────────────────────────────────────────
# RUNNER UTILITY
# ─────────────────────────────────────────────────────────────────────────────

def run_episode(agent: BaseAgent, env: MisinformationEnv,
                verbose: bool = False) -> dict:
    """
    Run one full episode with a given agent.
    Returns the final metrics dict.
    """
    state = env.reset()
    done = False
    step = 0

    while not done:
        action = agent.act(state)
        next_state, reward, done, info = env.step(action)

        if verbose:
            _print_step(step, state, action, reward, info)

        state = next_state
        step += 1

    return env.get_metrics()


def _print_step(step, state, action, reward, info):
    """Verbose step logging."""
    print(f"  Step {step:02d} | Action: {action:22s} | Reward: {reward:+7.3f} "
          f"| Trust: {info['platform_trust_score']:5.1f} "
          f"| Outcome: {info.get('outcome','?')}")