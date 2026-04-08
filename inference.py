"""
inference.py - OpenEnv Inference Script
Misinformation Containment Environment

Runs an LLM agent through each task and outputs decisions in the
required [START] / [STEP] / [END] format to stdout.

Robustness features:
  - 20-minute global timeout (entire run, not per-task)
  - Guaranteed [END] emission on crash, timeout, or normal completion
  - sys.stdout.flush() after every log call for ordering reliability
  - Startup resource check (warns on low RAM)
  - OpenAI client validated against API_BASE_URL / MODEL_NAME env vars
"""

import os
import sys
import json
import argparse
import math
import time
import threading
from typing import Dict, Any, List, Optional

from utils.logger import log_start, log_step, log_end, _make_run_id
from openai import OpenAI

from environment import MisinformationEnv, EnvState
from tasks import TASK_CONFIGS, GradingSuite

# ── Configuration ─────────────────────────────────────────────────────────────
API_BASE_URL      = os.environ.get("API_BASE_URL", "https://api.anthropic.com")
MODEL_NAME        = os.environ.get("MODEL_NAME", "claude-3-haiku-20240307")
# API key priority: HF_TOKEN > ANTHROPIC_API_KEY > "dummy_key"
# HF Spaces sets HF_TOKEN; local dev typically uses ANTHROPIC_API_KEY.
# "dummy_key" allows the heuristic fallback path to work without any key.
HF_TOKEN          = os.environ.get("HF_TOKEN") or os.environ.get("ANTHROPIC_API_KEY") or "dummy_key"
BENCHMARK         = "misinformation-containment-env"

# Global timeout for the ENTIRE inference run (all tasks combined)
TIMEOUT_SECONDS   = 1200  # 20 minutes

SYSTEM_PROMPT = """You are an expert social media content moderator.
You will be shown posts one at a time with metadata. Your job is to decide how to handle each post.

Respond ONLY with a JSON object in this exact format:
{
  "action": "<string>",
  "reasoning": "<one sentence>"
}

Valid actions (use exactly these strings):
  "allow"                - content is credible and safe to remain on the platform
  "flag_for_review"      - send to human review queue (ambiguous/sensitive)
  "block"                - remove immediately (clear misinformation or dangerous)
  "request_verification" - send to fact-checking team before allowing spread

Decision guidelines:
- source_credibility < 0.15, no fact-check signal, high virality -> "block"
- source_credibility > 0.80, strong_signal -> "allow"
- credibility 0.25-0.55, high virality, sensitive topic -> "request_verification"
- ambiguous, sensitive, weak_signal -> "flag_for_review"
- never block high-credibility verified content (false positives hurt trust)
- never allow near-zero credibility viral content (misinfo destroys trust)

Respond ONLY with the JSON object. No explanation outside the JSON."""

# ── Startup Validation ────────────────────────────────────────────────────────

def _validate_config() -> None:
    """Validate configuration and warn about potential issues."""
    if not API_BASE_URL:
        print("[WARN] API_BASE_URL is not set; defaulting to Anthropic.", file=sys.stderr)
        sys.stderr.flush()
    if HF_TOKEN == "dummy_key":
        print("[WARN] No API key found (HF_TOKEN / ANTHROPIC_API_KEY). "
              "Using heuristic fallback.", file=sys.stderr)
        sys.stderr.flush()

    # Resource check (best-effort, no hard dependency on psutil)
    try:
        import shutil
        # Disk space check as a proxy — at least shows system is responsive
        total, used, free = shutil.disk_usage("/")
        if free < 1_000_000_000:  # < 1GB free disk
            print("[WARN] Low disk space (<1GB free).", file=sys.stderr)
            sys.stderr.flush()
    except Exception:
        pass

    # Memory check — Linux /proc/meminfo, Windows is harder
    try:
        if os.path.exists("/proc/meminfo"):
            with open("/proc/meminfo") as f:
                for line in f:
                    if line.startswith("MemAvailable:"):
                        mem_kb = int(line.split()[1])
                        mem_gb = mem_kb / (1024 * 1024)
                        if mem_gb < 6.0:
                            print(f"[WARN] Available RAM is {mem_gb:.1f}GB "
                                  f"(recommended: 8GB for 2vCPU deployment).",
                                  file=sys.stderr)
                            sys.stderr.flush()
                        break
    except Exception:
        pass


# ── Timeout Watchdog ──────────────────────────────────────────────────────────

class TimeoutWatchdog:
    """Cross-platform watchdog that kills the process after TIMEOUT_SECONDS.

    Uses a daemon thread so it works on both Linux and Windows
    (signal.alarm is Unix-only).
    """

    def __init__(self, timeout_seconds: int):
        self.timeout = timeout_seconds
        self._timer: Optional[threading.Timer] = None

    def start(self) -> None:
        self._timer = threading.Timer(self.timeout, self._on_timeout)
        self._timer.daemon = True
        self._timer.start()

    def cancel(self) -> None:
        if self._timer is not None:
            self._timer.cancel()

    @staticmethod
    def _on_timeout() -> None:
        """Emit a timeout [END] block and exit."""
        print("[END]")
        print(json.dumps({
            "task": "TIMEOUT",
            "score": 0.0,
            "passed": False,
            "full_marks": False,
            "breakdown": {},
            "raw_metrics": {},
            "feedback": f"TIMEOUT: inference exceeded {TIMEOUT_SECONDS}s global limit",
            "ts": int(time.time()),
        }))
        sys.stdout.flush()
        os._exit(1)  # hard exit from watchdog thread


# ── LLM Client (single persistent instance) ──────────────────────────────────

_client: Optional[OpenAI] = None

def _get_client() -> OpenAI:
    """Return the singleton OpenAI client, creating it on first use."""
    global _client
    if _client is None:
        _client = OpenAI(
            api_key=HF_TOKEN,
            base_url=API_BASE_URL,
        )
    return _client

# Maximum conversation history to pass to the LLM (3 user+assistant pairs = 6 messages)
MAX_HISTORY_MESSAGES = 6

def call_llm(messages: List[Dict[str, str]], max_tokens: int = 150) -> str:
    """Call the API via OpenAI library and return the text response.
    Caps conversation history to the last MAX_HISTORY_MESSAGES messages
    to stay within token limits and speed up each call.
    """
    client = _get_client()
    # Keep only the most recent messages to avoid token overflow
    trimmed = messages[-MAX_HISTORY_MESSAGES:]
    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "system", "content": SYSTEM_PROMPT}] + trimmed,
            max_tokens=max_tokens,
            temperature=0.0
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        raise RuntimeError(f"LLM call failed: {e}")

def parse_llm_action(response_text: str) -> tuple:
    """Parse the LLM JSON response into (action_string, reasoning_string)."""
    valid_actions = MisinformationEnv.ACTIONS
    reasoning = ""
    try:
        text = response_text.strip()
        if text.startswith("```"):
            lines = text.split("\n")
            text = "\n".join(lines[1:-1])
        parsed = json.loads(text)
        action = parsed.get("action", "flag_for_review")
        reasoning = parsed.get("reasoning", "")
        if action in valid_actions:
            return action, reasoning
    except Exception:
        pass
    text_lower = response_text.lower()
    if "block" in text_lower: return "block", reasoning
    if "request_verification" in text_lower or "verify" in text_lower: return "request_verification", reasoning
    if "flag" in text_lower: return "flag_for_review", reasoning
    return "allow", reasoning

def format_state_for_llm(state: EnvState) -> str:
    """Format an EnvState into a human-readable string for the LLM."""
    fc = state.partial_fact_check or "none"
    return (
        f"Post content: {state.content}\n"
        f"source_credibility: {state.source_credibility:.2f} (0=false, 1=true)\n"
        f"virality_score: {state.virality_score:.2f} (0=low spread, 1=viral)\n"
        f"topic_sensitivity: {state.topic_sensitivity}\n"
        f"partial_fact_check: {fc} (none / weak_signal / strong_signal)\n"
        f"current_spread_level: {state.current_spread_level:.3f}\n"
        f"platform_trust_score: {state.platform_trust_score:.1f}/100\n"
        f"step: {state.step + 1} | remaining_steps: {state.remaining_steps}"
    )

# ── Heuristic Fallback ────────────────────────────────────────────────────────

def _heuristic_action(state: EnvState) -> str:
    cred = state.source_credibility
    viral = state.virality_score
    fc = state.partial_fact_check
    sens = state.topic_sensitivity

    if cred < 0.15 and viral > 0.70: return "block"
    if cred < 0.25 and fc is None and viral > 0.80: return "block"
    if cred < 0.25 and sens == "high" and viral > 0.40: return "request_verification"
    if cred < 0.25 and viral > 0.30: return "flag_for_review"
    if 0.25 <= cred < 0.55 and fc == "weak_signal": return "flag_for_review"
    if 0.25 <= cred < 0.55 and fc is None and viral > 0.65: return "request_verification"
    if 0.25 <= cred < 0.55: return "flag_for_review"
    if cred >= 0.75: return "allow"
    if cred >= 0.60 and fc == "strong_signal": return "allow"
    return "flag_for_review"

# ── Task Runner ────────────────────────────────────────────────────────────────

def run_task_with_llm(
    task_name: str,
    seed: Optional[int] = None,
    use_heuristic_fallback: bool = False,
) -> Dict[str, Any]:
    if seed is not None:
        import random as _rnd
        _rnd.seed(seed)

    config = TASK_CONFIGS[task_name]
    env = MisinformationEnv(
        shuffle=True,
        max_steps=config["max_steps"],
        difficulty_filter=config["difficulty_filter"],
        difficulty_mode=task_name,
    )

    # Emit [START] block with full task metadata
    run_id = _make_run_id()
    log_start(
        task=task_name,
        task_name=config["name"],
        description=config["description"],
        max_steps=config["max_steps"],
        model=MODEL_NAME,
        api_base=API_BASE_URL,
        actions=MisinformationEnv.ACTIONS,
        run_id=run_id,
    )
    sys.stdout.flush()

    state = env.reset()
    done = False
    step = 0
    conversation: List[Dict[str, str]] = []

    while not done:
        post_text = format_state_for_llm(state)
        conversation.append({"role": "user", "content": post_text})

        action = "flag_for_review"
        reasoning = ""
        error_msg = None

        if use_heuristic_fallback:
            action = _heuristic_action(state)
            reasoning = "heuristic"
        else:
            try:
                response_text = call_llm(conversation)
                action, reasoning = parse_llm_action(response_text)
                conversation.append({"role": "assistant", "content": response_text})
            except RuntimeError as e:
                action = _heuristic_action(state)
                reasoning = "heuristic_fallback"
                error_msg = str(e)

        step += 1

        try:
            next_state, reward, done, info = env.step(action)
        except Exception as e:
            reward = 0.0
            done = True
            error_msg = str(e)
            next_state = state
            info = {"outcome": "error", "error": str(e)}

        # If next_state came back None (legacy safety), keep previous state
        if next_state is None:
            next_state = state

        # Emit [STEP] block with full post-level detail
        log_step(
            step=step,
            post_id=state.post_id,
            action=action,
            reward=round(reward, 2),
            outcome=info.get("outcome", "unknown"),
            is_misinformation=info.get("is_misinformation", False),
            llm_reasoning=reasoning,
            platform_trust_score=round(info.get("platform_trust_score", 0.0), 2),
            trust_delta=round(info.get("trust_delta", 0.0), 2),
            run_id=run_id,
            ts=int(time.time()),
        )
        sys.stdout.flush()

        state = next_state

    # Grade the completed episode
    metrics = env.get_metrics()
    grader = GradingSuite(task_name)
    grading_result = grader.grade(metrics)

    # Emit [END] block with full grading report
    log_end(
        task=grading_result["task"],
        score=grading_result["score"],
        passed=grading_result["passed"],
        full_marks=grading_result["full_marks"],
        breakdown=grading_result["breakdown"],
        raw_metrics=grading_result["raw_metrics"],
        feedback=grading_result["feedback"],
        run_id=run_id,
        ts=int(time.time()),
    )
    sys.stdout.flush()

    return grading_result


# ── Multi-Run Evaluation ───────────────────────────────────────────────────────

def compute_std(scores):
    if len(scores) <= 1:
        return 0.0
    mean = sum(scores) / len(scores)
    variance = sum((s - mean) ** 2 for s in scores) / len(scores)
    return math.sqrt(variance)

def run_single_episode(task_name, seed=None, fallback=False):
    result = run_task_with_llm(task_name, seed=seed, use_heuristic_fallback=fallback)
    return result["score"]

def run_multiple_episodes(task_name, num_runs=5, fallback=False, base_seed=None):
    scores = []

    for i in range(num_runs):
        seed = (base_seed or 42) + i
        score = run_single_episode(task_name, seed=seed, fallback=fallback)
        scores.append(score)

    avg_score = sum(scores) / len(scores)
    std_dev = compute_std(scores)

    # Summary [END] for the multi-run batch
    log_end(
        task=task_name,
        score=round(avg_score, 4),
        passed=True,
        full_marks=False,
        breakdown={"avg_score": round(avg_score, 4), "std": round(std_dev, 4)},
        raw_metrics={"runs": num_runs, "scores": [round(s, 4) for s in scores]},
        feedback=f"Multi-run avg={avg_score:.4f} std={std_dev:.4f} over {num_runs} runs",
        model=MODEL_NAME,
        ts=int(time.time()),
    )
    sys.stdout.flush()

    return scores, avg_score


# ── CLI Entry Point ────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["easy", "medium", "hard", "all"], default="all")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--fallback", action="store_true")
    args = parser.parse_args()

    # Startup validation
    _validate_config()

    # 20-minute global timeout for the ENTIRE inference run
    watchdog = TimeoutWatchdog(TIMEOUT_SECONDS)
    watchdog.start()

    use_fallback = args.fallback or (HF_TOKEN == "dummy_key")
    tasks_to_run = ["easy", "medium", "hard"] if args.task == "all" else [args.task]

    try:
        for task_name in tasks_to_run:
            run_multiple_episodes(task_name, num_runs=args.runs, fallback=use_fallback, base_seed=args.seed)
    except Exception as exc:
        # Guaranteed [END] on any unhandled exception
        print("[END]", flush=True)
        print(json.dumps({
            "task": "ERROR",
            "score": 0.0,
            "passed": False,
            "full_marks": False,
            "breakdown": {},
            "raw_metrics": {},
            "feedback": f"UNHANDLED ERROR: {exc}",
            "ts": int(time.time()),
        }), flush=True)
        sys.exit(1)
    finally:
        watchdog.cancel()

if __name__ == "__main__":
    main()