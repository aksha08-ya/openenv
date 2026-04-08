"""
utils/logger.py - Centralized OpenEnv-compliant logging

Outputs structured JSON logs in the required [START]/[STEP]/[END] format.
Each block is the tag on one line, then compact JSON on the next line.

Exports:
    _make_run_id()  - short unique run identifier
    log_start()     - emits [START] block
    log_step()      - emits [STEP] block
    log_end()       - emits [END] block
"""

import json
import uuid
import time
import sys


def _make_run_id() -> str:
    """Generate a short unique run identifier (8-char hex)."""
    return uuid.uuid4().hex[:8]


def log_start(**kwargs) -> None:
    """
    Emit an OpenEnv [START] block.

    Expected kwargs: task, task_name, description, max_steps, model, api_base, actions, run_id
    Extra kwargs are included as-is.

    Output format:
        [START]
        {"task": "easy", "task_name": "Basic Moderation", ...}
    """
    print("[START]")
    print(json.dumps(kwargs))
    sys.stdout.flush()


def log_step(**kwargs) -> None:
    """
    Emit an OpenEnv [STEP] block.

    Expected kwargs: step, post_id, action, reward, outcome, is_misinformation,
                     llm_reasoning, platform_trust_score, trust_delta, run_id, ts
    Extra kwargs are included as-is.

    Output format:
        [STEP]
        {"step": 1, "post_id": 3, "action": "block", ...}
    """
    print("[STEP]")
    print(json.dumps(kwargs))
    sys.stdout.flush()


def log_end(**kwargs) -> None:
    """
    Emit an OpenEnv [END] block.

    Expected kwargs: task, score, passed, full_marks, breakdown, raw_metrics, feedback
    Extra kwargs are included as-is.

    Output format:
        [END]
        {"task": "easy", "score": 0.92, "passed": true, ...}
    """
    print("[END]")
    print(json.dumps(kwargs))
    sys.stdout.flush()
