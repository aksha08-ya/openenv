---
title: Misinformation Moderation Environment
sdk: docker
app_port: 7860
tags:
  - openenv
  - simulation
  - reinforcement-learning
---

# Misinformation Containment Environment

**An OpenEnv-compatible Reinforcement Learning environment for social media content moderation.**

> A multi-step simulation where an intelligent agent must balance misinformation containment against censorship of legitimate speech — managing platform trust, viral spread dynamics, and multi-queue review pipelines.

---

## Quick Start

```bash
# No pip install needed for the core simulation (Python 3.7+ only)
python main.py          # interactive CLI menu
python main.py demo     # automated HeuristicAgent walkthrough
python main.py sim      # compare all 4 agents

# OpenEnv inference (LLM agent)
python inference.py --fallback          # heuristic mode, no API key needed
python inference.py --task easy         # LLM on easy task
python inference.py --task all          # LLM on all 3 tasks

# HTTP server (for HuggingFace Space)
pip install fastapi uvicorn
uvicorn server.app:app --host 0.0.0.0 --port 7860   # starts on http://localhost:7860
```

---

## OpenEnv API

```python
from environment import MisinformationEnv

env = MisinformationEnv(shuffle=True, max_steps=20)
state = env.reset()   # returns EnvState dataclass

while True:
    # state fields: source_credibility, virality_score, partial_fact_check,
    #               topic_sensitivity, platform_trust_score, content, ...
    action = your_agent.act(state)   # returns string action
    state, reward, done, info = env.step(action)
    if done:
        break

metrics = env.get_metrics()   # performance report with normalized_score
full_state = env.state()      # full serializable dict (OpenEnv required)
```

### Action Space (strings)

| Action | When to use |
|--------|-------------|
| `"allow"` | Credible content, strong fact-check signal |
| `"flag_for_review"` | Ambiguous, sensitive, needs human eyes |
| `"block"` | Clear misinformation, dangerous content |
| `"request_verification"` | Plausible but unverified, moderate virality |

### EnvState Fields

| Field | Type | Description |
|-------|------|-------------|
| `content` | str | Full post text |
| `source_credibility` | float [0,1] | 0=false, 1=true |
| `virality_score` | float [0,1] | 0=low spread, 1=viral |
| `partial_fact_check` | str/None | `None` / `"weak_signal"` / `"strong_signal"` |
| `topic_sensitivity` | str | `"low"` / `"medium"` / `"high"` |
| `current_spread_level` | float [0,1] | How far post has already spread |
| `platform_trust_score` | float [0,100] | Starts at 70, changes with decisions |
| `moderation_strictness` | float [0,1] | Inverse of trust |

---

## Three Tasks

| Task | Posts | Difficulty | Passing | Full Marks |
|------|-------|------------|---------|------------|
| `easy` | 10 | easy only | 0.50 | 0.85 |
| `medium` | 20 | easy + medium | 0.45 | 0.80 |
| `hard` | 30 | all levels | 0.40 | 0.75 |

```python
from tasks import run_task
from agents import HeuristicAgent

result = run_task("medium", agent=HeuristicAgent(), seed=42)
print(result["score"])    # 0.0 – 1.0
print(result["passed"])   # True / False
print(result["feedback"]) # human-readable explanation
```

---

## Scoring Formula

```
Normalized Score [0.0–1.0] =
  containment_efficiency  × 0.35
  + (1 - false_positive_rate) × 0.25
  + platform_trust_normalized × 0.25
  + spread_control        × 0.15
```

**Key insight:** You cannot game this by blocking everything. False positives degrade platform trust (which multiplies all future rewards), penalizing over-censorship as much as missed misinformation.

---

## Agent Benchmark (30 posts, hard task, 3 episodes averaged)

| Agent | Containment | FPR | Trust | Final Score |
|-------|-------------|-----|-------|-------------|
| RandomAgent | 62.3% | 61.3% | 52.9 | -21.4 |
| **HeuristicAgent** | **100.0%** | **0.0%** | **92.8** | **161.4** |
| ConservativeAgent | 100.0% | 13.1% | 45.0 | 111.2 |
| LiberalAgent | 33.0% | 0.0% | 62.1 | 73.9 |

---

## Dataset (55 posts)

| Category | Count |
|----------|-------|
| Clearly True | 10 |
| Clearly False | 10 |
| Partially True / Misleading | 10 |
| Emotionally Manipulative | 6 |
| High-Virality Fake | 5 |
| Nuanced Edge Cases | 14 |

Each post has: `content`, `is_misinformation`, `difficulty`, `topic`, `credibility`, `virality`, `partial_fact_check`.

---

## HTTP API (for HuggingFace Space)

```bash
# Reset
curl -X POST http://localhost:7860/reset \
  -H "Content-Type: application/json" \
  -d '{"task": "medium"}'

# Step (action is a string)
curl -X POST http://localhost:7860/step \
  -H "Content-Type: application/json" \
  -d '{"action": "block"}'

# Full state
curl http://localhost:7860/state

# Grade
curl -X POST http://localhost:7860/grade \
  -H "Content-Type: application/json" \
  -d '{"task": "medium", "metrics": {...}}'
```

---

## Inference Script ([START]/[STEP]/[END] format)

```bash
export ANTHROPIC_API_KEY=sk-ant-...
python inference.py --task medium

# Without API key:
python inference.py --task all --fallback
```

Output:
```
[START]
{"task": "medium", "model": "claude-3-haiku-20240307", ...}

[STEP]
{"step": 1, "action": "block", "reward": -0.045, "outcome": "correct_block", ...}

[END]
{"score": 0.7841, "passed": true, "breakdown": {...}, "feedback": "..."}
```

---

## Project Structure

```
misinfo_env/
├── dataset.py        — 55 handcrafted posts with metadata
├── environment.py    — MisinformationEnv: reset() / step() / state() / get_metrics()
├── agents.py         — Random, Heuristic, Conservative, Liberal agents
├── tasks.py          — 3 graded tasks with normalized [0.0–1.0] scoring
├── server/
│   ├── __init__.py
│   └── app.py        — FastAPI HTTP server for HuggingFace Space
├── utils/
│   ├── __init__.py
│   └── logger.py     — Centralized OpenEnv [START]/[STEP]/[END] logging
├── inference.py      — LLM agent with [START]/[STEP]/[END] stdout format
├── main.py           — Interactive CLI: demo / interactive / simulation modes
├── openenv.yaml      — OpenEnv specification file
├── Dockerfile        — HuggingFace Space container
├── requirements.txt
└── README.md
```

---

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `ANTHROPIC_API_KEY` | — | Anthropic API key for LLM inference |
| `API_BASE_URL` | `https://api.anthropic.com` | API endpoint |
| `MODEL_NAME` | `claude-3-haiku-20240307` | Model for inference |
| `HF_TOKEN` | — | HuggingFace token |
| `HOST` | `0.0.0.0` | Server host |
| `PORT` | `7860` | Server port |

---

## License

MIT