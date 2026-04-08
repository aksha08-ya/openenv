"""
server/app.py - HTTP API Server for Misinformation Containment Environment
"""

import sys
import os
from typing import Dict, Any, Optional

# Add root project dir to path so we can import environment, tasks, etc.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn

from environment import MisinformationEnv, EnvState
from tasks import TASK_CONFIGS, GradingSuite, list_tasks # Corrected to GradingSuite


# ── FastAPI App ───────────────────────────────────────────────────────────────

app = FastAPI(
    title="Misinformation Containment Environment",
    description="An OpenEnv-compatible RL environment for social media content moderation.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Module-level environment instance ─────────────────────────────────────────

_env: Optional[MisinformationEnv] = None
_last_state: Optional[EnvState] = None

def _envstate_to_dict(state: Optional[EnvState]) -> Optional[Dict[str, Any]]:
    if state is None:
        return None
    return state.model_dump()

# ── Request Models ────────────────────────────────────────────────────────────

class ResetRequest(BaseModel):
    task: str = "easy"

class StepRequest(BaseModel):
    action: str

class GradeRequest(BaseModel):
    task: str
    metrics: Dict[str, Any]

# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/")
def root():
    return {"name": "misinformation-containment-env", "version": "1.0.0", "status": "ok"}

@app.get("/health")
def health():
    return {"status": "healthy"}

@app.get("/tasks")
def get_tasks():
    return list_tasks()

@app.post("/reset")
def reset(req: ResetRequest):
    global _env, _last_state
    if req.task not in TASK_CONFIGS:
        raise HTTPException(status_code=400, detail=f"Unknown task '{req.task}'")

    config = TASK_CONFIGS[req.task]
    _env = MisinformationEnv(
        shuffle=True,
        max_steps=config["max_steps"],
        difficulty_filter=config["difficulty_filter"],
    )
    state = _env.reset()
    _last_state = state
    return _envstate_to_dict(state)

@app.post("/step")
def step(req: StepRequest):
    global _env, _last_state
    if _env is None:
        raise HTTPException(status_code=400, detail="Call /reset first")

    next_state, reward, done, info = _env.step(req.action)
    if next_state is not None:
        _last_state = next_state

    return {
        "state": _envstate_to_dict(_last_state),
        "reward": round(reward, 4),
        "done": done,
        "info": {k: v for k, v in info.items() if isinstance(v, (str, int, float, bool, type(None)))},
    }

@app.get("/state")
def state_endpoint():
    if _env is None:
        raise HTTPException(status_code=400, detail="Call /reset first")
    return _env.state()

@app.get("/metrics")
def metrics_endpoint():
    if _env is None:
        raise HTTPException(status_code=400, detail="Call /reset first")
    return _env.get_metrics()

@app.post("/grade")
def grade(req: GradeRequest):
    if req.task not in TASK_CONFIGS:
        raise HTTPException(status_code=400, detail="Unknown task")
    # Corrected to use GradingSuite as defined in tasks.py
    grader = GradingSuite(req.task) 
    return grader.grade(req.metrics)

# ── Mandatory Entry Point for OpenEnv Validation ──────────────────────────────

def main():
    """Main entry point for the server as required by OpenEnv spec."""
    port = int(os.environ.get("PORT", 7860))
    print(f"🚀 Server starting on port {port}...")
    uvicorn.run(app, host="0.0.0.0", port=port)

if __name__ == "__main__":
    main()