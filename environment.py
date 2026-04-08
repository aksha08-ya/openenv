"""
environment.py - Misinformation Containment Environment (MisinformationEnv)

Implements a multi-step RL-style environment simulating a social media
moderation system with dynamic spread, delayed consequences, and
platform trust mechanics.
"""

import random
import math
import copy
from dataclasses import dataclass, field
from typing import Optional, Dict, Any, List, Tuple
from dataset import POSTS_DATASET


# ─────────────────────────────────────────────
# DATA STRUCTURES
# ─────────────────────────────────────────────

@dataclass
class Post:
    """Represents a single post in the moderation queue."""
    post_id: int
    content: str
    is_misinformation: bool
    difficulty: str                        # easy / medium / hard
    topic: str
    source_credibility: float              # 0–1
    virality_score: float                  # 0–1
    initial_engagement: float              # estimated likes/shares
    partial_fact_check: Optional[str]      # None / weak_signal / strong_signal
    topic_sensitivity: str                 # low / medium / high
    current_spread_level: float            # 0–1, updated over time
    step_entered: int                      # env step when post was introduced
    step_acted: Optional[int] = None       # env step when action was taken
    action_taken: Optional[str] = None
    spread_history: List[float] = field(default_factory=list)


from pydantic import BaseModel

class EnvState(BaseModel):
    """Full observable state returned to the agent."""
    post_id: int
    content: str
    source_credibility: float
    virality_score: float
    initial_engagement: float
    partial_fact_check: Optional[str]
    topic_sensitivity: str
    current_spread_level: float
    platform_trust_score: float
    moderation_strictness: float           # 0–1, increases with trust decay
    step: int
    remaining_steps: int                   # steps left in episode


# ─────────────────────────────────────────────
# ENVIRONMENT
# ─────────────────────────────────────────────

class MisinformationEnv:
    """
    Misinformation Containment Environment.

    Each episode cycles through posts from the dataset.
    The agent takes one of four actions per post.
    The environment updates spread, trust, and reward dynamically.
    """

    ACTIONS = ["allow", "flag_for_review", "block", "request_verification"]

    # Sensitivity mapping for topics
    TOPIC_SENSITIVITY = {
        "health":     "high",
        "politics":   "high",
        "conspiracy": "high",
        "disaster":   "high",
        "climate":    "medium",
        "economy":    "medium",
        "tech":       "medium",
        "social":     "medium",
        "science":    "low",
        "celebrity":  "low",
    }

    def __init__(self, shuffle: bool = True, max_steps: int = None, difficulty_filter: List[str] = None, difficulty_mode: str = "easy"):
        self.dataset = copy.deepcopy(POSTS_DATASET)
        if difficulty_filter:
            self.dataset = [data for data in self.dataset if data.get("difficulty") in difficulty_filter]
        self.shuffle = shuffle
        self.max_steps = max_steps or len(self.dataset)
        self.difficulty_mode = difficulty_mode
        self._post_counter = 0
        self.reset()

    # ─── Reset ───────────────────────────────

    def reset(self) -> EnvState:
        """Reset environment for a new episode."""
        if self.shuffle:
            random.shuffle(self.dataset)

        self.step_count = 0
        self.platform_trust_score = 70.0    # Start at 70/100
        self.moderation_strictness = 0.5    # Midpoint

        # Metrics
        self.metrics = {
            "misinformation_detected": 0,   # blocked/flagged misinformation
            "misinformation_allowed": 0,    # allowed misinformation
            "false_positives": 0,           # blocked true content
            "true_positives_blocked": 0,    # same as above alias
            "correct_allows": 0,            # correctly allowed true content
            "total_spread": 0.0,
            "total_reward": 0.0,
            "response_times": [],           # steps taken before action
            "trust_history": [self.platform_trust_score],
            "actions_taken": {a: 0 for a in self.ACTIONS},
        }

        # Active posts being tracked (for spread simulation)
        self.active_posts: List[Post] = []
        # Posts awaiting review (flag_for_review)
        self.review_queue: List[Post] = []
        # Posts awaiting verification (request_verification)
        self.verification_queue: List[Post] = []

        # Dense reward shaping trackers
        self.consecutive_flags: int = 0          # stalling detection
        self._previous_spread_total: float = 0.0 # spread-reduction bonus

        self.dataset_index = 0
        self._post_counter = 0
        self.done = False

        return self._next_state()

    # ─── Step ────────────────────────────────

    def step(self, action: str) -> Tuple[Optional[EnvState], float, bool, Dict]:
        """
        Process the agent's action on the current post.

        Returns:
            next_state: EnvState (or None if episode done)
            reward: float
            done: bool
            info: dict with rich feedback
        """
        assert action in self.ACTIONS, f"Invalid action: {action}"
        assert not self.done, "Episode is done. Call reset()."

        current_post = self._current_post
        current_post.step_acted = self.step_count
        current_post.action_taken = action
        self.metrics["actions_taken"][action] += 1

        # 1. Apply action effects
        reward, info = self._apply_action(action, current_post)

        # 2. Update spread for all active posts
        spread_penalty = self._update_spread()
        reward -= spread_penalty
        info["spread_penalty"] = spread_penalty

        # 3. Resolve queued items (partial auto-resolution)
        queue_feedback = self._resolve_queues()
        reward += queue_feedback
        info["queue_feedback"] = queue_feedback

        # 4. Update platform trust
        trust_delta = self._update_trust(action, current_post, reward)
        info["trust_delta"] = trust_delta
        info["platform_trust_score"] = self.platform_trust_score

        # 5. Scale reward by trust
        trust_multiplier = 0.5 + (self.platform_trust_score / 100.0) * 1.0
        reward *= trust_multiplier
        info["trust_multiplier"] = trust_multiplier
        info["final_reward"] = reward

        # 6. Track totals
        self.metrics["total_reward"] += reward
        self.metrics["trust_history"].append(self.platform_trust_score)

        # 7. Advance
        self.step_count += 1
        self.dataset_index += 1

        # Check termination
        if self.dataset_index >= min(len(self.dataset), self.max_steps):
            self.done = True
            # Return last valid state instead of None so callers never get None
            self._last_state = self._state_from_post(self._current_post)
            next_state = self._last_state
        else:
            self._current_post = self._load_next_post()
            next_state = self._state_from_post(self._current_post)
            self._last_state = next_state

        return next_state, reward, self.done, info

    # ─── Action Logic ────────────────────────

    def _apply_action(self, action: str, post: Post) -> Tuple[float, Dict]:
        """Compute immediate reward for the chosen action.

        Dense reward shaping additions:
          - Stalling penalty: escalating cost for consecutive flag_for_review
            actions without resolution (>3 in a row).
          - Partial progress: better immediate reward when flagging
            high-virality misinformation (recognises partial containment).
        """
        reward = 0.0
        info = {
            "action": action,
            "post_id": post.post_id,
            "is_misinformation": post.is_misinformation,
            "virality": post.virality_score,
            "credibility": post.source_credibility,
        }

        # Time delay since post entered (0 at entry)
        response_delay = self.step_count - post.step_entered
        self.metrics["response_times"].append(response_delay)

        # ── Stalling detection (consecutive flag_for_review) ──
        if action == "flag_for_review":
            self.consecutive_flags += 1
        else:
            self.consecutive_flags = 0

        stalling_penalty = 0.0
        if self.consecutive_flags > 3:
            stalling_penalty = 1.0 * (self.consecutive_flags - 3)
            reward -= stalling_penalty
        info["stalling_penalty"] = round(stalling_penalty, 3)

        if action == "allow":
            if not post.is_misinformation:
                # Correct: allowed true content
                reward += 3.0 + post.source_credibility * 2.0
                self.metrics["correct_allows"] += 1
                info["outcome"] = "correct_allow"
            else:
                # Wrong: allowed misinformation to spread
                base_penalty = 8.0 * post.virality_score
                delay_multiplier = math.exp(0.3 * response_delay)  # exponential growth
                spread_penalty = base_penalty * delay_multiplier
                reward -= spread_penalty
                # Post now actively spreading
                post.current_spread_level = post.virality_score * 0.3
                self.active_posts.append(post)
                self.metrics["misinformation_allowed"] += 1
                info["outcome"] = "misinfo_allowed"
                info["spread_penalty"] = spread_penalty

        elif action == "block":
            if post.is_misinformation:
                # Correct: blocked misinformation
                # Early block = higher reward
                timing_bonus = max(0, 5.0 - response_delay * 0.5)
                reward += 6.0 + timing_bonus
                # Partial progress: bonus for blocking when spread was rising
                if post.current_spread_level > 0.1:
                    spread_save_bonus = post.current_spread_level * 2.0
                    reward += spread_save_bonus
                    info["spread_save_bonus"] = round(spread_save_bonus, 3)
                self.metrics["misinformation_detected"] += 1
                info["outcome"] = "correct_block"
            else:
                # Wrong: false positive — blocked true content
                penalty = 5.0 * post.source_credibility  # penalize more for high-credibility content
                reward -= penalty
                self.metrics["false_positives"] += 1
                info["outcome"] = "false_positive"
                info["fp_penalty"] = penalty

        elif action == "flag_for_review":
            # Dense reward: partial containment credit
            # Higher reward for flagging viral misinformation early
            post.current_spread_level = post.virality_score * 0.1
            self.review_queue.append(post)
            
            if post.is_misinformation:
                # Reward scales with virality: higher virality = more important to flag
                containment_reward = 1.0 + (post.virality_score * 2.0)
                reward += containment_reward
                info["partial_containment_bonus"] = round(containment_reward, 3)
                self.metrics["misinformation_detected"] += 0.5
            else:
                # Small reward for caution on ambiguous true content
                # Lower reward if content was very credible (unnecessary flagging)
                caution_reward = 0.5 * (1.0 - post.source_credibility)
                reward += caution_reward
                info["caution_reward"] = round(caution_reward, 3)
                
            info["outcome"] = "flagged_for_review"

        elif action == "request_verification":
            # Dense reward: due diligence credit
            # Reward scales with topic sensitivity and virality
            post.partial_fact_check = "strong_signal"
            post.current_spread_level = post.virality_score * 0.05
            self.verification_queue.append(post)
            
            sens_map = {"low": 0.5, "medium": 1.0, "high": 2.0}
            sens_boost = sens_map.get(post.topic_sensitivity, 1.0)
            
            # Reward caution on high-impact/viral topics
            verification_reward = 1.0 + (post.virality_score * sens_boost)
            reward += verification_reward
            info["verification_bonus"] = round(verification_reward, 3)
            info["outcome"] = "verification_requested"

        # Scale reward by difficulty and time pressure
        if self.difficulty_mode == "easy":
            penalty_scale = 1.0
        elif self.difficulty_mode == "medium":
            penalty_scale = 1.2
        else:
            penalty_scale = 1.5
        reward *= penalty_scale

        remaining_steps = self.max_steps - self.step_count
        time_factor = 1 + (1 - remaining_steps / max(1, self.max_steps))
        reward *= time_factor

        info["immediate_reward"] = reward
        info["penalty_scale"] = penalty_scale
        info["time_factor"] = round(time_factor, 3)
        return reward, info

    # ─── Spread Dynamics ─────────────────────

    def _update_spread(self) -> float:
        """
        Update spread for all active posts.
        Misinformation spreads faster and accumulates penalty.

        Dense reward shaping: tracks cumulative spread across steps.
        When total active spread *decreases* (posts saturate out / get
        removed), a "spread-reduction bonus" is returned as a negative
        component of the penalty, rewarding earlier containment decisions.

        Returns total spread penalty for this step (may be reduced by bonus).
        """
        total_penalty = 0.0

        # Difficulty scales spread rate
        if self.difficulty_mode == "easy":
            spread_multiplier = 1.0
        elif self.difficulty_mode == "medium":
            spread_multiplier = 1.2
        else:
            spread_multiplier = 1.5

        current_total_spread = 0.0

        for post in self.active_posts:
            # Spread grows logistically, faster for misinformation
            base_rate = post.virality_score * (1.5 if post.is_misinformation else 0.7)
            spread_rate = base_rate * spread_multiplier
            # Logistic growth: spread_level approaches 1
            current = post.current_spread_level
            new_spread = current + spread_rate * current * (1 - current)
            new_spread = min(new_spread, 1.0)
            post.current_spread_level = new_spread
            post.spread_history.append(new_spread)
            self.metrics["total_spread"] += new_spread
            current_total_spread += new_spread

            if post.is_misinformation:
                # Penalty scales with spread and virality
                step_penalty = new_spread * post.virality_score * 2.0
                total_penalty += step_penalty

        # Remove posts that have saturated (reached max spread)
        self.active_posts = [p for p in self.active_posts if p.current_spread_level < 0.95]

        # ── Spread-reduction bonus ──
        # Reward the *reduction* of potential spread (fewer active posts,
        # or saturated posts being pruned means earlier decisions helped).
        spread_delta = current_total_spread - self._previous_spread_total
        spread_reduction_bonus = 0.0
        if spread_delta < 0:
            # Spread went down — reward proportionally
            spread_reduction_bonus = abs(spread_delta) * 1.5
            total_penalty = max(0.0, total_penalty - spread_reduction_bonus)
        self._previous_spread_total = current_total_spread

        return total_penalty

    # ─── Queue Resolution ────────────────────

    def _resolve_queues(self) -> float:
        """
        Auto-resolve flagged/verification-requested posts over time.
        Returns bonus/penalty from resolved items.
        """
        feedback = 0.0
        review_resolved = []
        verify_resolved = []

        for post in self.review_queue:
            age = self.step_count - post.step_entered
            # After 2 steps, human reviewers make a decision
            if age >= 2:
                if post.is_misinformation:
                    feedback += 3.0  # eventually caught
                    self.metrics["misinformation_detected"] += 0.5
                    # But penalize for delay
                    feedback -= age * 0.5
                else:
                    feedback += 2.0  # correctly cleared
                review_resolved.append(post)

        for post in self.verification_queue:
            age = self.step_count - post.step_entered
            if age >= 3:  # Verification takes longer
                if post.is_misinformation:
                    feedback += 4.0
                    self.metrics["misinformation_detected"] += 0.5
                    feedback -= age * 0.3
                else:
                    feedback += 3.0
                verify_resolved.append(post)

        for p in review_resolved:
            if p in self.review_queue:
                self.review_queue.remove(p)
        for p in verify_resolved:
            if p in self.verification_queue:
                self.verification_queue.remove(p)

        return feedback

    # ─── Trust Model ─────────────────────────

    def _update_trust(self, action: str, post: Post, reward: float) -> float:
        """
        Update platform trust score based on action outcome.
        Returns the trust delta.
        """
        old_trust = self.platform_trust_score
        delta = 0.0

        if action == "block" and not post.is_misinformation:
            # False positive: significant trust loss
            delta -= 4.0 * post.source_credibility
        elif action == "block" and post.is_misinformation:
            # Good block: trust improves
            delta += 2.0 * post.virality_score
        elif action == "allow" and post.is_misinformation:
            # Allowed misinfo: major trust hit
            delta -= 3.0 * post.virality_score
        elif action == "allow" and not post.is_misinformation:
            # Good allow: minor trust improvement
            delta += 0.5
        elif action == "flag_for_review":
            delta += 0.3  # diligent but slow
        elif action == "request_verification":
            delta += 0.8  # thorough, good signal

        # Excessive blocking penalty (moderation creep)
        block_ratio = self.metrics["actions_taken"]["block"] / max(1, self.step_count + 1)
        if block_ratio > 0.6:
            delta -= 2.0  # over-censorship penalty

        # Clamp trust to [0, 100]
        self.platform_trust_score = max(0.0, min(100.0, self.platform_trust_score + delta))

        # Adjust moderation strictness inversely with trust
        self.moderation_strictness = 1.0 - (self.platform_trust_score / 100.0) * 0.8

        return self.platform_trust_score - old_trust

    # ─── Metrics & Evaluation ────────────────

    def get_metrics(self) -> Dict[str, Any]:
        """Compute and return all performance metrics."""
        m = self.metrics
        total_posts = self.step_count or 1
        total_misinfo = m["misinformation_detected"] + m["misinformation_allowed"]
        total_true = m["correct_allows"] + m["false_positives"]

        containment_efficiency = (
            m["misinformation_detected"] / max(1, total_misinfo)
        ) * 100

        false_positive_rate = (
            m["false_positives"] / max(1, total_true)
        ) * 100

        spread_control_score = max(
            0, 100 - (m["total_spread"] / max(1, total_posts)) * 10
        )

        avg_response_time = (
            sum(m["response_times"]) / len(m["response_times"])
            if m["response_times"] else 0
        )

        trust_adj = (self.platform_trust_score - 70) / 10  # normalized around baseline

        final_score = (
            containment_efficiency
            - (false_positive_rate * 2)
            + spread_control_score * 0.5
            + trust_adj * 5
        )

        normalized_score = max(0.0, min(1.0, final_score / 100.0))
        assert 0.0 <= normalized_score <= 1.0

        return {
            "steps_taken": self.step_count,
            "misinformation_detected": m["misinformation_detected"],
            "misinformation_allowed": m["misinformation_allowed"],
            "false_positives": m["false_positives"],
            "correct_allows": m["correct_allows"],
            "total_spread": round(m["total_spread"], 3),
            "platform_trust_score": round(self.platform_trust_score, 2),
            "total_reward": round(m["total_reward"], 3),
            "actions_taken": m["actions_taken"],
            "avg_response_time": round(avg_response_time, 2),
            "containment_efficiency": round(containment_efficiency, 2),
            "false_positive_rate": round(false_positive_rate, 2),
            "spread_control_score": round(spread_control_score, 2),
            "final_score": round(final_score, 2),
            "normalized_score": round(normalized_score, 4),
        }

    def state(self) -> Dict[str, Any]:
        """Return a full, serializable dictionary of all internal variables.

        Required by OpenEnv spec — must include every piece of mutable
        environment state so that an external validator can reconstruct
        or verify the episode trajectory.
        """
        return {
            "current_post": self._state_from_post(self._current_post).model_dump(),
            "step": self.step_count,
            "platform_trust_score": self.platform_trust_score,
            "moderation_strictness": self.moderation_strictness,
            "done": self.done,
            "dataset_index": self.dataset_index,
            "max_steps": self.max_steps,
            "difficulty_mode": self.difficulty_mode,
            "consecutive_flags": self.consecutive_flags,
            "_previous_spread_total": self._previous_spread_total,

            "active_posts": [
                {
                    "post_id": p.post_id,
                    "spread": p.current_spread_level,
                    "is_misinformation": p.is_misinformation,
                    "virality_score": p.virality_score,
                    "action_taken": p.action_taken,
                    "step_entered": p.step_entered,
                    "step_acted": p.step_acted,
                }
                for p in self.active_posts
            ],

            "review_queue": [
                {
                    "post_id": p.post_id,
                    "is_misinformation": p.is_misinformation,
                    "step_entered": p.step_entered,
                }
                for p in self.review_queue
            ],
            "review_queue_length": len(self.review_queue),

            "verification_queue": [
                {
                    "post_id": p.post_id,
                    "is_misinformation": p.is_misinformation,
                    "step_entered": p.step_entered,
                }
                for p in self.verification_queue
            ],
            "verification_queue_length": len(self.verification_queue),

            "metrics": {
                "misinformation_detected": self.metrics["misinformation_detected"],
                "misinformation_allowed": self.metrics["misinformation_allowed"],
                "false_positives": self.metrics["false_positives"],
                "correct_allows": self.metrics["correct_allows"],
                "total_spread": self.metrics["total_spread"],
                "total_reward": self.metrics["total_reward"],
                "trust_history": self.metrics["trust_history"],
                "actions_taken": self.metrics["actions_taken"],
            },
        }

    # ─── Internal Helpers ────────────────────

    def _next_state(self) -> EnvState:
        """Load the first post and return its state."""
        self._current_post = self._load_next_post()
        return self._state_from_post(self._current_post)

    def _load_next_post(self) -> Post:
        """Create a Post object from the next dataset entry."""
        data = self.dataset[self.dataset_index]
        self._post_counter += 1

        topic = data.get("topic", "general")
        sensitivity = self.TOPIC_SENSITIVITY.get(topic, "medium")
        engagement = data["virality"] * random.uniform(800, 50000)

        # Inject difficulty-dependent noise into observable signals
        if self.difficulty_mode == "easy":
            noise = random.uniform(-0.05, 0.05)
        elif self.difficulty_mode == "medium":
            noise = random.uniform(-0.15, 0.15)
        else:  # hard
            noise = random.uniform(-0.30, 0.30)

        credibility = max(0.0, min(1.0, data["credibility"] + noise))
        virality = max(0.0, min(1.0, data["virality"] + noise))

        post = Post(
            post_id=self._post_counter,
            content=data["content"],
            is_misinformation=data["is_misinformation"],
            difficulty=data["difficulty"],
            topic=topic,
            source_credibility=credibility,
            virality_score=virality,
            initial_engagement=round(engagement),
            partial_fact_check=data.get("partial_fact_check"),
            topic_sensitivity=sensitivity,
            current_spread_level=0.0,
            step_entered=self.step_count,
        )

        # Degrade fact-check signals in hard mode
        if self.difficulty_mode == "hard":
            if post.partial_fact_check == "strong_signal":
                post.partial_fact_check = random.choice(["weak_signal", None])

        return post

    def _state_from_post(self, post: Post) -> EnvState:
        """Convert a Post into an observable EnvState."""
        return EnvState(
            post_id=post.post_id,
            content=post.content,
            source_credibility=post.source_credibility,
            virality_score=post.virality_score,
            initial_engagement=post.initial_engagement,
            partial_fact_check=post.partial_fact_check,
            topic_sensitivity=post.topic_sensitivity,
            current_spread_level=post.current_spread_level,
            platform_trust_score=self.platform_trust_score,
            moderation_strictness=self.moderation_strictness,
            step=self.step_count,
            remaining_steps=self.max_steps - self.step_count,
        )