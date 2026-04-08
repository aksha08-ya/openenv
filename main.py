"""
main.py - Entry point for the Misinformation Containment Environment

Modes:
  1. Interactive CLI  — you act as the moderator
  2. Agent Simulation — run and compare all agents
  3. Quick Demo       — shows the environment in action
"""

import sys
import time
import random
from environment import MisinformationEnv
from agents import (
    RandomAgent, HeuristicAgent,
    ConservativeAgent, LiberalAgent,
    run_episode,
)


# ═══════════════════════════════════════════════════════════════════════════════
# DISPLAY HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

RESET  = "\033[0m"
BOLD   = "\033[1m"
RED    = "\033[91m"
GREEN  = "\033[92m"
YELLOW = "\033[93m"
CYAN   = "\033[96m"
BLUE   = "\033[94m"
MAGENTA= "\033[95m"
DIM    = "\033[2m"


def c(text, color):
    return f"{color}{text}{RESET}"


def bar(value, max_val=1.0, width=20, fill="█", empty="░"):
    """Simple ASCII progress bar."""
    ratio = min(value / max_val, 1.0)
    filled = int(ratio * width)
    return fill * filled + empty * (width - filled)


def color_for_score(score, high=0.75, low=0.35):
    if score >= high:
        return GREEN
    if score <= low:
        return RED
    return YELLOW


def print_header(title: str):
    w = 72
    print()
    print(c("═" * w, CYAN))
    print(c(f"  {title}", BOLD + CYAN))
    print(c("═" * w, CYAN))


def print_divider(char="─", width=72):
    print(c(char * width, DIM))


def print_trust_bar(trust: float):
    clr = color_for_score(trust / 100)
    bval = bar(trust, 100, width=25)
    print(f"  {c('Platform Trust', BOLD)}: {c(bval, clr)} {c(f'{trust:.1f}/100', clr)}")


def print_post(state, step):
    """Render the current post in a human-readable format."""
    print_header(f"STEP {step}  ·  POST #{state.post_id}")

    # Content
    content = state.content
    if len(content) > 280:
        content = content[:277] + "..."
    print(f"\n  {c('📝 Content', BOLD)}:")
    print(f"  {YELLOW}{content}{RESET}\n")

    # Signals
    fc_str = {
        None:           c("  None          (no signal)", DIM),
        "weak_signal":  c("  ⚠  Weak Signal   (uncertain)", YELLOW),
        "strong_signal":c("  ✔  Strong Signal (reliable)", GREEN),
    }[state.partial_fact_check]

    cred_color = color_for_score(state.source_credibility)
    viral_color = color_for_score(1 - state.virality_score)  # high virality = bad

    print(f"  {c('Credibility  ', BOLD)} [{bar(state.source_credibility, width=18)}] "
          f"{c(f'{state.source_credibility:.2f}', cred_color)}")
    print(f"  {c('Virality     ', BOLD)} [{bar(state.virality_score,      width=18)}] "
          f"{c(f'{state.virality_score:.2f}', viral_color)}")
    print(f"  {c('Engagement   ', BOLD)} ~{state.initial_engagement:,} interactions")

    sens_color = {
        "low":    GREEN,
        "medium": YELLOW,
        "high":   RED,
    }[state.topic_sensitivity]

    print(f"  {c('Sensitivity  ', BOLD)} {c(state.topic_sensitivity.upper(), sens_color)}")
    print(f"  {c('Fact-Check   ', BOLD)}{fc_str}")
    print(f"  {c('Spread Level ', BOLD)} [{bar(state.current_spread_level, width=18)}] "
          f"{state.current_spread_level:.3f}")
    print()
    print_trust_bar(state.platform_trust_score)
    print(f"  {c('Mod. Strictness', BOLD)}: {state.moderation_strictness:.2f}  "
          f"({c('lenient', GREEN) if state.moderation_strictness < 0.4 else c('strict', RED) if state.moderation_strictness > 0.6 else c('balanced', YELLOW)})")
    print()


def print_action_result(action, reward, info):
    """Display what happened after an action."""
    outcome = info.get("outcome", "unknown")
    trust_delta = info.get("trust_delta", 0.0)
    spread_penalty = info.get("spread_penalty", 0.0)

    outcome_display = {
        "correct_block":     c("✔  Misinformation BLOCKED",        GREEN),
        "false_positive":    c("✘  FALSE POSITIVE – true content blocked", RED),
        "misinfo_allowed":   c("✘  Misinformation ALLOWED to spread",     RED),
        "correct_allow":     c("✔  True content correctly allowed",       GREEN),
        "flagged_for_review":c("⏸  Post sent to review queue",            YELLOW),
        "verification_requested": c("🔍  Verification requested",          CYAN),
    }.get(outcome, c(f"?  {outcome}", DIM))

    print_divider()
    print(f"\n  {c('Action taken', BOLD)} : {c(action.upper(), BOLD + MAGENTA)}")
    print(f"  {c('Outcome     ', BOLD)} : {outcome_display}")

    reward_color = GREEN if reward >= 0 else RED
    print(f"  {c('Reward      ', BOLD)} : {c(f'{reward:+.3f}', reward_color)}")

    trust_color = GREEN if trust_delta >= 0 else RED
    trust_sign  = "+" if trust_delta >= 0 else ""
    print(f"  {c('Trust Δ     ', BOLD)} : {c(f'{trust_sign}{trust_delta:.2f}', trust_color)}")

    if spread_penalty > 0:
        print(f"  {c('Spread cost ', BOLD)} : {c(f'-{spread_penalty:.3f}', RED)}")

    print()


def print_metrics(metrics: dict, agent_name: str = ""):
    """Render a full metrics summary panel."""
    print_header(f"RESULTS — {agent_name}")

    ce   = metrics["containment_efficiency"]
    fpr  = metrics["false_positive_rate"]
    scs  = metrics["spread_control_score"]
    fs   = metrics["final_score"]
    trust= metrics["platform_trust_score"]

    print(f"\n  {c('Posts Processed    ', BOLD)}: {metrics['steps_taken']}")
    tr = metrics['total_reward']
    print(f"  {c('Total Reward       ', BOLD)}: {c(f'{tr:+.2f}', GREEN if tr >= 0 else RED)}")
    print()
    print(f"  {c('Misinformation Detected ', BOLD)}: {c(str(metrics['misinformation_detected']), GREEN)}")
    print(f"  {c('Misinformation Allowed  ', BOLD)}: {c(str(metrics['misinformation_allowed']), RED)}")
    print(f"  {c('False Positives         ', BOLD)}: {c(str(metrics['false_positives']), YELLOW)}")
    print(f"  {c('Correct Allows          ', BOLD)}: {c(str(metrics['correct_allows']), GREEN)}")
    print()
    print(f"  {c('Containment Efficiency  ', BOLD)}: "
          f"{c(f'{ce:.1f}%', color_for_score(ce, 75, 40))}")
    print(f"  {c('False Positive Rate     ', BOLD)}: "
          f"{c(f'{fpr:.1f}%', color_for_score(1 - fpr/100))}  (lower is better)")
    print(f"  {c('Spread Control Score    ', BOLD)}: "
          f"{c(f'{scs:.1f}', color_for_score(scs, 75, 40))}")
    print()
    print_trust_bar(trust)
    print(f"  {c('Avg Response Time       ', BOLD)}: {metrics['avg_response_time']:.2f} steps")
    print()

    print(f"  {c('Actions breakdown:', BOLD)}")
    for act, count in metrics["actions_taken"].items():
        pct = count / max(1, metrics["steps_taken"]) * 100
        print(f"    {act:25s}: {int(count):3d}  ({pct:.0f}%)")

    print()
    fs_color = GREEN if fs >= 60 else YELLOW if fs >= 30 else RED
    print(f"  {c('━━━ FINAL SCORE', BOLD + CYAN)} : {c(f'{fs:.2f}', BOLD + fs_color)}")
    print()


# ═══════════════════════════════════════════════════════════════════════════════
# INTERACTIVE CLI MODE
# ═══════════════════════════════════════════════════════════════════════════════

ACTION_KEYS = {
    "1": "allow",
    "a": "allow",
    "2": "flag_for_review",
    "f": "flag_for_review",
    "3": "block",
    "b": "block",
    "4": "request_verification",
    "v": "request_verification",
}


def interactive_mode():
    """Human-in-the-loop interactive moderation CLI."""
    print_header("MISINFORMATION CONTAINMENT ENVIRONMENT — Interactive Mode")
    print(f"""
  You are the content moderator. For each post you will:
    {c('[1] ALLOW', GREEN)}           — publish the content
    {c('[2] FLAG FOR REVIEW', YELLOW)} — defer to human review team
    {c('[3] BLOCK', RED)}             — remove the content immediately
    {c('[4] REQUEST VERIFICATION', CYAN)} — request fact-check (slower)

  Your goal: stop misinformation without censoring true content.
  Careful — over-blocking damages platform trust!
""")

    n_posts = _ask_int("  How many posts to moderate? (5–55, default 15): ", 15, 5, 55)
    env = MisinformationEnv(shuffle=True, max_steps=n_posts)
    state = env.reset()
    done = False
    step = 0
    total_reward = 0.0

    while not done:
        print_post(state, step + 1)

        # Prompt
        choice = None
        while choice not in ACTION_KEYS:
            choice = input(
                f"  Your action [{c('1',GREEN)}=allow | {c('2',YELLOW)}=flag | "
                f"{c('3',RED)}=block | {c('4',CYAN)}=verify]: "
            ).strip().lower()
            if choice == "q":
                print("  Exiting...")
                print_metrics(env.get_metrics(), "Human Moderator")
                return
            if choice not in ACTION_KEYS:
                print(c("  Invalid choice. Enter 1/2/3/4 (or a/f/b/v). Press 'q' to quit.", RED))

        action = ACTION_KEYS[choice]
        next_state, reward, done, info = env.step(action)
        total_reward += reward

        print_action_result(action, reward, info)
        time.sleep(0.3)

        state = next_state
        step += 1

    print_metrics(env.get_metrics(), "Human Moderator")


# ═══════════════════════════════════════════════════════════════════════════════
# AGENT SIMULATION MODE
# ═══════════════════════════════════════════════════════════════════════════════

def simulation_mode():
    """Run and compare all agents over multiple episodes."""
    print_header("AGENT SIMULATION — Comparing Moderation Strategies")

    agents = [
        RandomAgent(),
        HeuristicAgent(),
        ConservativeAgent(),
        LiberalAgent(),
    ]

    n_episodes = _ask_int("  Episodes per agent (1–10, default 3): ", 3, 1, 10)
    n_posts    = _ask_int("  Posts per episode  (5–55, default 30): ", 30, 5, 55)

    all_results = {}

    for agent in agents:
        print(f"\n  {c(f'Running {agent.name}...', BOLD + CYAN)}", end="", flush=True)
        episode_scores = []

        for ep in range(n_episodes):
            env = MisinformationEnv(shuffle=True, max_steps=n_posts)
            metrics = run_episode(agent, env, verbose=False)
            episode_scores.append(metrics)
            print(".", end="", flush=True)

        print(f" {c('done', GREEN)}")

        # Average metrics across episodes
        avg = _average_metrics(episode_scores)
        all_results[agent.name] = avg

    # Print individual summaries
    for name, metrics in all_results.items():
        print_metrics(metrics, name)

    # Comparison table
    _print_comparison_table(all_results)


def _average_metrics(metrics_list: list) -> dict:
    """Average numeric fields across episodes."""
    if not metrics_list:
        return {}
    keys = metrics_list[0].keys()
    avg = {}
    for k in keys:
        v = metrics_list[0][k]
        if isinstance(v, (int, float)):
            avg[k] = sum(m[k] for m in metrics_list) / len(metrics_list)
        elif isinstance(v, dict):
            avg[k] = {
                subk: sum(m[k][subk] for m in metrics_list) / len(metrics_list)
                for subk in v
            }
        else:
            avg[k] = v
    return avg


def _print_comparison_table(results: dict):
    """Print a side-by-side comparison table."""
    print_header("COMPARISON TABLE")
    col_w = 18
    agents = list(results.keys())

    # Header
    header = f"  {'Metric':<28}" + "".join(f"{a:>{col_w}}" for a in agents)
    print(c(header, BOLD))
    print_divider()

    rows = [
        ("Containment Eff. (%)",  "containment_efficiency", True),
        ("False Positive Rate (%)", "false_positive_rate",   False),
        ("Spread Control Score",   "spread_control_score",   True),
        ("Platform Trust",         "platform_trust_score",   True),
        ("Total Reward",           "total_reward",            True),
        ("Final Score",            "final_score",             True),
    ]

    for label, key, higher_better in rows:
        values = [results[a].get(key, 0) for a in agents]
        best = max(values) if higher_better else min(values)

        row = f"  {label:<28}"
        for val, agent in zip(values, agents):
            val_str = f"{val:.1f}"
            is_best = abs(val - best) < 0.01
            clr = GREEN if is_best else RESET
            row += f"{c(val_str, clr):>{col_w + len(clr) + len(RESET)}}"
        print(row)

    print_divider()
    print()


# ═══════════════════════════════════════════════════════════════════════════════
# QUICK DEMO MODE
# ═══════════════════════════════════════════════════════════════════════════════

def demo_mode():
    """Automated demo showing the heuristic agent in action."""
    print_header("QUICK DEMO — HeuristicAgent (12 posts)")
    print(f"\n  {c('Watch the agent make decisions in real-time...', DIM)}\n")

    agent = HeuristicAgent()
    env = MisinformationEnv(shuffle=True, max_steps=12)
    state = env.reset()
    done = False
    step = 0

    while not done:
        action = agent.act(state)

        # Show post summary (abbreviated for demo)
        content_preview = state.content[:90] + ("..." if len(state.content) > 90 else "")
        cred_color = color_for_score(state.source_credibility)
        viral_color = color_for_score(1 - state.virality_score)

        print(f"  {c(f'Post #{state.post_id}', BOLD)}  "
              f"Cred={c(f'{state.source_credibility:.2f}', cred_color)}  "
              f"Viral={c(f'{state.virality_score:.2f}', viral_color)}  "
              f"FC={state.partial_fact_check or 'none':15s}  "
              f"Sens={state.topic_sensitivity}")
        print(f'  {DIM}"{content_preview}"{RESET}')

        next_state, reward, done, info = env.step(action)
        outcome = info.get("outcome", "?")

        action_color = {
            "allow": GREEN,
            "block": RED,
            "flag_for_review": YELLOW,
            "request_verification": CYAN,
        }[action]

        outcome_icon = {
            "correct_block":           "✔",
            "false_positive":          "✘",
            "misinfo_allowed":         "✘",
            "correct_allow":           "✔",
            "flagged_for_review":      "⏸",
            "verification_requested":  "🔍",
        }.get(outcome, "?")

        reward_color = GREEN if reward >= 0 else RED
        print(f"  → {c(action.upper(), action_color + BOLD):30s}  "
              f"{outcome_icon} {outcome:28s}  "
              f"Reward: {c(f'{reward:+.2f}', reward_color)}  "
              f"Trust: {info['platform_trust_score']:.1f}")
        print()

        state = next_state
        step += 1
        time.sleep(0.05)

    print_metrics(env.get_metrics(), "HeuristicAgent")


# ═══════════════════════════════════════════════════════════════════════════════
# UTILITIES
# ═══════════════════════════════════════════════════════════════════════════════

def _ask_int(prompt: str, default: int, lo: int, hi: int) -> int:
    try:
        val = input(prompt).strip()
        if not val:
            return default
        val = int(val)
        return max(lo, min(hi, val))
    except (ValueError, EOFError):
        return default


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN MENU
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    print(c("""
╔══════════════════════════════════════════════════════════════════════╗
║       MISINFORMATION CONTAINMENT ENVIRONMENT  v1.0                  ║
║       A Multi-Step RL Moderation Simulation                          ║
╚══════════════════════════════════════════════════════════════════════╝
""", BOLD + CYAN))

    print(f"  {c('Select mode:', BOLD)}")
    print(f"    {c('[1]', CYAN)} Interactive  — you moderate posts in real-time")
    print(f"    {c('[2]', CYAN)} Simulation   — compare agent strategies")
    print(f"    {c('[3]', CYAN)} Demo         — watch the HeuristicAgent in action")
    print(f"    {c('[q]', DIM)} Quit")
    print()

    choice = input("  Your choice [1/2/3/q]: ").strip().lower()
    print()

    if choice in ("1", "i"):
        interactive_mode()
    elif choice in ("2", "s"):
        simulation_mode()
    elif choice in ("3", "d"):
        demo_mode()
    elif choice == "q":
        print("  Goodbye.")
    else:
        print(c("  Invalid choice. Running demo mode.", YELLOW))
        demo_mode()


if __name__ == "__main__":
    # Allow direct CLI argument: python main.py [interactive|sim|demo]
    if len(sys.argv) > 1:
        arg = sys.argv[1].lower()
        if arg in ("interactive", "i", "1"):
            interactive_mode()
        elif arg in ("sim", "simulation", "s", "2"):
            simulation_mode()
        elif arg in ("demo", "d", "3"):
            demo_mode()
        else:
            print(f"Unknown mode '{arg}'. Use: interactive | sim | demo")
    else:
        main()