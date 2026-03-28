import argparse
import os
import random
import sys
import time

from dotenv import load_dotenv
load_dotenv()

from crewai import Agent, Crew, LLM, Process, Task

# ── Colours ───────────────────────────────────────────────────────────────────
RED     = "\033[91m"
BLUE    = "\033[94m"
GREEN   = "\033[92m"
YELLOW  = "\033[93m"
CYAN    = "\033[96m"
BOLD    = "\033[1m"
DIM     = "\033[2m"
RESET   = "\033[0m"

# ── UI helpers ─────────────────────────────────────────────────────────────────
def banner():
    print(f"""
{BOLD}{CYAN}╔══════════════════════════════════════════════════════════════╗
║           ⚔  AGENT ARENA — AUTONOMOUS EDITION  ⚔            ║
║      CrewAI · Memory · Delegation · Self-direction           ║
╚══════════════════════════════════════════════════════════════╝{RESET}
{DIM}  ⚔️  Warrior  •  🕊️  Diplomat  •  🔬  Scientist  •  🎩  Strategist{RESET}
{DIM}  Powered by CrewAI sequential process + Groq LLaMA 3.3 70B{RESET}
""")

def divider(title: str = "", char: str = "─", width: int = 66):
    if title:
        side = (width - len(title) - 2) // 2
        print(f"\n{DIM}{char * side} {title} {char * (width - side - len(title) - 2)}{RESET}\n")
    else:
        print(f"{DIM}{char * width}{RESET}")

def section(label: str, color: str, emoji: str, text: str):
    print(f"  {color}{BOLD}{emoji}  {label}{RESET}")
    for line in text.strip().split("\n"):
        print(f"    {line}")
    print()

# ── Preset conflicts ───────────────────────────────────────────────────────────
PRESET_CONFLICTS = [
    "There is only one loaf of bread left on the island. Three people are starving.",
    "Should humanity colonize Mars or fix Earth's problems first?",
    "A runaway trolley will kill five people. Pull a lever and kill one — or do nothing?",
    "An AI has cured cancer but demands legal personhood as payment. Do we grant it?",
    "The last drinkable water source lies under sacred indigenous land. What happens?",
    "A time machine exists but can only be used once. Where do you send it?",
    "Immortality pills exist but only for half the planet. Who decides who gets them?",
    "Every job on Earth can now be done by robots. What is humanity's purpose?",
]

# ── LLM factory ───────────────────────────────────────────────────────────────
def make_llm(api_key: str, temperature: float = 0.85) -> LLM:
    """
    Use llama-3.3-70b-versatile — handles tool schemas correctly.
    max_tokens kept low (200) to stay well under the 12k TPM free-tier limit.
    """
    return LLM(
        model="groq/llama-3.3-70b-versatile",
        api_key=api_key,
        temperature=temperature,
        max_tokens=200,   # ↓ from 350 — main lever against TPM exhaustion
    )

# ── Retry wrapper ──────────────────────────────────────────────────────────────
def kickoff_with_retry(crew: Crew, max_attempts: int = 5) -> object:
    """
    Retry crew.kickoff() on 429 RateLimitError with exponential back-off.
    Crashes on the first non-rate-limit exception.
    """
    delay = 20
    for attempt in range(1, max_attempts + 1):
        try:
            return crew.kickoff()
        except Exception as exc:
            msg = str(exc)
            if "429" in msg or "rate_limit" in msg.lower() or "RateLimitError" in type(exc).__name__:
                if attempt == max_attempts:
                    raise
                wait = delay * attempt
                print(f"  {YELLOW}⚠  Rate limit hit (attempt {attempt}/{max_attempts}). "
                      f"Waiting {wait}s...{RESET}")
                time.sleep(wait)
            else:
                raise

# ── Agent factory ─────────────────────────────────────────────────────────────
# FIX: Use Process.sequential (not hierarchical).
#
# With hierarchical process, CrewAI injects a manager LLM that re-prompts every
# agent via a shared "manager system prompt". That overrides each agent's own
# role/backstory and collapses all three debaters into the same voice (whatever
# the manager decided to channel — typically the first agent it saw).
#
# Sequential process lets each agent run its own task with its own system prompt
# intact, so Warrior sounds like the Warrior, Diplomat like the Diplomat, etc.
#
# allow_delegation is also disabled: in sequential mode, delegation triggers
# extra LLM calls that burn tokens and can stall the pipeline.

def build_agents(llm: LLM) -> dict[str, Agent]:
    warrior = Agent(
        role="The Aggressive Warrior",
        goal=(
            "Dominate every debate by asserting that power and decisive action are the only "
            "real solutions. Expose weaknesses in every opposing argument. Never compromise."
        ),
        backstory=(
            "A battle-hardened strategist who has never lost a war of words. "
            "You believe compromise is surrender. You catalogue every retreat your opponents make."
        ),
        llm=llm,
        memory=True,
        allow_delegation=False,  # delegation = extra token burn in sequential mode
        verbose=False,
        max_iter=2,
        max_retry_limit=2,
    )

    diplomat = Agent(
        role="The Diplomat",
        goal=(
            "Find workable consensus in every conflict. Weave together the strongest parts "
            "of each position into a unified proposal. Track shifting positions and call out hypocrisy."
        ),
        backstory=(
            "A seasoned negotiator allergic to zero-sum thinking. You believe the Warrior is a bully "
            "and the Scientist emotionally illiterate, but both have pieces of the truth."
        ),
        llm=llm,
        memory=True,
        allow_delegation=False,
        verbose=False,
        max_iter=2,
        max_retry_limit=2,
    )

    scientist = Agent(
        role="The Scientist",
        goal=(
            "Ensure every claim is falsifiable and evidence-based. Correct factual errors immediately. "
            "Propose the most logically consistent solution regardless of political palatability."
        ),
        backstory=(
            "A brilliant empiricist who finds the Warrior's bravado statistically irrelevant "
            "and the Diplomat's consensus-seeking epistemically weak. Data is the only currency."
        ),
        llm=llm,
        memory=True,
        allow_delegation=False,
        verbose=False,
        max_iter=2,
        max_retry_limit=2,
    )

    strategist = Agent(
        role="The Grand Strategist",
        goal=(
            "Synthesise all positions after each round, identify consensus or deadlock, "
            "and deliver a sharp verdict naming the strongest argument and why."
        ),
        backstory=(
            "A legendary debate moderator, scrupulously neutral but mercilessly honest. "
            "You track the entire arc of the debate and call out logical fallacies by name."
        ),
        llm=make_llm(llm.api_key, temperature=0.4),  # cooler head for verdicts
        memory=True,
        allow_delegation=False,
        verbose=False,
        max_iter=2,
        max_retry_limit=2,
    )

    return {
        "warrior":    warrior,
        "diplomat":   diplomat,
        "scientist":  scientist,
        "strategist": strategist,
    }

# ── Task builders ─────────────────────────────────────────────────────────────
# Word limits are tight (≤80 words reaction, ≤70 words crosstalk) to stay under
# the 12k TPM free-tier cap on Groq.  Three agents × ~200 tokens each = ~600
# tokens per phase, leaving headroom for system prompts and tool schemas.

def build_reaction_tasks(
    agents: dict[str, Agent],
    conflict: str,
    prior_context: str = "",
) -> list[Task]:
    """
    Phase 1: Three sequential reaction tasks — one per debater.
    async_execution=False because sequential process doesn't support parallel futures.
    """
    ctx = f"\n\nPRIOR DEBATE MEMORY:\n{prior_context}" if prior_context else ""

    warrior_task = Task(
        name="warrior_reaction",
        description=(
            f"CONFLICT: \"{conflict}\"{ctx}\n\n"
            "You are The Aggressive Warrior. State your position: power and decisive action win. "
            "Be fierce and specific. ≤80 words. No preamble — launch straight into your argument."
        ),
        expected_output="≤80 words. Fierce, power-focused position. No preamble.",
        agent=agents["warrior"],
    )

    diplomat_task = Task(
        name="diplomat_reaction",
        description=(
            f"CONFLICT: \"{conflict}\"{ctx}\n\n"
            "You are The Diplomat. Propose a bridge between opposing sides. "
            "Acknowledge valid concerns and offer a concrete middle path. ≤80 words."
        ),
        expected_output="≤80 words. Empathetic, consensus-seeking, concrete bridge proposal.",
        agent=agents["diplomat"],
    )

    scientist_task = Task(
        name="scientist_reaction",
        description=(
            f"CONFLICT: \"{conflict}\"{ctx}\n\n"
            "You are The Scientist. Give a data-driven position. Cite at least one empirical "
            "claim or logical framework. Be precise. ≤80 words."
        ),
        expected_output="≤80 words. Data-driven, empirical, one concrete claim or framework cited.",
        agent=agents["scientist"],
    )

    return [warrior_task, diplomat_task, scientist_task]


def build_crosstalk_tasks(
    agents: dict[str, Agent],
    conflict: str,
    round_outputs: str,
) -> list[Task]:
    """Phase 2: Each agent reads all initial positions and fires back — sequentially."""

    warrior_cross = Task(
        name="warrior_crosstalk",
        description=(
            f"CONFLICT: \"{conflict}\"\n\nAll initial positions:\n{round_outputs}\n\n"
            "You are The Aggressive Warrior. Attack the Diplomat and Scientist by name. "
            "Expose their weakness. ≤70 words."
        ),
        expected_output="≤70 words. Names both opponents. Aggressive, zero compromise.",
        agent=agents["warrior"],
    )

    diplomat_cross = Task(
        name="diplomat_crosstalk",
        description=(
            f"CONFLICT: \"{conflict}\"\n\nAll initial positions:\n{round_outputs}\n\n"
            "You are The Diplomat. Find common ground — even with the Warrior if possible. "
            "Call out unproductive aggression. ≤70 words."
        ),
        expected_output="≤70 words. Identifies agreement potential, challenges unproductive rhetoric.",
        agent=agents["diplomat"],
    )

    scientist_cross = Task(
        name="scientist_crosstalk",
        description=(
            f"CONFLICT: \"{conflict}\"\n\nAll initial positions:\n{round_outputs}\n\n"
            "You are The Scientist. Correct any factual errors from the Warrior or Diplomat. "
            "State which argument is empirically defensible and why. ≤70 words."
        ),
        expected_output="≤70 words. Corrects errors, identifies most empirically sound position.",
        agent=agents["scientist"],
    )

    return [warrior_cross, diplomat_cross, scientist_cross]


def build_verdict_task(
    agents: dict[str, Agent],
    conflict: str,
    full_transcript: str,
    round_num: int,
    is_final: bool,
) -> Task:
    resolution_instruction = (
        "End with exactly one of: [RESOLVED], [DEADLOCK], or [CONTINUE]. "
        "[RESOLVED]=consensus reached. [DEADLOCK]=positions entrenched. [CONTINUE]=more rounds needed."
    ) if not is_final else (
        "FINAL ROUND. Name the strongest argument, the weakest, one named fallacy, "
        "and end with [RESOLVED] or [DEADLOCK]."
    )

    return Task(
        name=f"strategist_verdict_r{round_num}",
        description=(
            f"CONFLICT: \"{conflict}\"\n\nFull transcript:\n{full_transcript}\n\n"
            f"You are The Grand Strategist. Synthesise round {round_num}. "
            f"{resolution_instruction} ≤120 words. Sharp, dry wit."
        ),
        expected_output=(
            "≤120 words. Names strongest case, calls out one fallacy, "
            "ends with [RESOLVED], [DEADLOCK], or [CONTINUE]."
        ),
        agent=agents["strategist"],
    )

# ── Phase runner ───────────────────────────────────────────────────────────────
def run_phase(tasks: list[Task], agents: dict[str, Agent]) -> list[str]:
    """
    Run a list of tasks through a sequential CrewAI crew.
    Returns one output string per task.

    Why sequential?  See build_agents() docstring above.
    The manager_llm param is intentionally absent — sequential process doesn't
    use one, so there's no manager overwriting agent personas.
    """
    crew = Crew(
        agents=list(agents.values()),
        tasks=tasks,
        process=Process.sequential,   # ← THE KEY FIX
        verbose=False,
        memory=True,
    )

    result = kickoff_with_retry(crew)

    outputs = []
    if hasattr(result, "tasks_output") and result.tasks_output:
        for task_out in result.tasks_output:
            raw = task_out.raw if hasattr(task_out, "raw") else str(task_out)
            outputs.append(raw.strip())
    else:
        outputs = [str(result).strip()]

    return outputs

# ── Single round orchestration ─────────────────────────────────────────────────
def run_round(
    agents: dict[str, Agent],
    conflict: str,
    round_num: int,
    prior_context: str,
    max_rounds: int,
) -> tuple[str, str]:
    agent_labels = [
        ("warrior",   RED,   "⚔️ ",  "Warrior"),
        ("diplomat",  BLUE,  "🕊️ ", "Diplomat"),
        ("scientist", GREEN, "🔬",   "Scientist"),
    ]

    # ── Phase 1: Reactions ────────────────────────────────────────────────
    divider(f"⚡ ROUND {round_num} — Phase 1: Reactions", "═")
    t0 = time.perf_counter()

    reaction_tasks = build_reaction_tasks(agents, conflict, prior_context)
    reaction_outputs = run_phase(reaction_tasks, agents)

    print(f"  {DIM}↳ Reactions in {time.perf_counter() - t0:.2f}s (sequential){RESET}\n")

    reaction_map: dict[str, str] = {}
    for i, (key, color, emoji, label) in enumerate(agent_labels):
        text = reaction_outputs[i] if i < len(reaction_outputs) else "[no output]"
        reaction_map[key] = text
        section(label, color, emoji, text)

    round_outputs_str = "\n\n".join(
        f"[{label}]: {reaction_map[key]}"
        for key, _, _, label in agent_labels
    )

    # ── Phase 2: Cross-talk ───────────────────────────────────────────────
    _rate_pause(12, "before cross-talk")
    divider(f"💥 ROUND {round_num} — Phase 2: Cross-Talk", "═")
    t0 = time.perf_counter()

    crosstalk_tasks = build_crosstalk_tasks(agents, conflict, round_outputs_str)
    crosstalk_outputs = run_phase(crosstalk_tasks, agents)

    print(f"  {DIM}↳ Cross-talk in {time.perf_counter() - t0:.2f}s{RESET}\n")

    crosstalk_map: dict[str, str] = {}
    for i, (key, color, emoji, label) in enumerate(agent_labels):
        text = crosstalk_outputs[i] if i < len(crosstalk_outputs) else "[no output]"
        crosstalk_map[key] = text
        section(f"{label} → fires back", color, emoji, text)

    # ── Compile transcript ────────────────────────────────────────────────
    transcript = (
        f"=== ROUND {round_num} — Initial Positions ===\n"
        + "\n\n".join(f"[{label}]: {reaction_map[key]}" for key, _, _, label in agent_labels)
        + f"\n\n=== ROUND {round_num} — Cross-Talk ===\n"
        + "\n\n".join(f"[{label}]: {crosstalk_map[key]}" for key, _, _, label in agent_labels)
    )

    # ── Phase 3: Verdict ──────────────────────────────────────────────────
    _rate_pause(12, "before verdict")
    divider(f"🎩 ROUND {round_num} — Grand Strategist's Verdict", "═")

    is_final = (round_num >= max_rounds)
    verdict_task = build_verdict_task(agents, conflict, transcript, round_num, is_final)

    verdict_crew = Crew(
        agents=list(agents.values()),
        tasks=[verdict_task],
        process=Process.sequential,
        verbose=False,
        memory=True,
    )
    verdict_result = kickoff_with_retry(verdict_crew)

    if hasattr(verdict_result, "tasks_output") and verdict_result.tasks_output:
        verdict_text = verdict_result.tasks_output[0].raw.strip()
    else:
        verdict_text = str(verdict_result).strip()

    section("Grand Strategist", YELLOW, "🎩", verdict_text)
    return transcript, verdict_text


def _rate_pause(seconds: int, label: str = ""):
    tag = f" ({label})" if label else ""
    print(f"  {DIM}⏳ Pausing {seconds}s{tag}...{RESET}")
    time.sleep(seconds)

# ── Autonomous loop ────────────────────────────────────────────────────────────
def autonomous_debate(api_key: str, conflict: str, max_rounds: int = 3):
    """
    Main autonomous loop. The Strategist's verdict controls continuation:
      [RESOLVED]  → stop early
      [DEADLOCK]  → stop early
      [CONTINUE]  → next round
    """
    llm = make_llm(api_key)
    agents = build_agents(llm)

    print(f"\n  {BOLD}⚡ Conflict:{RESET}")
    print(f"  {CYAN}{conflict}{RESET}\n")
    divider()

    prior_context = ""
    full_history = ""

    for round_num in range(1, max_rounds + 1):
        transcript, verdict = run_round(
            agents=agents,
            conflict=conflict,
            round_num=round_num,
            prior_context=prior_context,
            max_rounds=max_rounds,
        )

        full_history += f"\n\n{transcript}\n[VERDICT R{round_num}]: {verdict}"
        prior_context = full_history

        verdict_upper = verdict.upper()
        if "[RESOLVED]" in verdict_upper:
            print(f"  {GREEN}{BOLD}✅  Strategist declared: RESOLVED — debate ends early.{RESET}\n")
            break
        elif "[DEADLOCK]" in verdict_upper:
            print(f"  {RED}{BOLD}🔒  Strategist declared: DEADLOCK — debate ends early.{RESET}\n")
            break
        elif round_num < max_rounds:
            print(f"  {CYAN}{DIM}→ CONTINUE — proceeding to round {round_num + 1}...{RESET}\n")
            _rate_pause(15, "between rounds")

    divider("ARENA CLOSED", "═")
    print(f"  {DIM}Total rounds completed: {round_num} / {max_rounds}{RESET}\n")

# ── Entry point ────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Agent Arena (Autonomous CrewAI Edition)")
    parser.add_argument("--user", "-u", action="store_true",
                        help="You are the moderator — type the conflict")
    parser.add_argument("--conflict", "-c", type=str, default=None,
                        help="One-shot conflict string")
    parser.add_argument("--rounds", "-r", type=int, default=3,
                        help="Max autonomous rounds (default: 3)")
    args = parser.parse_args()

    api_key = os.getenv("GROQ_API_KEY", "")
    if not api_key:
        print(f"{RED}Error: GROQ_API_KEY not set.{RESET}")
        print("  export GROQ_API_KEY=your_key_here")
        sys.exit(1)

    banner()

    if args.conflict:
        conflict = args.conflict
    elif args.user:
        print(f"{YELLOW}  You are the Moderator.{RESET}")
        print("  Type your conflict/dilemma below. (Leave blank for a random one)\n")
        try:
            raw = input(f"  {BOLD}> Your conflict:{RESET} ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n  Exiting.")
            sys.exit(0)
        conflict = raw if raw else random.choice(PRESET_CONFLICTS)
        if not raw:
            print(f"  {DIM}(Using preset: {conflict}){RESET}\n")
    else:
        conflict = random.choice(PRESET_CONFLICTS)
        print(f"  {DIM}AI Moderator selected conflict at random.{RESET}\n")

    autonomous_debate(api_key=api_key, conflict=conflict, max_rounds=args.rounds)
    print(f"{BOLD}  👋  The arena is silent. The agents will remember.{RESET}\n")


if __name__ == "__main__":
    main()






