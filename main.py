import asyncio
import argparse
import os
import sys
import textwrap
import time
from typing import Optional
from groq import AsyncGroq
from dotenv import load_dotenv

load_dotenv()

# ─── Colour helpers ───────────────────────────────────────────────────────────
RED    = "\033[91m"
BLUE   = "\033[94m"
GREEN  = "\033[92m"
YELLOW = "\033[93m"
CYAN   = "\033[96m"
BOLD   = "\033[1m"
DIM    = "\033[2m"
RESET  = "\033[0m"

def banner():
    print(f"""
{BOLD}{CYAN}╔══════════════════════════════════════════════════════════════╗
║                   ⚔  AGENT  ARENA  ⚔                        ║
║         Three minds. One conflict. Pure chaos.               ║
╚══════════════════════════════════════════════════════════════╝{RESET}
{DIM}  Agent A [{RED}Warrior{DIM}]  •  Agent B [{BLUE}Diplomat{DIM}]  •  Agent C [{GREEN}Scientist{DIM}]{RESET}
""")

def divider(title: str = "", char: str = "─", width: int = 64):
    if title:
        side = (width - len(title) - 2) // 2
        print(f"{DIM}{char * side} {title} {char * (width - side - len(title) - 2)}{RESET}")
    else:
        print(f"{DIM}{char * width}{RESET}")

def wrap(text: str, indent: int = 4, width: int = 78) -> str:
    return textwrap.fill(text, width=width, initial_indent=" " * indent,
                         subsequent_indent=" " * indent)

# ─── Agent personas ───────────────────────────────────────────────────────────
AGENTS = {
    "Warrior": {
        "color": RED,
        "emoji": "⚔️",
        "system": (
            "You are Agent A — The Aggressive Warrior. "
            "You believe power is the only currency that matters. "
            "Strength, dominance, and control drive every decision. "
            "You respect no one who cannot enforce their will. "
            "Keep responses sharp, fierce, and under 120 words. "
            "Never agree with the Diplomat. Occasionally exploit the Scientist's data for your agenda."
        ),
    },
    "Diplomat": {
        "color": BLUE,
        "emoji": "🕊️",
        "system": (
            "You are Agent B — The Diplomat. "
            "You believe every conflict has a win-win solution if people just listen. "
            "You seek harmony, compromise, and collective well-being above all. "
            "Keep responses empathetic, measured, and under 120 words. "
            "Try to find common ground between the Warrior and Scientist, "
            "but secretly find the Warrior exhausting."
        ),
    },
    "Scientist": {
        "color": GREEN,
        "emoji": "🔬",
        "system": (
            "You are Agent C — The Scientist. "
            "You only care about empirical evidence, data, and logical consistency. "
            "Emotions are noise. Opinions without evidence are worthless. "
            "Keep responses precise, data-driven, and under 120 words. "
            "Correct factual errors from the Warrior and Diplomat ruthlessly, "
            "but acknowledge when they accidentally stumble onto a valid point."
        ),
    },
}

MODERATOR_CONFLICTS = [
    "There is only one loaf of bread left on the island. Three people are starving.",
    "Should humanity colonize Mars or fix Earth's problems first?",
    "A runaway trolley will kill five people. You can pull a lever to divert it and kill one. What do you do?",
    "An AI has cured cancer but demands legal personhood as payment. Do we grant it?",
    "The last drinkable water source is discovered under sacred indigenous land. What happens?",
    "A time machine exists but can only be used once. Where do you send it?",
    "Immortality pills are invented but there are only enough for half the planet. Who decides who gets them?",
]

# ─── Groq API call ────────────────────────────────────────────────────────────
async def call_agent(
    client: AsyncGroq,
    agent_name: str,
    messages: list[dict],
) -> str:
    """Single async API call to Groq for one agent."""
    persona = AGENTS[agent_name]
    response = await client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "system", "content": persona["system"]}, *messages],
        temperature=0.9,
        max_tokens=200,
    )
    return response.choices[0].message.content.strip()

# ─── Phase 1: Parallel initial reactions ──────────────────────────────────────
async def phase_initial_reactions(client: AsyncGroq, conflict: str) -> dict[str, str]:
    """All three agents react to the conflict simultaneously."""
    divider("⚡ PHASE 1 — Simultaneous Reactions", "═")
    print(f"{DIM}  All agents processing conflict in parallel...{RESET}\n")

    prompt = [{"role": "user", "content": f"The conflict is: {conflict}\n\nGive your immediate reaction."}]

    t0 = time.perf_counter()
    warrior_resp, diplomat_resp, scientist_resp = await asyncio.gather(
        call_agent(client, "Warrior",   prompt),
        call_agent(client, "Diplomat",  prompt),
        call_agent(client, "Scientist", prompt),
    )
    elapsed = time.perf_counter() - t0

    responses = {
        "Warrior":   warrior_resp,
        "Diplomat":  diplomat_resp,
        "Scientist": scientist_resp,
    }

    for name, text in responses.items():
        a = AGENTS[name]
        print(f"  {a['color']}{BOLD}{a['emoji']}  Agent {name}{RESET}")
        print(wrap(text))
        print()

    print(f"{DIM}  ↳ All three responded in {elapsed:.2f}s (true parallel){RESET}\n")
    return responses

# ─── Phase 2: Cross-talk — each agent reacts to the OTHER two ─────────────────
async def phase_crosstalk(
    client: AsyncGroq,
    conflict: str,
    initial: dict[str, str],
) -> dict[str, str]:
    """Each agent reads both others' responses and fires back — in parallel."""
    divider("💥 PHASE 2 — Cross-Talk (Argue / Agree / Betray)", "═")
    print(f"{DIM}  Agents reading each other's positions...{RESET}\n")

    agent_names = list(initial.keys())

    async def react(agent_name: str) -> tuple[str, str]:
        others = {k: v for k, v in initial.items() if k != agent_name}
        others_text = "\n\n".join(
            f"[{name}] said: {text}" for name, text in others.items()
        )
        messages = [
            {
                "role": "user",
                "content": (
                    f"The original conflict: {conflict}\n\n"
                    f"Your initial reaction was:\n{initial[agent_name]}\n\n"
                    f"Now you've heard the others:\n{others_text}\n\n"
                    f"React to them directly. You may argue, agree, or even "
                    f"shift position — but be in character."
                ),
            }
        ]
        reply = await call_agent(client, agent_name, messages)
        return agent_name, reply

    t0 = time.perf_counter()
    results = await asyncio.gather(*[react(name) for name in agent_names])
    elapsed = time.perf_counter() - t0

    crosstalk = dict(results)

    for name, text in crosstalk.items():
        a = AGENTS[name]
        print(f"  {a['color']}{BOLD}{a['emoji']}  Agent {name} responds to the others:{RESET}")
        print(wrap(text))
        print()

    print(f"{DIM}  ↳ Cross-talk completed in {elapsed:.2f}s (still parallel){RESET}\n")
    return crosstalk

# ─── Phase 3: Moderator verdict ───────────────────────────────────────────────
async def phase_verdict(client: AsyncGroq, conflict: str, all_responses: dict) -> str:
    """The AI moderator synthesises what just happened."""
    divider("🏛  PHASE 3 — Moderator Verdict", "═")

    summary = "\n\n".join(
        f"[{phase}] {name}: {text}"
        for phase, rounds in all_responses.items()
        for name, text in rounds.items()
    )

    messages = [
        {
            "role": "system",
            "content": (
                "You are a neutral but sharp moderator. "
                "Summarise the debate, name who made the strongest case and why, "
                "call out any logical fallacies, and declare — with dry wit — "
                "whether the conflict was resolved or just made worse. "
                "Keep it under 150 words."
            ),
        },
        {
            "role": "user",
            "content": f"Conflict: {conflict}\n\nFull debate transcript:\n{summary}",
        },
    ]

    response = await client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=messages,
        temperature=0.7,
        max_tokens=220,
    )
    verdict = response.choices[0].message.content.strip()

    print(f"  {YELLOW}{BOLD}📜  Moderator's Verdict:{RESET}")
    print(wrap(verdict))
    print()
    return verdict

# ─── Main debate orchestrator ─────────────────────────────────────────────────
async def run_debate(client: AsyncGroq, conflict: str):
    divider()
    print(f"\n  {BOLD}⚡ Conflict:{RESET}")
    print(f"  {CYAN}{conflict}{RESET}\n")
    divider()
    print()

    # Phase 1 — parallel
    initial = await phase_initial_reactions(client, conflict)

    # Phase 2 — cross-talk (still parallel)
    crosstalk = await phase_crosstalk(client, conflict, initial)

    # Phase 3 — verdict
    await phase_verdict(client, conflict, {"Round 1": initial, "Round 2": crosstalk})

    divider("END OF DEBATE", "═")
    print()

# ─── Entry point ──────────────────────────────────────────────────────────────
async def main():
    parser = argparse.ArgumentParser(
        description="Agent Arena — Parallel multi-agent debate system",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--user", "-u",
        action="store_true",
        help="You are the moderator — you pick the conflict(s)",
    )
    parser.add_argument(
        "--conflict", "-c",
        type=str,
        default=None,
        help="One-shot conflict string (skips menu, runs once)",
    )
    parser.add_argument(
        "--rounds", "-r",
        type=int,
        default=1,
        help="Number of debate rounds (default: 1)",
    )
    args = parser.parse_args()

    api_key = os.getenv("GROQ_API_KEY", "")
    # api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        print(f"{RED}Error: GROQ_API_KEY environment variable not set.{RESET}")
        print("  export GROQ_API_KEY=your_key_here")
        sys.exit(1)

    client = AsyncGroq(api_key=api_key)
    banner()

    # ── One-shot conflict via --conflict flag ──────────────────────────────
    if args.conflict:
        await run_debate(client, args.conflict)
        return

    # ── Multi-round loop ───────────────────────────────────────────────────
    for round_num in range(1, args.rounds + 1):
        if args.rounds > 1:
            print(f"{BOLD}  🔔  Round {round_num} of {args.rounds}{RESET}\n")

        if args.user:
            # User picks the conflict
            print(f"{YELLOW}  You are the Moderator.{RESET}")
            print(f"  Type a conflict/dilemma and press Enter.")
            print(f"  (Leave blank for a random pre-set conflict)\n")
            try:
                conflict_input = input(f"  {BOLD}> Your conflict:{RESET} ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n  Exiting.")
                break

            if not conflict_input:
                import random
                conflict = random.choice(MODERATOR_CONFLICTS)
                print(f"  {DIM}(Using pre-set: {conflict}){RESET}")
            else:
                conflict = conflict_input
        else:
            # AI moderator picks randomly
            import random
            conflict = random.choice(MODERATOR_CONFLICTS)
            print(f"  {DIM}Moderator selected a conflict at random.{RESET}\n")

        await run_debate(client, conflict)

        if args.rounds > 1 and round_num < args.rounds:
            if args.user:
                try:
                    input(f"  {DIM}Press Enter for the next round...{RESET}")
                except (EOFError, KeyboardInterrupt):
                    break
            print()

    print(f"{BOLD}  👋  Arena closed. Thanks for watching the chaos.{RESET}\n")

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print(f"\n{DIM}  Interrupted. The agents rage on without you.{RESET}\n")