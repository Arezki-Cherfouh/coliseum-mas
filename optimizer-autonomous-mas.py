"""
Agent Arena — True MAS Edition
================================
Fixes vs previous version:
- ArenaState now inherits from pydantic BaseModel (required by CrewAI Flow)
- MessageBus is held on the Flow instance directly (not in state) since
  Pydantic can't serialize arbitrary mutable objects
- Flow __init__ sets instance attributes before super().__init__() to avoid
  the proxy-state AttributeError
"""

import argparse
import os
import random
import sys
import time
from typing import Optional

from dotenv import load_dotenv
load_dotenv()

from pydantic import BaseModel
from crewai import Agent, LLM
from crewai.flow.flow import Flow, listen, start

# ── Colours ────────────────────────────────────────────────────────────────────
RED    = "\033[91m"
BLUE   = "\033[94m"
GREEN  = "\033[92m"
YELLOW = "\033[93m"
CYAN   = "\033[96m"
BOLD   = "\033[1m"
DIM    = "\033[2m"
RESET  = "\033[0m"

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

# ── UI helpers ─────────────────────────────────────────────────────────────────
def banner():
    print(f"""
{BOLD}{CYAN}╔══════════════════════════════════════════════════════════════╗
║        ⚔  AGENT ARENA — TRUE MAS EDITION  ⚔                 ║
║   CrewAI Flow · MessageBus · Staggered calls · Autonomy      ║
╚══════════════════════════════════════════════════════════════╝{RESET}
{DIM}  ⚔️  Warrior  •  🕊️  Diplomat  •  🔬  Scientist  •  🎩  Strategist{RESET}
{DIM}  Groq LLaMA 3.3 70B · 8s stagger · 60-word caps{RESET}
""")

def divider(title: str = "", char: str = "─", width: int = 66):
    if title:
        side = (width - len(title) - 2) // 2
        print(f"\n{DIM}{char * side} {title} {char * (width - side - len(title) - 2)}{RESET}\n")
    else:
        print(f"{DIM}{char * width}{RESET}")

def show(label: str, color: str, emoji: str, text: str):
    print(f"  {color}{BOLD}{emoji}  {label}{RESET}")
    for line in text.strip().split("\n"):
        print(f"    {line}")
    print()

# ── Message Bus ────────────────────────────────────────────────────────────────
class Message:
    __slots__ = ("sender", "phase", "round_num", "content")

    def __init__(self, sender: str, phase: str, round_num: int, content: str):
        self.sender    = sender
        self.phase     = phase
        self.round_num = round_num
        self.content   = content

class MessageBus:
    """
    Shared communication channel for all agents.

    Agents WRITE via post().
    Agents READ via read_others() — structured Message objects, not a text
    blob you assembled. This is what makes it a real MAS.
    """
    def __init__(self):
        self._messages: list[Message] = []

    def post(self, sender: str, phase: str, round_num: int, content: str):
        self._messages.append(Message(sender, phase, round_num, content))

    def read_others(self, phase: str, round_num: int, exclude: str) -> list[Message]:
        return [
            m for m in self._messages
            if m.phase == phase and m.round_num == round_num and m.sender != exclude
        ]

    def format_others(self, phase: str, round_num: int, exclude: str) -> str:
        msgs = self.read_others(phase, round_num, exclude)
        return "\n\n".join(f"[{m.sender}]: {m.content}" for m in msgs) or "(no messages yet)"

    def full_transcript(self) -> str:
        return "\n".join(
            f"R{m.round_num} [{m.phase}] {m.sender}: {m.content}"
            for m in self._messages
        )

# ── Flow state (Pydantic BaseModel — required by CrewAI Flow) ──────────────────
class ArenaState(BaseModel):
    conflict:     str = ""
    round_num:    int = 1
    max_rounds:   int = 3
    last_verdict: str = ""
    status:       str = "running"   # running | resolved | deadlock | complete

# ── LLM + agents ──────────────────────────────────────────────────────────────
def make_llm(api_key: str, temperature: float = 0.85) -> LLM:
    return LLM(
        model="groq/llama-3.3-70b-versatile",
        api_key=api_key,
        temperature=temperature,
        max_tokens=180,
    )

def build_agents(api_key: str) -> dict[str, Agent]:
    llm = make_llm(api_key)

    warrior = Agent(
        role="The Aggressive Warrior",
        goal="Assert that power and decisive action are the only real solutions. Never compromise.",
        backstory=(
            "Battle-hardened strategist. Compromise is surrender. "
            "You catalogue every weakness your opponents reveal and exploit it later."
        ),
        llm=llm, memory=True, allow_delegation=False,
        verbose=False, max_iter=2, max_retry_limit=3,
    )
    diplomat = Agent(
        role="The Diplomat",
        goal="Find consensus. Weave the strongest parts of each position into a unified proposal.",
        backstory=(
            "Seasoned negotiator, allergic to zero-sum thinking. "
            "You remember every promise made and hold people to them."
        ),
        llm=llm, memory=True, allow_delegation=False,
        verbose=False, max_iter=2, max_retry_limit=3,
    )
    scientist = Agent(
        role="The Scientist",
        goal="Ensure every claim is falsifiable. Correct errors. Propose the most logical solution.",
        backstory=(
            "Brilliant empiricist. The Warrior's bravado is statistically irrelevant. "
            "The Diplomat's consensus-seeking is epistemically weak. Data only."
        ),
        llm=llm, memory=True, allow_delegation=False,
        verbose=False, max_iter=2, max_retry_limit=3,
    )
    strategist = Agent(
        role="The Grand Strategist",
        goal="Synthesise all positions, name the strongest argument, declare debate status.",
        backstory=(
            "Legendary moderator. Scrupulously neutral, mercilessly honest. "
            "Calls out fallacies by name. Decides when the debate is over."
        ),
        llm=make_llm(api_key, temperature=0.4),
        memory=True, allow_delegation=False,
        verbose=False, max_iter=2, max_retry_limit=3,
    )
    return {
        "warrior": warrior, "diplomat": diplomat,
        "scientist": scientist, "strategist": strategist,
    }

# ── Direct LLM call with retry ─────────────────────────────────────────────────
def call_agent(agent: Agent, prompt: str, max_attempts: int = 5) -> str:
    """
    Calls agent.llm directly — bypasses Crew/Task/manager entirely,
    so no manager LLM can overwrite the agent's persona.
    Retries on 429 with exponential back-off.
    """
    delay = 15
    for attempt in range(1, max_attempts + 1):
        try:
            result = agent.llm.call(
                messages=[
                    {
                        "role": "system",
                        "content": (
                            f"You are {agent.role}. {agent.backstory} "
                            f"Goal: {agent.goal} "
                            "Stay strictly in character. Never break persona."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ]
            )
            return str(result).strip()
        except Exception as exc:
            msg = str(exc)
            is_rate = (
                "429" in msg
                or "rate_limit" in msg.lower()
                or "RateLimitError" in type(exc).__name__
            )
            if is_rate and attempt < max_attempts:
                wait = delay * attempt
                print(f"  {YELLOW}⚠  Rate limit (attempt {attempt}/{max_attempts}). "
                      f"Waiting {wait}s...{RESET}")
                time.sleep(wait)
            else:
                raise
    return "[error]"

# ── Arena Flow ─────────────────────────────────────────────────────────────────
class ArenaFlow(Flow[ArenaState]):
    """
    CrewAI Flow with Pydantic state.

    The MessageBus lives on self (not in state) because Pydantic can't
    serialize an arbitrary mutable object. State holds only JSON-safe fields.

    IMPORTANT: self._agents and self._bus must be set BEFORE super().__init__()
    because Flow.__init__() installs a __setattr__ proxy. Any attribute set
    after that point goes through the proxy, which tries to write to state —
    and fails if the attribute isn't a declared state field.
    """

    def __init__(self, agents: dict[str, Agent], conflict: str, max_rounds: int = 3):
        self._agents = agents       # set BEFORE super().__init__()
        self._bus    = MessageBus() # set BEFORE super().__init__()
        super().__init__()
        self.state.conflict   = conflict
        self.state.max_rounds = max_rounds
        self.state.round_num  = 1

    @property
    def agents(self) -> dict[str, Agent]:
        return self._agents

    @property
    def bus(self) -> MessageBus:
        return self._bus

    # ── Phase 1: reactions ─────────────────────────────────────────────────
    @start()
    def reaction_phase(self):
        rn = self.state.round_num
        divider(f"⚡ ROUND {rn} — Phase 1: Reactions", "═")

        debaters = [
            ("warrior",   RED,   "⚔️ ",  "Warrior"),
            ("diplomat",  BLUE,  "🕊️ ", "Diplomat"),
            ("scientist", GREEN, "🔬",   "Scientist"),
        ]

        history = self.bus.full_transcript()
        ctx = f"\n\nPRIOR DEBATE HISTORY:\n{history}" if history else ""

        for i, (key, color, emoji, label) in enumerate(debaters):
            agent = self.agents[key]
            prompt = (
                f"CONFLICT: \"{self.state.conflict}\"{ctx}\n\n"
                f"You are {agent.role}. State your position on this conflict. "
                "Be specific and decisive. 60 words or fewer. "
                "No preamble — launch straight into your argument."
            )
            reply = call_agent(agent, prompt)
            self.bus.post(label, "reaction", rn, reply)
            show(label, color, emoji, reply)

            if i < len(debaters) - 1:
                print(f"  {DIM}⏳ 8s stagger...{RESET}")
                time.sleep(8)

    # ── Phase 2: crosstalk ─────────────────────────────────────────────────
    @listen(reaction_phase)
    def crosstalk_phase(self):
        rn = self.state.round_num
        print(f"  {DIM}⏳ 10s before cross-talk...{RESET}")
        time.sleep(10)
        divider(f"💥 ROUND {rn} — Phase 2: Cross-Talk", "═")

        debaters = [
            ("warrior",   RED,   "⚔️ ",  "Warrior"),
            ("diplomat",  BLUE,  "🕊️ ", "Diplomat"),
            ("scientist", GREEN, "🔬",   "Scientist"),
        ]

        for i, (key, color, emoji, label) in enumerate(debaters):
            agent = self.agents[key]
            # Each agent reads structured peer messages from the bus directly
            peers = self.bus.format_others("reaction", rn, exclude=label)
            prompt = (
                f"CONFLICT: \"{self.state.conflict}\"\n\n"
                f"What your peers said this round:\n{peers}\n\n"
                f"You are {agent.role}. React directly to what your peers said. "
                "Name them. Challenge, correct, or find common ground. "
                "60 words or fewer. No preamble."
            )
            reply = call_agent(agent, prompt)
            self.bus.post(label, "crosstalk", rn, reply)
            show(f"{label} → fires back", color, emoji, reply)

            if i < len(debaters) - 1:
                print(f"  {DIM}⏳ 8s stagger...{RESET}")
                time.sleep(8)

    # ── Phase 3: verdict ───────────────────────────────────────────────────
    @listen(crosstalk_phase)
    def verdict_phase(self):
        rn = self.state.round_num
        print(f"  {DIM}⏳ 10s before verdict...{RESET}")
        time.sleep(10)
        divider(f"🎩 ROUND {rn} — Grand Strategist's Verdict", "═")

        is_final = (rn >= self.state.max_rounds)
        transcript = self.bus.full_transcript()

        resolution = (
            "End with exactly one of: [RESOLVED], [DEADLOCK], or [CONTINUE]. "
            "[RESOLVED]=genuine consensus reached. "
            "[DEADLOCK]=positions irreconcilable. "
            "[CONTINUE]=progress happening, more rounds needed."
        ) if not is_final else (
            "FINAL ROUND. Name the strongest argument, the weakest, one named fallacy. "
            "End with [RESOLVED] or [DEADLOCK]."
        )

        prompt = (
            f"CONFLICT: \"{self.state.conflict}\"\n\n"
            f"Full debate transcript:\n{transcript}\n\n"
            f"You are The Grand Strategist. Synthesise round {rn}. "
            f"{resolution} 100 words or fewer. Sharp, dry wit."
        )
        verdict = call_agent(self.agents["strategist"], prompt)
        self.bus.post("Strategist", "verdict", rn, verdict)
        self.state.last_verdict = verdict
        show("Grand Strategist", YELLOW, "🎩", verdict)

    # ── Loop control ───────────────────────────────────────────────────────
    @listen(verdict_phase)
    def loop_control(self):
        v = self.state.last_verdict.upper()

        if "[RESOLVED]" in v:
            print(f"  {GREEN}{BOLD}✅  RESOLVED — debate ends.{RESET}\n")
            self.state.status = "resolved"

        elif "[DEADLOCK]" in v:
            print(f"  {RED}{BOLD}🔒  DEADLOCK — debate ends.{RESET}\n")
            self.state.status = "deadlock"

        elif self.state.round_num < self.state.max_rounds:
            self.state.round_num += 1
            print(f"  {CYAN}{DIM}→ CONTINUE — round {self.state.round_num} starting...{RESET}\n")
            print(f"  {DIM}⏳ 15s between rounds...{RESET}")
            time.sleep(15)
            self.reaction_phase()   # agent-driven: Flow re-enters the pipeline

        else:
            print(f"  {DIM}Max rounds reached.{RESET}\n")
            self.state.status = "complete"

# ── Entry point ────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Agent Arena — True MAS Edition")
    parser.add_argument("--user",     "-u", action="store_true")
    parser.add_argument("--conflict", "-c", type=str, default=None)
    parser.add_argument("--rounds",   "-r", type=int, default=3)
    args = parser.parse_args()

    api_key = os.getenv("GROQ_API_KEY", "")
    if not api_key:
        print(f"{RED}Error: GROQ_API_KEY not set.{RESET}")
        sys.exit(1)

    banner()

    if args.conflict:
        conflict = args.conflict
    elif args.user:
        print(f"{YELLOW}  You are the Moderator.{RESET}")
        print("  Type your conflict. (Leave blank for random)\n")
        try:
            raw = input(f"  {BOLD}> Conflict:{RESET} ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n  Exiting.")
            sys.exit(0)
        conflict = raw if raw else random.choice(PRESET_CONFLICTS)
        if not raw:
            print(f"  {DIM}(Using preset: {conflict}){RESET}\n")
    else:
        conflict = random.choice(PRESET_CONFLICTS)
        print(f"  {DIM}AI Moderator selected conflict at random.{RESET}\n")

    print(f"\n  {BOLD}⚡ Conflict:{RESET}")
    print(f"  {CYAN}{conflict}{RESET}\n")
    divider()

    agents = build_agents(api_key)
    flow   = ArenaFlow(agents=agents, conflict=conflict, max_rounds=args.rounds)
    flow.kickoff()

    divider("ARENA CLOSED", "═")
    print(f"  {DIM}Status: {flow.state.status} | "
          f"Rounds: {flow.state.round_num}/{args.rounds}{RESET}\n")
    print(f"{BOLD}  👋  The arena is silent. The agents will remember.{RESET}\n")


if __name__ == "__main__":
    main()







# import argparse
# import os
# import random
# import sys
# import time
# from dataclasses import dataclass, field
# from typing import Optional

# from dotenv import load_dotenv
# load_dotenv()

# from crewai import Agent, LLM
# from crewai.flow.flow import Flow, listen, start

# # ── Colours ────────────────────────────────────────────────────────────────────
# RED    = "\033[91m"
# BLUE   = "\033[94m"
# GREEN  = "\033[92m"
# YELLOW = "\033[93m"
# CYAN   = "\033[96m"
# BOLD   = "\033[1m"
# DIM    = "\033[2m"
# RESET  = "\033[0m"

# PRESET_CONFLICTS = [
#     "There is only one loaf of bread left on the island. Three people are starving.",
#     "Should humanity colonize Mars or fix Earth's problems first?",
#     "A runaway trolley will kill five people. Pull a lever and kill one — or do nothing?",
#     "An AI has cured cancer but demands legal personhood as payment. Do we grant it?",
#     "The last drinkable water source lies under sacred indigenous land. What happens?",
#     "A time machine exists but can only be used once. Where do you send it?",
#     "Immortality pills exist but only for half the planet. Who decides who gets them?",
#     "Every job on Earth can now be done by robots. What is humanity's purpose?",
# ]

# # ── UI helpers ─────────────────────────────────────────────────────────────────
# def banner():
#     print(f"""
# {BOLD}{CYAN}╔══════════════════════════════════════════════════════════════╗
# ║        ⚔  AGENT ARENA — TRUE MAS EDITION  ⚔                 ║
# ║   CrewAI Flow · MessageBus · Staggered calls · Autonomy      ║
# ╚══════════════════════════════════════════════════════════════╝{RESET}
# {DIM}  ⚔️  Warrior  •  🕊️  Diplomat  •  🔬  Scientist  •  🎩  Strategist{RESET}
# {DIM}  Groq LLaMA 3.3 70B · 8s stagger · 60-word caps{RESET}
# """)

# def divider(title: str = "", char: str = "─", width: int = 66):
#     if title:
#         side = (width - len(title) - 2) // 2
#         print(f"\n{DIM}{char * side} {title} {char * (width - side - len(title) - 2)}{RESET}\n")
#     else:
#         print(f"{DIM}{char * width}{RESET}")

# def show(label: str, color: str, emoji: str, text: str):
#     print(f"  {color}{BOLD}{emoji}  {label}{RESET}")
#     for line in text.strip().split("\n"):
#         print(f"    {line}")
#     print()

# # ── Message Bus ────────────────────────────────────────────────────────────────
# @dataclass
# class Message:
#     """A single message posted by one agent to the shared bus."""
#     sender: str        # e.g. "Warrior", "Diplomat"
#     phase: str         # "reaction" | "crosstalk" | "verdict"
#     round_num: int
#     content: str

# class MessageBus:
#     """
#     Shared communication channel for all agents.

#     Agents WRITE to the bus via post().
#     Agents READ from the bus via read_others() — which returns every message
#     from a given phase except their own. This is genuine inter-agent
#     communication: each agent sees structured messages from peers, not a
#     text string you assembled for them.
#     """
#     def __init__(self):
#         self._messages: list[Message] = []

#     def post(self, sender: str, phase: str, round_num: int, content: str):
#         self._messages.append(Message(sender, phase, round_num, content))

#     def read_others(self, phase: str, round_num: int, exclude_sender: str) -> list[Message]:
#         return [
#             m for m in self._messages
#             if m.phase == phase and m.round_num == round_num
#             and m.sender != exclude_sender
#         ]

#     def read_all(self, phase: str, round_num: int) -> list[Message]:
#         return [
#             m for m in self._messages
#             if m.phase == phase and m.round_num == round_num
#         ]

#     def format_others(self, phase: str, round_num: int, exclude_sender: str) -> str:
#         msgs = self.read_others(phase, round_num, exclude_sender)
#         if not msgs:
#             return "(no messages yet)"
#         return "\n\n".join(f"[{m.sender}]: {m.content}" for m in msgs)

#     def format_all(self, phase: str, round_num: int) -> str:
#         msgs = self.read_all(phase, round_num)
#         if not msgs:
#             return "(no messages)"
#         return "\n\n".join(f"[{m.sender}]: {m.content}" for m in msgs)

#     def full_transcript(self) -> str:
#         lines = []
#         for m in self._messages:
#             lines.append(f"R{m.round_num} [{m.phase}] {m.sender}: {m.content}")
#         return "\n".join(lines)

# # ── Flow state ─────────────────────────────────────────────────────────────────
# @dataclass
# class ArenaState:
#     """
#     Typed state that CrewAI Flow persists across every phase and round.
#     Unlike passing a big text blob, this gives each flow step structured
#     access to the full debate history.
#     """
#     conflict: str = ""
#     round_num: int = 0
#     max_rounds: int = 3
#     last_verdict: str = ""
#     status: str = "running"      # "running" | "resolved" | "deadlock"
#     bus: MessageBus = field(default_factory=MessageBus)

# # ── LLM + agents ──────────────────────────────────────────────────────────────
# def make_llm(api_key: str, temperature: float = 0.85) -> LLM:
#     return LLM(
#         model="groq/llama-3.3-70b-versatile",
#         api_key=api_key,
#         temperature=temperature,
#         max_tokens=180,       # tight cap — 60-word outputs need ~120 tokens + margin
#     )

# def build_agents(api_key: str) -> dict[str, Agent]:
#     llm = make_llm(api_key)

#     warrior = Agent(
#         role="The Aggressive Warrior",
#         goal="Assert that power and decisive action are the only real solutions. Never compromise.",
#         backstory=(
#             "Battle-hardened. Compromise is surrender. "
#             "You catalogue every weakness your opponents reveal and exploit it later."
#         ),
#         llm=llm, memory=True, allow_delegation=False,
#         verbose=False, max_iter=2, max_retry_limit=3,
#     )
#     diplomat = Agent(
#         role="The Diplomat",
#         goal="Find consensus. Weave the strongest parts of each position into a unified proposal.",
#         backstory=(
#             "Seasoned negotiator. Allergic to zero-sum thinking. "
#             "You remember every promise made in this debate and hold people to them."
#         ),
#         llm=llm, memory=True, allow_delegation=False,
#         verbose=False, max_iter=2, max_retry_limit=3,
#     )
#     scientist = Agent(
#         role="The Scientist",
#         goal="Ensure every claim is falsifiable. Correct errors. Propose the most logical solution.",
#         backstory=(
#             "Brilliant empiricist. The Warrior's bravado is statistically irrelevant. "
#             "The Diplomat's consensus-seeking is epistemically weak. Data only."
#         ),
#         llm=llm, memory=True, allow_delegation=False,
#         verbose=False, max_iter=2, max_retry_limit=3,
#     )
#     strategist = Agent(
#         role="The Grand Strategist",
#         goal="Synthesise all positions, name the strongest argument, declare status.",
#         backstory=(
#             "Legendary moderator. Scrupulously neutral, mercilessly honest. "
#             "Calls out fallacies by name. Decides when the debate is over."
#         ),
#         llm=make_llm(api_key, temperature=0.4),
#         memory=True, allow_delegation=False,
#         verbose=False, max_iter=2, max_retry_limit=3,
#     )
#     return {
#         "warrior": warrior, "diplomat": diplomat,
#         "scientist": scientist, "strategist": strategist,
#     }

# # ── Core agent call with retry ─────────────────────────────────────────────────
# def call_agent(agent: Agent, prompt: str, max_attempts: int = 5) -> str:
#     """
#     Direct agent.execute_task()-style call via the agent's LLM.
#     Retries on 429 with exponential back-off starting at 15s.
#     """
#     delay = 15
#     for attempt in range(1, max_attempts + 1):
#         try:
#             # Use the agent's LLM directly — avoids Crew/Task overhead
#             # and the manager-LLM persona-overwrite bug entirely.
#             result = agent.llm.call(
#                 messages=[
#                     {
#                         "role": "system",
#                         "content": (
#                             f"You are {agent.role}. {agent.backstory} "
#                             f"Your goal: {agent.goal} "
#                             "Stay strictly in character. Never break persona."
#                         ),
#                     },
#                     {"role": "user", "content": prompt},
#                 ]
#             )
#             # crewai LLM.call() returns the string content directly
#             return str(result).strip()
#         except Exception as exc:
#             msg = str(exc)
#             is_rate_limit = (
#                 "429" in msg
#                 or "rate_limit" in msg.lower()
#                 or "RateLimitError" in type(exc).__name__
#             )
#             if is_rate_limit and attempt < max_attempts:
#                 wait = delay * attempt
#                 print(f"  {YELLOW}⚠  Rate limit (attempt {attempt}/{max_attempts}). "
#                       f"Waiting {wait}s...{RESET}")
#                 time.sleep(wait)
#             else:
#                 raise
#     return "[error]"

# # ── Arena Flow ─────────────────────────────────────────────────────────────────
# class ArenaFlow(Flow[ArenaState]):
#     """
#     CrewAI Flow with typed state.

#     Phases (each is a @listen step):
#       reaction_phase   — each debater posts their position to the bus
#       crosstalk_phase  — each debater reads peers from the bus, fires back
#       verdict_phase    — Strategist reads the full bus, posts verdict
#       loop_control     — checks verdict, either stops or increments round
#     """

#     def __init__(self, agents: dict[str, Agent], conflict: str, max_rounds: int = 3):
#         super().__init__()
#         self.agents = agents
#         self.state.conflict = conflict
#         self.state.max_rounds = max_rounds
#         self.state.round_num = 1

#     # ── Phase 1: reactions ─────────────────────────────────────────────────
#     @start()
#     def reaction_phase(self):
#         rn = self.state.round_num
#         divider(f"⚡ ROUND {rn} — Phase 1: Reactions", "═")

#         debaters = [
#             ("warrior",   RED,   "⚔️ ",  "Warrior"),
#             ("diplomat",  BLUE,  "🕊️ ", "Diplomat"),
#             ("scientist", GREEN, "🔬",   "Scientist"),
#         ]

#         # Full history for memory context
#         history = self.state.bus.full_transcript()
#         ctx = f"\n\nPRIOR DEBATE HISTORY:\n{history}" if history else ""

#         for key, color, emoji, label in debaters:
#             agent = self.agents[key]
#             prompt = (
#                 f"CONFLICT: \"{self.state.conflict}\"{ctx}\n\n"
#                 f"You are {agent.role}. State your position on this conflict. "
#                 f"Be specific and decisive. Exactly 60 words or fewer. "
#                 f"No preamble — launch straight into your argument."
#             )
#             reply = call_agent(agent, prompt)
#             self.state.bus.post(label, "reaction", rn, reply)
#             show(label, color, emoji, reply)

#             if key != "scientist":   # stagger between calls
#                 print(f"  {DIM}⏳ 8s stagger...{RESET}")
#                 time.sleep(8)

#     # ── Phase 2: crosstalk ─────────────────────────────────────────────────
#     @listen(reaction_phase)
#     def crosstalk_phase(self):
#         rn = self.state.round_num
#         print(f"  {DIM}⏳ 10s before cross-talk...{RESET}")
#         time.sleep(10)
#         divider(f"💥 ROUND {rn} — Phase 2: Cross-Talk", "═")

#         debaters = [
#             ("warrior",   RED,   "⚔️ ",  "Warrior"),
#             ("diplomat",  BLUE,  "🕊️ ", "Diplomat"),
#             ("scientist", GREEN, "🔬",   "Scientist"),
#         ]

#         for key, color, emoji, label in debaters:
#             agent = self.agents[key]
#             # Each agent reads peer messages directly from the bus
#             peers = self.state.bus.format_others("reaction", rn, exclude_sender=label)
#             prompt = (
#                 f"CONFLICT: \"{self.state.conflict}\"\n\n"
#                 f"Messages from your peers this round:\n{peers}\n\n"
#                 f"You are {agent.role}. React directly to what your peers said. "
#                 f"Name them. Challenge, correct, or find ground. "
#                 f"60 words or fewer. No preamble."
#             )
#             reply = call_agent(agent, prompt)
#             self.state.bus.post(label, "crosstalk", rn, reply)
#             show(f"{label} → fires back", color, emoji, reply)

#             if key != "scientist":
#                 print(f"  {DIM}⏳ 8s stagger...{RESET}")
#                 time.sleep(8)

#     # ── Phase 3: verdict ───────────────────────────────────────────────────
#     @listen(crosstalk_phase)
#     def verdict_phase(self):
#         rn = self.state.round_num
#         print(f"  {DIM}⏳ 10s before verdict...{RESET}")
#         time.sleep(10)
#         divider(f"🎩 ROUND {rn} — Grand Strategist's Verdict", "═")

#         is_final = (rn >= self.state.max_rounds)

#         # Strategist reads the FULL bus — all phases, all rounds
#         transcript = self.state.bus.full_transcript()

#         resolution = (
#             "End with exactly one token: [RESOLVED], [DEADLOCK], or [CONTINUE]. "
#             "[RESOLVED]=genuine consensus. [DEADLOCK]=irreconcilable. [CONTINUE]=more needed."
#         ) if not is_final else (
#             "FINAL ROUND. Name the strongest argument, the weakest, one named fallacy. "
#             "End with [RESOLVED] or [DEADLOCK]."
#         )

#         prompt = (
#             f"CONFLICT: \"{self.state.conflict}\"\n\n"
#             f"Full debate transcript:\n{transcript}\n\n"
#             f"You are The Grand Strategist. Synthesise round {rn}. "
#             f"{resolution} 100 words or fewer. Dry wit."
#         )
#         verdict = call_agent(self.agents["strategist"], prompt)
#         self.state.bus.post("Strategist", "verdict", rn, verdict)
#         self.state.last_verdict = verdict
#         show("Grand Strategist", YELLOW, "🎩", verdict)

#     # ── Loop control ───────────────────────────────────────────────────────
#     @listen(verdict_phase)
#     def loop_control(self):
#         v = self.state.last_verdict.upper()
#         if "[RESOLVED]" in v:
#             print(f"  {GREEN}{BOLD}✅  RESOLVED — debate ends.{RESET}\n")
#             self.state.status = "resolved"
#         elif "[DEADLOCK]" in v:
#             print(f"  {RED}{BOLD}🔒  DEADLOCK — debate ends.{RESET}\n")
#             self.state.status = "deadlock"
#         elif self.state.round_num < self.state.max_rounds:
#             self.state.round_num += 1
#             print(f"  {CYAN}{DIM}→ CONTINUE — round {self.state.round_num} starting...{RESET}\n")
#             print(f"  {DIM}⏳ 15s between rounds...{RESET}")
#             time.sleep(15)
#             # Manually re-trigger the pipeline for the next round
#             self.reaction_phase()
#         else:
#             print(f"  {DIM}Max rounds reached.{RESET}\n")
#             self.state.status = "complete"

# # ── Entry point ────────────────────────────────────────────────────────────────
# def main():
#     parser = argparse.ArgumentParser(description="Agent Arena — True MAS Edition")
#     parser.add_argument("--user", "-u", action="store_true",
#                         help="Type your own conflict")
#     parser.add_argument("--conflict", "-c", type=str, default=None)
#     parser.add_argument("--rounds", "-r", type=int, default=3)
#     args = parser.parse_args()

#     api_key = os.getenv("GROQ_API_KEY", "")
#     if not api_key:
#         print(f"{RED}Error: GROQ_API_KEY not set.{RESET}")
#         sys.exit(1)

#     banner()

#     if args.conflict:
#         conflict = args.conflict
#     elif args.user:
#         print(f"{YELLOW}  You are the Moderator.{RESET}")
#         print("  Type your conflict. (Leave blank for random)\n")
#         try:
#             raw = input(f"  {BOLD}> Conflict:{RESET} ").strip()
#         except (EOFError, KeyboardInterrupt):
#             print("\n  Exiting.")
#             sys.exit(0)
#         conflict = raw if raw else random.choice(PRESET_CONFLICTS)
#         if not raw:
#             print(f"  {DIM}(Using preset: {conflict}){RESET}\n")
#     else:
#         conflict = random.choice(PRESET_CONFLICTS)
#         print(f"  {DIM}AI Moderator selected conflict at random.{RESET}\n")

#     print(f"\n  {BOLD}⚡ Conflict:{RESET}")
#     print(f"  {CYAN}{conflict}{RESET}\n")
#     divider()

#     agents = build_agents(api_key)
#     flow = ArenaFlow(agents=agents, conflict=conflict, max_rounds=args.rounds)
#     flow.kickoff()

#     divider("ARENA CLOSED", "═")
#     print(f"  {DIM}Status: {flow.state.status} | "
#           f"Rounds: {flow.state.round_num}/{args.rounds}{RESET}\n")
#     print(f"{BOLD}  👋  The arena is silent. The agents will remember.{RESET}\n")


# if __name__ == "__main__":
#     main()