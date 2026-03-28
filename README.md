# ⚔️ Agent Arena — Autonomous Edition

> Four AI agents debate moral dilemmas autonomously until consensus, deadlock, or exhaustion.

Built with **CrewAI** · **Groq LLaMA 3.1** · **Parallel async task execution** · **Persistent agent memory**

---

## What It Does

Agent Arena drops four AI agents into a structured debate loop over an ethical or philosophical conflict. Each round runs in three phases:

1. **Simultaneous Reactions** — all three debaters respond in parallel
2. **Cross-Talk** — agents read each other's positions and fire back, also in parallel
3. **Strategist Verdict** — a cooler-headed moderator synthesises the round and declares `[RESOLVED]`, `[DEADLOCK]`, or `[CONTINUE]`

The loop is **agent-driven**, not hardcoded — the Strategist autonomously decides whether the debate continues or ends.

---

## The Agents

| Agent             | Role               | Style                                                        |
| ----------------- | ------------------ | ------------------------------------------------------------ |
| ⚔️ **Warrior**    | Aggressive debater | Power-first, zero compromise, catalogues every weakness      |
| 🕊️ **Diplomat**   | Consensus seeker   | Bridge-builder, calls out hypocrisy, hunts for common ground |
| 🔬 **Scientist**  | Empiricist         | Falsifiable claims only, corrects errors on sight            |
| 🎩 **Strategist** | Moderator & judge  | Neutral, merciless, names fallacies, delivers final verdict  |

All three debaters have `allow_delegation=True` — they can sub-task each other mid-debate. The Strategist stays independent.

---

## Quickstart

### 1. Install dependencies

```bash
pip install crewai python-dotenv
```

### 2. Set your Groq API key

```bash
export GROQ_API_KEY=your_key_here
# or add it to a .env file
```

### 3. Run it

```bash
# Random conflict, up to 3 autonomous rounds
python arena.py

# You pick the conflict
python arena.py --user

# Pass a conflict directly
python arena.py --conflict "Should AGI development be paused?"

# Set max rounds
python arena.py --rounds 5
```

---

## CLI Options

| Flag               | Description                                                    |
| ------------------ | -------------------------------------------------------------- |
| `--user`, `-u`     | You type the conflict (or press Enter for a random one)        |
| `--conflict`, `-c` | Pass a conflict string directly                                |
| `--rounds`, `-r`   | Max autonomous rounds before forced termination (default: `3`) |

---

## How Autonomy Works

The debate loop checks the Strategist's verdict after each round:

```
[RESOLVED]  →  Agents reached a workable consensus. Stop.
[DEADLOCK]  →  Positions are entrenched. Stop.
[CONTINUE]  →  Progress detected. Run next round.
```

If `max_rounds` is hit, the Strategist delivers a **final verdict** — naming the strongest argument, the weakest, and any logical fallacies by name.

---

## Architecture

```
autonomous_debate()
│
├── Round N
│   ├── Phase 1: build_reaction_tasks()    ← parallel (async_execution=True)
│   │     ├── warrior_reaction
│   │     ├── diplomat_reaction
│   │     └── scientist_reaction
│   │
│   ├── Phase 2: build_crosstalk_tasks()   ← parallel
│   │     ├── warrior_crosstalk
│   │     ├── diplomat_crosstalk
│   │     └── scientist_crosstalk
│   │
│   └── Phase 3: build_verdict_task()      ← sequential
│         └── strategist_verdict
│
└── Check verdict → RESOLVED / DEADLOCK / CONTINUE → next round or exit
```

Each agent carries **full debate history as memory** into subsequent rounds — positions shift, contradictions get exposed, and prior concessions get weaponised.

---

## Preset Conflicts

If no conflict is provided, one is chosen at random:

- There is only one loaf of bread left on the island. Three people are starving.
- Should humanity colonize Mars or fix Earth's problems first?
- A runaway trolley will kill five. Pull a lever and kill one — or do nothing?
- An AI has cured cancer but demands legal personhood as payment. Do we grant it?
- Immortality pills exist but only for half the planet. Who decides who gets them?
- Every job on Earth can now be done by robots. What is humanity's purpose?
- _(and more)_

---

## Requirements

- Python 3.10+
- `crewai`
- `python-dotenv`
- A [Groq API key](https://console.groq.com/) (free tier works)

---

## License

MIT
