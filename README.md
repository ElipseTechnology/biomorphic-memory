# Biomorphic Memory System

A memory architecture for LLMs modeled on biological memory consolidation.

> *"The art is not in remembering everything. It's in remembering what matters."*

## Overview

LLMs have no native long-term memory. Context windows are temporary. This system solves that by implementing:

- **Hippocampus → Neocortex transfer** — Short-term events consolidate to long-term storage
- **Ebbinghaus forgetting curve** — Natural decay removes unimportant memories
- **Spaced repetition** — Retrieval strengthens memories
- **Importance signals** — Problem-solving, decisions, and errors are prioritized
- **Nightly consolidation** — A "sleep" process that promotes, prunes, and summarizes

## The Biological Model

```
[Experience] → [Hippocampus] → [Sleep/SWS] → [Neocortex]
               (temporary)     (consolidation)  (permanent)
```

**Key insight:** Brains don't remember everything. They remember what matters — emotional events, repeated patterns, novel information, things connected to existing knowledge. Everything else decays.

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     CONTEXT WINDOW                          │
│  (Working Memory — ephemeral, ~128k tokens)                 │
├─────────────────────────────────────────────────────────────┤
│                          ↑↓                                 │
│                  [RETRIEVAL / FLUSH]                        │
├─────────────────────────────────────────────────────────────┤
│                  SHORT-TERM STORE (RAM)                     │
│  scratch/session.jsonl — current session events             │
│  scratch/working.json — active task state                   │
│  TTL: 24 hours, decays if not accessed                      │
├─────────────────────────────────────────────────────────────┤
│                          ↑↓                                 │
│          [CONSOLIDATION — runs during "sleep"]              │
├─────────────────────────────────────────────────────────────┤
│                  LONG-TERM STORE (Disk)                     │
│  memory/episodic/ — What happened (events)                  │
│  memory/semantic/ — What I know (facts, patterns)           │
│  memory/procedural/ — How to do things (skills)             │
│  MEMORY.md — Curated narrative memory                       │
└─────────────────────────────────────────────────────────────┘
```

## Key Features

### 1. Automatic Importance Scoring

Events are scored based on biological importance signals:

```python
EVENT_IMPORTANCE = {
    "EXPLICIT_REMEMBER": 1.0,   # User said "remember this"
    "PROBLEM_SOLVED": 0.9,      # Pattern to remember
    "DECISION_MADE": 0.85,      # Reasoning to preserve
    "ERROR_LEARNED": 0.85,      # Mistake not to repeat
    "PATTERN_DETECTED": 0.7,    # Repeated behavior
    "PREFERENCE_LEARNED": 0.7,  # User preference
    "TASK_COMPLETED": 0.3,      # Routine — can forget
}
```

### 2. Natural Decay (Forgetting Curve)

```
retention = base_score × e^(-t / (stability × half_life))
```

| Time | Stability=1 | Stability=5 |
|------|-------------|-------------|
| 7 days | 50% | 87% |
| 30 days | 5% | 55% |
| 60 days | 0% | 30% |

### 3. Spaced Repetition Effect

Each successful retrieval increases stability:

```python
stability = stability + 1 / (1 + stability)
# 1.0 → 1.5 → 1.9 → 2.2 → 2.4 → ...
```

Frequently accessed memories become increasingly resistant to decay.

### 4. Nightly Consolidation

A cron job runs the "sleep" process:

1. Apply decay function to all short-term memories
2. Promote high-importance memories to long-term storage
3. Remove decayed memories (below threshold)
4. Generate narrative summary for MEMORY.md

## Installation

```bash
pip install biomorphic-memory
```

Or from source:

```bash
git clone https://github.com/ElipseTechnology/biomorphic-memory.git
cd biomorphic-memory
pip install -e .
```

## Usage

### Capture a memory event

```python
from biomorphic_memory import create_memory_event, append_to_session, EventType

event = create_memory_event(
    event_type=EventType.PROBLEM_SOLVED,
    content="Fixed auth issue by using refresh tokens",
    context={"tags": ["auth", "api"]}
)
append_to_session(event)
```

### Search memories

```python
from biomorphic_memory import search_memories

results = search_memories("authentication issues")
for mem in results:
    print(f"[{mem.event_type}] {mem.content}")
```

### Run consolidation

```python
from biomorphic_memory import run_consolidation

report = run_consolidation()
print(f"Promoted: {report['events_promoted']}")
print(f"Decayed: {report['events_decayed']}")
```

### Pre-response initialization

```python
from biomorphic_memory import initialize_for_response

# Call before generating any response
context = initialize_for_response("How did we fix the auth issue?")
# Returns: working_state, relevant_memories, memory_count
```

## CLI

```bash
# Capture an event
python -m biomorphic_memory capture PROBLEM_SOLVED "Fixed auth with refresh tokens"

# Search memories
python -m biomorphic_memory search "authentication"

# Run consolidation
python -m biomorphic_memory consolidate

# Check status
python -m biomorphic_memory status
```

## Integration with LLM Agents

### Clawdbot / Claude Code

Add to your `AGENTS.md`:

```markdown
## Memory Initialization (MANDATORY)

Before responding to ANY user query:
1. Load working memory: `scratch/working.json`
2. Semantic search: Run `memory_search` on query
3. Mark accessed memories (increases stability)
4. Inject relevant context into response

## Memory Capture (During Conversation)

Write to `scratch/session.jsonl` when:
- PROBLEM_SOLVED: A blocker was resolved
- DECISION_MADE: An explicit choice was made
- ERROR_LEARNED: A mistake + lesson
- EXPLICIT_REMEMBER: User says "remember"
- PATTERN_DETECTED: Same thing 3+ times
```

### Cron Job Setup

```json
{
  "name": "Memory Consolidation",
  "schedule": {"kind": "cron", "expr": "0 4 * * *"},
  "payload": {
    "message": "Run memory consolidation..."
  }
}
```

## Research Foundation

This system is based on:

1. **Memory Consolidation** — Hippocampus-neocortex transfer during sleep (Diekelmann & Born, 2010)
2. **Forgetting Curve** — Ebbinghaus's exponential decay (1885)
3. **Spaced Repetition** — Retrieval strengthens memory (Landauer & Bjork, 1978)
4. **Importance Signals** — Emotional salience, novelty, repetition

See `docs/ARCHITECTURE.md` for the full scientific background.

## License

MIT

## Contributing

PRs welcome. See `CONTRIBUTING.md`.

---

Built by [Elipse](https://elipse.tech) — Building the physical interface for humanity.
