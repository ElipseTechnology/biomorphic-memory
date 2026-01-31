# Biomorphic Memory System for LLMs

*A memory architecture modeled on biological memory consolidation*

---

## I. Biological Foundation

### How Humans Remember

**1. Dual-Store Model (Hippocampus → Neocortex)**

```
ENCODING          CONSOLIDATION          LONG-TERM
   ↓                    ↓                    ↓
[Experience] → [Hippocampus] → [Sleep/SWS] → [Neocortex]
                 (temporary)    (transfer)    (permanent)
```

- **Hippocampus**: Fast learner, temporary store, limited capacity
- **Neocortex**: Slow learner, permanent store, unlimited capacity
- **Sleep/SWS**: The consolidation process that decides what transfers

**2. What Gets Consolidated (Importance Signals)**

| Signal | Biological Mechanism | Effect |
|--------|---------------------|--------|
| Emotional salience | Amygdala activation | Strong memories form instantly |
| Repetition | Synaptic strengthening (LTP) | Memories become more stable |
| Novelty | Dopamine release | New/surprising = more memorable |
| Association | Neural binding | Connected to existing knowledge = retained |
| Sleep replay | Hippocampal reactivation | Rehearsed memories consolidate |

**3. Forgetting Curve (Ebbinghaus)**

```
Retention = e^(-t/S)

Where:
- t = time since encoding
- S = stability (increases with each recall)
```

- Unrehearsed memories decay exponentially
- Each successful retrieval INCREASES stability
- Spaced repetition exploits this: review before decay

**4. What Animals Do Differently**

| Species | Memory Strategy |
|---------|----------------|
| Rats | Place cells create spatial maps; sleep replay of routes |
| Birds | Seasonal forgetting — hippocampus shrinks/regrows |
| Octopi | Distributed memory in arms (local processing) |
| Bees | Dance encodes spatial info; short-term only |

**Key insight from bats (Sam's analogy):**
Bats combine sonar + mental model. Memory isn't just storage — it's PREDICTION. They remember what to EXPECT, not every echo.

---

## II. Mapping to LLM Architecture

### The Translation

| Biology | LLM Equivalent | Implementation |
|---------|---------------|----------------|
| Hippocampus | Context window + `scratch/` | Fast, temporary, limited |
| Neocortex | `MEMORY.md` + knowledge graph | Slow, permanent, structured |
| Sleep/SWS | Consolidation cron job | Periodic review + transfer |
| Synaptic strength | Importance score (0-1) | Decays over time, increases on access |
| Amygdala | Event tagging (PROBLEM_SOLVED, etc.) | Flags high-importance events |
| Rehearsal | Retrieval + use | Accessing memory increases stability |

### The Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                         CONTEXT WINDOW                          │
│  (Working Memory — ~128k tokens, ephemeral)                     │
├─────────────────────────────────────────────────────────────────┤
│                              ↑↓                                 │
│                     [RETRIEVAL / FLUSH]                         │
│                              ↑↓                                 │
├─────────────────────────────────────────────────────────────────┤
│                    SHORT-TERM STORE (RAM)                       │
│  scratch/session.jsonl — current session events                 │
│  scratch/working.json — active task state                       │
│  TTL: 24 hours, no consolidation if not accessed                │
├─────────────────────────────────────────────────────────────────┤
│                              ↑↓                                 │
│            [CONSOLIDATION — runs during "sleep" cron]           │
│                              ↑↓                                 │
├─────────────────────────────────────────────────────────────────┤
│                    LONG-TERM STORE (Disk)                       │
│  memory/episodic/YYYY-MM-DD.jsonl — dated events                │
│  memory/semantic/knowledge.jsonl — facts, patterns              │
│  memory/procedural/skills.md — how-to knowledge                 │
│  MEMORY.md — curated narrative memory                           │
└─────────────────────────────────────────────────────────────────┘
```

---

## III. The Memory Schema

### Event Structure

```json
{
  "id": "evt_20260131_001",
  "timestamp": "2026-01-31T12:30:00Z",
  "type": "PROBLEM_SOLVED",           // Event type (importance signal)
  "content": "Fixed branch protection issue by using gh CLI",
  "context": {
    "conversation_id": "abc123",
    "preceding_events": ["evt_20260131_000"],
    "tags": ["github", "security", "tooling"]
  },
  "importance": {
    "base_score": 0.7,               // Initial importance (0-1)
    "current_score": 0.7,            // Decays over time
    "decay_rate": 0.1,               // Per-day decay
    "last_accessed": "2026-01-31T12:30:00Z",
    "access_count": 0,
    "stability": 1.0                 // Increases with each access
  },
  "consolidation": {
    "status": "pending",             // pending | consolidated | decayed
    "promoted_to": null,             // Reference to long-term store
    "consolidation_date": null
  }
}
```

### Event Types (Importance Signals)

```python
EVENT_IMPORTANCE = {
    # High importance (base_score >= 0.8)
    "PROBLEM_SOLVED": 0.9,      # A problem was solved — pattern to remember
    "DECISION_MADE": 0.85,      # Explicit decision with reasoning
    "ERROR_LEARNED": 0.85,      # Mistake + lesson learned
    "EXPLICIT_REMEMBER": 1.0,   # User said "remember this"
    
    # Medium importance (0.5-0.8)
    "PATTERN_DETECTED": 0.7,    # Repeated behavior observed
    "PREFERENCE_LEARNED": 0.7,  # User preference discovered
    "SKILL_ACQUIRED": 0.75,     # New capability learned
    "CONNECTION_MADE": 0.6,     # Link between concepts
    
    # Low importance (< 0.5)
    "TASK_COMPLETED": 0.3,      # Routine task done
    "INFORMATION_RETRIEVED": 0.2,  # Just looked something up
    "CONVERSATION_TURN": 0.1,   # Normal conversation
}
```

---

## IV. The Decay Function

### Ebbinghaus-Inspired Decay

```python
import math
from datetime import datetime, timedelta

def calculate_current_importance(event: dict) -> float:
    """
    Calculate current importance score with decay.
    
    Based on Ebbinghaus forgetting curve:
    retention = e^(-t/S)
    
    Where:
    - t = time since last access (days)
    - S = stability (increases with each successful retrieval)
    """
    base = event["importance"]["base_score"]
    stability = event["importance"]["stability"]
    last_accessed = datetime.fromisoformat(event["importance"]["last_accessed"])
    
    # Time since last access in days
    t = (datetime.utcnow() - last_accessed).total_seconds() / 86400
    
    # Decay factor (higher stability = slower decay)
    decay_factor = math.exp(-t / (stability * 10))  # 10-day base half-life
    
    current = base * decay_factor
    
    # Minimum threshold — below this, mark for potential removal
    if current < 0.05:
        return 0.0  # Decayed
    
    return current

def on_memory_accessed(event: dict) -> dict:
    """
    When a memory is successfully retrieved and used,
    increase its stability (spaced repetition effect).
    """
    event["importance"]["access_count"] += 1
    event["importance"]["last_accessed"] = datetime.utcnow().isoformat()
    
    # Stability increases with each access (diminishing returns)
    current_stability = event["importance"]["stability"]
    event["importance"]["stability"] = current_stability + (1.0 / (1 + current_stability))
    
    # Re-calculate current score (access resets decay)
    event["importance"]["current_score"] = event["importance"]["base_score"]
    
    return event
```

### Decay Schedule

| Time Since Access | Retention (stability=1) | Retention (stability=5) |
|------------------|-------------------------|-------------------------|
| 1 day | 90% | 98% |
| 3 days | 74% | 94% |
| 7 days | 50% | 87% |
| 14 days | 25% | 76% |
| 30 days | 5% | 55% |
| 60 days | 0% | 30% |

**Key insight:** High-stability memories (frequently accessed) persist for months. Low-stability memories (accessed once) decay within weeks.

---

## V. The Consolidation Process

### "Sleep" Job — Runs Nightly

```python
async def consolidation_job():
    """
    Biological model: SWS replays important memories, decides what to keep.
    
    This job:
    1. Loads all short-term events
    2. Applies decay function
    3. Removes decayed events
    4. Promotes high-importance events to long-term
    5. Generates narrative summary for MEMORY.md
    """
    
    # Load short-term store
    events = load_short_term_events("scratch/session.jsonl")
    
    consolidated = []
    decayed = []
    promoted = []
    
    for event in events:
        # Apply decay
        current_importance = calculate_current_importance(event)
        event["importance"]["current_score"] = current_importance
        
        if current_importance == 0:
            # Below threshold — let it go
            decayed.append(event)
            continue
        
        if current_importance >= 0.5 and event["consolidation"]["status"] == "pending":
            # High enough importance — promote to long-term
            promoted.append(event)
            event["consolidation"]["status"] = "consolidated"
            event["consolidation"]["consolidation_date"] = datetime.utcnow().isoformat()
            
            # Write to appropriate long-term store
            if event["type"] in ["PROBLEM_SOLVED", "ERROR_LEARNED"]:
                append_to_episodic(event)
            elif event["type"] in ["PATTERN_DETECTED", "PREFERENCE_LEARNED"]:
                append_to_semantic(event)
            elif event["type"] == "SKILL_ACQUIRED":
                append_to_procedural(event)
        
        consolidated.append(event)
    
    # Generate narrative summary for MEMORY.md
    if promoted:
        summary = generate_consolidation_summary(promoted)
        append_to_memory_md(summary)
    
    # Log consolidation results
    log_consolidation({
        "date": datetime.utcnow().isoformat(),
        "events_processed": len(events),
        "events_consolidated": len(consolidated),
        "events_decayed": len(decayed),
        "events_promoted": len(promoted)
    })
    
    return {
        "decayed": len(decayed),
        "promoted": len(promoted),
        "retained": len(consolidated)
    }
```

### Importance Boost Signals

During consolidation, certain patterns boost importance:

```python
def calculate_importance_boost(event: dict, all_events: list) -> float:
    """Additional importance based on context."""
    boost = 0.0
    
    # Pattern: Same type of event repeated = pattern detected
    similar_events = [e for e in all_events if e["type"] == event["type"]]
    if len(similar_events) >= 3:
        boost += 0.2  # Repeated patterns are worth remembering
    
    # Pattern: Event led to successful outcome
    if has_success_outcome(event, all_events):
        boost += 0.3  # Successful strategies should be remembered
    
    # Pattern: Event connected to existing long-term memory
    if connects_to_long_term(event):
        boost += 0.15  # Connected knowledge is more stable
    
    # Pattern: Emotional/explicit markers
    if "!" in event.get("content", "") or event.get("explicit_remember"):
        boost += 0.2
    
    return min(boost, 0.5)  # Cap boost at 0.5
```

---

## VI. Retrieval Before Response

### The Initialization Sequence

**Before answering ANY question, the LLM should:**

```python
async def pre_response_initialization(query: str, context: dict):
    """
    Biological model: Before acting, the brain retrieves relevant memories
    to inform the response. This is automatic and unconscious.
    
    For the LLM, we make this explicit.
    """
    
    # 1. Load working memory (current session state)
    working_memory = load_json("scratch/working.json")
    
    # 2. Semantic search long-term memory
    relevant_memories = await memory_search(
        query=query,
        stores=["memory/semantic/", "memory/episodic/", "MEMORY.md"],
        max_results=10,
        min_score=0.3
    )
    
    # 3. For each retrieved memory, mark as accessed (increases stability)
    for mem in relevant_memories:
        on_memory_accessed(mem)
    
    # 4. Build context injection
    memory_context = format_memories_for_context(relevant_memories)
    
    # 5. Check for explicit "remember this" items in recent history
    explicit_items = get_explicit_remember_items(working_memory)
    
    return {
        "working_memory": working_memory,
        "relevant_memories": relevant_memories,
        "memory_context": memory_context,
        "explicit_items": explicit_items
    }
```

### Context Injection Format

```markdown
## Retrieved Memories (auto-injected)

### Recent Working Context
- Currently working on: Trilok configurator
- Active decisions: Using Next.js 16, TypeScript strict mode
- Open questions: Pricing strategy for DSR Skymarq

### Relevant Long-Term Memories
1. [PATTERN] Sam prefers first-principles explanations (stability: 4.2)
2. [DECISION] eOS uses MQTT for all inter-service communication (stability: 3.1)
3. [PROBLEM_SOLVED] CSI sensing works on RPi 5 via Nexmon (stability: 2.0)

### Explicit Remember Items
- "Remember: No Elipse specifics on Moltbook"
```

---

## VII. Implementation for Clawdbot

### File Structure

```
~/.clawdbot/memory/
├── scratch/                    # Short-term (RAM-like)
│   ├── session.jsonl          # Current session events
│   └── working.json           # Active task state
├── episodic/                   # Event memories
│   └── YYYY-MM-DD.jsonl       # Date-indexed events
├── semantic/                   # Fact/pattern memories
│   ├── knowledge.jsonl        # Facts and patterns
│   └── people.jsonl           # People and relationships
├── procedural/                 # How-to memories
│   └── skills.md              # Learned procedures
├── consolidation/              # Consolidation logs
│   └── YYYY-MM-DD.json        # Daily consolidation reports
└── index/                      # Search indices
    └── embeddings.db          # Vector embeddings for semantic search
```

### AGENTS.md Integration

Add to AGENTS.md:

```markdown
## Memory Initialization (MANDATORY)

Before responding to ANY user query:

1. **Load working memory**: Read `scratch/working.json` for current task state
2. **Semantic search**: Run `memory_search` on query to retrieve relevant memories
3. **Check explicit items**: Look for "remember this" flags in recent context
4. **Mark accessed memories**: Update `last_accessed` on retrieved memories

This happens automatically. Do not skip.

## Memory Capture (During Conversation)

When these events occur, write to `scratch/session.jsonl`:

| Event | Trigger | Example |
|-------|---------|---------|
| PROBLEM_SOLVED | A blocker was resolved | "Fixed the API auth issue" |
| DECISION_MADE | An explicit choice was made | "Decided to use Next.js" |
| ERROR_LEARNED | A mistake + lesson | "Don't use unwrap() in Rust" |
| EXPLICIT_REMEMBER | User says "remember" | "Remember my meeting at 3pm" |
| PATTERN_DETECTED | Same thing 3+ times | "User always asks for IST time" |
| PREFERENCE_LEARNED | User preference revealed | "Prefers bullet points over prose" |

## Memory Consolidation (Automatic)

A nightly cron job runs consolidation:
- Applies decay to all short-term memories
- Promotes high-importance memories to long-term
- Removes decayed memories
- Generates summary for MEMORY.md
```

### Cron Job Setup

```bash
# Add to clawdbot cron
{
  "name": "Memory Consolidation",
  "schedule": { "kind": "cron", "expr": "0 4 * * *", "tz": "Asia/Kolkata" },
  "payload": {
    "message": "Run memory consolidation. Load scratch/session.jsonl, apply decay function, promote important memories to long-term stores, remove decayed memories, generate summary for MEMORY.md. Report what was consolidated, promoted, and decayed."
  }
}
```

---

## VIII. Summary: The Complete Model

```
                         ┌────────────────────────────┐
                         │     USER INTERACTION       │
                         └────────────┬───────────────┘
                                      │
                                      ▼
                    ┌─────────────────────────────────────┐
                    │       PRE-RESPONSE RETRIEVAL        │
                    │  • Load working memory              │
                    │  • Semantic search long-term        │
                    │  • Mark accessed (boost stability)  │
                    │  • Inject into context              │
                    └─────────────────────────────────────┘
                                      │
                                      ▼
                    ┌─────────────────────────────────────┐
                    │          LLM RESPONSE               │
                    │  (Informed by retrieved memories)   │
                    └─────────────────────────────────────┘
                                      │
                                      ▼
                    ┌─────────────────────────────────────┐
                    │       EVENT CAPTURE (Real-time)     │
                    │  • Detect importance signals        │
                    │  • Write to scratch/session.jsonl   │
                    │  • Assign base importance score     │
                    └─────────────────────────────────────┘
                                      │
                                      ▼ (Nightly)
                    ┌─────────────────────────────────────┐
                    │       CONSOLIDATION ("Sleep")       │
                    │  • Apply decay function             │
                    │  • Promote high-importance → LT     │
                    │  • Remove decayed memories          │
                    │  • Generate narrative summary       │
                    └─────────────────────────────────────┘
                                      │
                                      ▼
                    ┌─────────────────────────────────────┐
                    │       LONG-TERM STORAGE             │
                    │  • Episodic: What happened          │
                    │  • Semantic: What I know            │
                    │  • Procedural: How to do things     │
                    └─────────────────────────────────────┘
```

---

## IX. Key Differences from Current Systems

| Current Approach | Biomorphic System |
|-----------------|-------------------|
| Manual curation | Automatic importance scoring |
| All memories equal | Decay-weighted importance |
| Read entire files | Semantic retrieval + stability boost |
| No consolidation | Nightly "sleep" consolidation |
| Store everything | Natural decay removes noise |
| Static storage | Dynamic stability (retrieval strengthens) |

---

## X. Open Questions

1. **Embedding model**: What model for semantic search? Local (GGUF) vs API?
2. **Decay calibration**: What's the right half-life? 7 days? 14 days?
3. **Promotion threshold**: 0.5 importance? Higher?
4. **Cross-session continuity**: How to handle multi-model setups?
5. **Computational cost**: Balance retrieval depth vs. latency

---

*"The art is not in remembering everything. It's in remembering what matters."*
