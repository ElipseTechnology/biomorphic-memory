#!/usr/bin/env python3
"""
Biomorphic Memory System for LLMs

A memory architecture modeled on biological memory consolidation:
- Hippocampus (short-term) → Neocortex (long-term) transfer
- Ebbinghaus forgetting curve with stability-based decay
- Importance signals (problem solved, patterns, emotions)
- Spaced repetition effect (retrieval strengthens memories)
- Nightly consolidation ("sleep")
"""

import json
import math
import os
import hashlib
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional, List, Dict, Any
from dataclasses import dataclass, asdict
from enum import Enum
import uuid

# ==============================================================================
# CONFIGURATION
# ==============================================================================

MEMORY_ROOT = Path(os.environ.get("MEMORY_ROOT", "~/.clawdbot/memory")).expanduser()
DECAY_HALF_LIFE_DAYS = 7  # Base half-life for stability=1
PROMOTION_THRESHOLD = 0.5  # Minimum importance to promote to long-term
MIN_IMPORTANCE_THRESHOLD = 0.05  # Below this, mark as decayed

# ==============================================================================
# EVENT TYPES & IMPORTANCE SIGNALS
# ==============================================================================

class EventType(Enum):
    """Event types with base importance scores."""
    # High importance (≥0.8)
    EXPLICIT_REMEMBER = ("explicit_remember", 1.0)
    PROBLEM_SOLVED = ("problem_solved", 0.9)
    DECISION_MADE = ("decision_made", 0.85)
    ERROR_LEARNED = ("error_learned", 0.85)
    
    # Medium importance (0.5-0.8)
    SKILL_ACQUIRED = ("skill_acquired", 0.75)
    PATTERN_DETECTED = ("pattern_detected", 0.7)
    PREFERENCE_LEARNED = ("preference_learned", 0.7)
    CONNECTION_MADE = ("connection_made", 0.6)
    
    # Low importance (<0.5)
    TASK_COMPLETED = ("task_completed", 0.3)
    INFORMATION_RETRIEVED = ("information_retrieved", 0.2)
    CONVERSATION_TURN = ("conversation_turn", 0.1)
    
    @property
    def name_str(self) -> str:
        return self.value[0]
    
    @property
    def base_importance(self) -> float:
        return self.value[1]


# ==============================================================================
# DATA STRUCTURES
# ==============================================================================

@dataclass
class ImportanceScore:
    """Tracks memory importance with decay dynamics."""
    base_score: float          # Initial importance (0-1)
    current_score: float       # After decay applied
    decay_rate: float          # Per-day decay factor
    last_accessed: str         # ISO timestamp
    access_count: int          # Number of retrievals
    stability: float           # Increases with each access (spaced repetition)
    
    def to_dict(self) -> dict:
        return asdict(self)
    
    @classmethod
    def from_dict(cls, d: dict) -> "ImportanceScore":
        return cls(**d)


@dataclass
class ConsolidationState:
    """Tracks consolidation status."""
    status: str                # pending | consolidated | decayed
    promoted_to: Optional[str] # Reference to long-term store location
    consolidation_date: Optional[str]
    
    def to_dict(self) -> dict:
        return asdict(self)
    
    @classmethod
    def from_dict(cls, d: dict) -> "ConsolidationState":
        return cls(**d)


@dataclass
class MemoryEvent:
    """A single memory event."""
    id: str
    timestamp: str
    event_type: str
    content: str
    context: Dict[str, Any]
    importance: ImportanceScore
    consolidation: ConsolidationState
    
    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "timestamp": self.timestamp,
            "event_type": self.event_type,
            "content": self.content,
            "context": self.context,
            "importance": self.importance.to_dict(),
            "consolidation": self.consolidation.to_dict(),
        }
    
    @classmethod
    def from_dict(cls, d: dict) -> "MemoryEvent":
        return cls(
            id=d["id"],
            timestamp=d["timestamp"],
            event_type=d["event_type"],
            content=d["content"],
            context=d.get("context", {}),
            importance=ImportanceScore.from_dict(d["importance"]),
            consolidation=ConsolidationState.from_dict(d["consolidation"]),
        )


# ==============================================================================
# CORE MEMORY OPERATIONS
# ==============================================================================

def generate_event_id() -> str:
    """Generate unique event ID."""
    return f"evt_{datetime.utcnow().strftime('%Y%m%d%H%M%S')}_{uuid.uuid4().hex[:8]}"


def create_memory_event(
    event_type: EventType,
    content: str,
    context: Optional[Dict] = None,
    importance_boost: float = 0.0
) -> MemoryEvent:
    """
    Create a new memory event with appropriate importance scoring.
    
    Args:
        event_type: Type of event (determines base importance)
        content: The actual memory content
        context: Additional context (tags, conversation_id, etc.)
        importance_boost: Additional importance (0-0.5)
    """
    now = datetime.utcnow().isoformat() + "Z"
    base_score = min(1.0, event_type.base_importance + importance_boost)
    
    return MemoryEvent(
        id=generate_event_id(),
        timestamp=now,
        event_type=event_type.name_str,
        content=content,
        context=context or {},
        importance=ImportanceScore(
            base_score=base_score,
            current_score=base_score,
            decay_rate=0.1,
            last_accessed=now,
            access_count=0,
            stability=1.0,
        ),
        consolidation=ConsolidationState(
            status="pending",
            promoted_to=None,
            consolidation_date=None,
        ),
    )


# ==============================================================================
# DECAY FUNCTION (Ebbinghaus Forgetting Curve)
# ==============================================================================

def calculate_current_importance(event: MemoryEvent) -> float:
    """
    Calculate current importance with decay.
    
    Based on Ebbinghaus forgetting curve:
    retention = e^(-t/S)
    
    Where:
    - t = time since last access (days)
    - S = stability factor (increases with each retrieval)
    """
    imp = event.importance
    last_accessed = datetime.fromisoformat(imp.last_accessed.rstrip("Z"))
    
    # Time since last access in days
    t = (datetime.utcnow() - last_accessed).total_seconds() / 86400
    
    # Stability-adjusted half-life
    # Higher stability = slower decay
    effective_half_life = DECAY_HALF_LIFE_DAYS * imp.stability
    
    # Exponential decay
    decay_factor = math.exp(-t * math.log(2) / effective_half_life)
    
    current = imp.base_score * decay_factor
    
    # Below threshold = effectively forgotten
    if current < MIN_IMPORTANCE_THRESHOLD:
        return 0.0
    
    return round(current, 4)


def on_memory_accessed(event: MemoryEvent) -> MemoryEvent:
    """
    Update memory when successfully retrieved and used.
    
    Implements spaced repetition: each retrieval increases stability,
    making the memory more resistant to decay.
    """
    imp = event.importance
    now = datetime.utcnow().isoformat() + "Z"
    
    # Increment access count
    imp.access_count += 1
    imp.last_accessed = now
    
    # Increase stability (diminishing returns)
    # Formula: new_stability = old_stability + 1/(1 + old_stability)
    # This gives: 1.0 → 1.5 → 1.9 → 2.2 → 2.4 → ...
    imp.stability = imp.stability + (1.0 / (1 + imp.stability))
    imp.stability = round(imp.stability, 2)
    
    # Reset current score to base (access "refreshes" the memory)
    imp.current_score = imp.base_score
    
    return event


# ==============================================================================
# STORAGE OPERATIONS
# ==============================================================================

def ensure_memory_dirs():
    """Create memory directory structure if not exists."""
    dirs = [
        MEMORY_ROOT / "scratch",
        MEMORY_ROOT / "episodic",
        MEMORY_ROOT / "semantic",
        MEMORY_ROOT / "procedural",
        MEMORY_ROOT / "consolidation",
        MEMORY_ROOT / "index",
    ]
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)


def append_to_session(event: MemoryEvent):
    """Append event to current session (short-term store)."""
    ensure_memory_dirs()
    session_file = MEMORY_ROOT / "scratch" / "session.jsonl"
    
    with open(session_file, "a") as f:
        f.write(json.dumps(event.to_dict()) + "\n")


def load_session_events() -> List[MemoryEvent]:
    """Load all events from current session."""
    session_file = MEMORY_ROOT / "scratch" / "session.jsonl"
    
    if not session_file.exists():
        return []
    
    events = []
    with open(session_file, "r") as f:
        for line in f:
            if line.strip():
                events.append(MemoryEvent.from_dict(json.loads(line)))
    
    return events


def save_to_episodic(event: MemoryEvent):
    """Save event to episodic memory (date-indexed)."""
    date_str = event.timestamp[:10]  # YYYY-MM-DD
    episodic_file = MEMORY_ROOT / "episodic" / f"{date_str}.jsonl"
    
    with open(episodic_file, "a") as f:
        f.write(json.dumps(event.to_dict()) + "\n")


def save_to_semantic(event: MemoryEvent):
    """Save event to semantic memory (facts/patterns)."""
    semantic_file = MEMORY_ROOT / "semantic" / "knowledge.jsonl"
    
    with open(semantic_file, "a") as f:
        f.write(json.dumps(event.to_dict()) + "\n")


def save_working_state(state: Dict[str, Any]):
    """Save current working state."""
    ensure_memory_dirs()
    working_file = MEMORY_ROOT / "scratch" / "working.json"
    
    with open(working_file, "w") as f:
        json.dump(state, f, indent=2)


def load_working_state() -> Dict[str, Any]:
    """Load current working state."""
    working_file = MEMORY_ROOT / "scratch" / "working.json"
    
    if not working_file.exists():
        return {}
    
    with open(working_file, "r") as f:
        return json.load(f)


# ==============================================================================
# CONSOLIDATION (The "Sleep" Process)
# ==============================================================================

def run_consolidation() -> Dict[str, Any]:
    """
    Run the consolidation process.
    
    This is the LLM equivalent of sleep-based memory consolidation:
    1. Load all short-term events
    2. Apply decay function to each
    3. Remove decayed events
    4. Promote high-importance events to long-term storage
    5. Generate summary for MEMORY.md
    """
    ensure_memory_dirs()
    
    # Load session events
    events = load_session_events()
    
    if not events:
        return {"status": "nothing_to_consolidate", "events_processed": 0}
    
    consolidated = []
    decayed = []
    promoted = []
    
    for event in events:
        # Apply decay
        current_importance = calculate_current_importance(event)
        event.importance.current_score = current_importance
        
        if current_importance == 0:
            # Memory has decayed below threshold
            decayed.append(event)
            event.consolidation.status = "decayed"
            continue
        
        # Check for promotion
        if (current_importance >= PROMOTION_THRESHOLD and 
            event.consolidation.status == "pending"):
            
            promoted.append(event)
            event.consolidation.status = "consolidated"
            event.consolidation.consolidation_date = datetime.utcnow().isoformat() + "Z"
            
            # Route to appropriate long-term store
            if event.event_type in ["problem_solved", "error_learned", "decision_made"]:
                save_to_episodic(event)
                event.consolidation.promoted_to = "episodic"
            elif event.event_type in ["pattern_detected", "preference_learned", "connection_made"]:
                save_to_semantic(event)
                event.consolidation.promoted_to = "semantic"
            else:
                save_to_episodic(event)  # Default to episodic
                event.consolidation.promoted_to = "episodic"
        
        consolidated.append(event)
    
    # Save consolidation report
    report = {
        "date": datetime.utcnow().isoformat() + "Z",
        "events_processed": len(events),
        "events_consolidated": len(consolidated),
        "events_decayed": len(decayed),
        "events_promoted": len(promoted),
        "promoted_events": [e.id for e in promoted],
        "decayed_events": [e.id for e in decayed],
    }
    
    report_file = MEMORY_ROOT / "consolidation" / f"{datetime.utcnow().strftime('%Y-%m-%d')}.json"
    with open(report_file, "w") as f:
        json.dump(report, f, indent=2)
    
    # Clear session file (memories are now either promoted or decayed)
    session_file = MEMORY_ROOT / "scratch" / "session.jsonl"
    with open(session_file, "w") as f:
        # Keep only non-decayed, non-promoted events for next session
        for event in consolidated:
            if event.consolidation.status == "pending":
                f.write(json.dumps(event.to_dict()) + "\n")
    
    return report


# ==============================================================================
# RETRIEVAL (Pre-Response Initialization)
# ==============================================================================

def search_memories(
    query: str,
    max_results: int = 10,
    min_importance: float = 0.1
) -> List[MemoryEvent]:
    """
    Search across all memory stores.
    
    NOTE: This is a simple keyword search. For production, use embeddings
    with vector similarity search (e.g., FAISS, ChromaDB).
    """
    results = []
    query_lower = query.lower()
    
    # Search episodic memory
    episodic_dir = MEMORY_ROOT / "episodic"
    if episodic_dir.exists():
        for file in episodic_dir.glob("*.jsonl"):
            with open(file, "r") as f:
                for line in f:
                    if line.strip():
                        event = MemoryEvent.from_dict(json.loads(line))
                        # Simple keyword match (replace with embedding search)
                        if query_lower in event.content.lower():
                            current_imp = calculate_current_importance(event)
                            if current_imp >= min_importance:
                                event.importance.current_score = current_imp
                                results.append(event)
    
    # Search semantic memory
    semantic_file = MEMORY_ROOT / "semantic" / "knowledge.jsonl"
    if semantic_file.exists():
        with open(semantic_file, "r") as f:
            for line in f:
                if line.strip():
                    event = MemoryEvent.from_dict(json.loads(line))
                    if query_lower in event.content.lower():
                        current_imp = calculate_current_importance(event)
                        if current_imp >= min_importance:
                            event.importance.current_score = current_imp
                            results.append(event)
    
    # Sort by current importance (highest first)
    results.sort(key=lambda e: e.importance.current_score, reverse=True)
    
    # Mark accessed memories
    for event in results[:max_results]:
        on_memory_accessed(event)
    
    return results[:max_results]


def initialize_for_response(query: str) -> Dict[str, Any]:
    """
    Pre-response initialization.
    
    Call this before generating any response to inject relevant memories.
    """
    # Load working state
    working_state = load_working_state()
    
    # Search for relevant memories
    relevant_memories = search_memories(query, max_results=10)
    
    # Format for context injection
    memory_context = []
    for mem in relevant_memories:
        memory_context.append({
            "type": mem.event_type.upper(),
            "content": mem.content,
            "stability": mem.importance.stability,
            "importance": mem.importance.current_score,
        })
    
    return {
        "working_state": working_state,
        "relevant_memories": memory_context,
        "memory_count": len(relevant_memories),
    }


# ==============================================================================
# CLI INTERFACE
# ==============================================================================

def main():
    """CLI for memory operations."""
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: biomorphic_memory.py <command> [args]")
        print("Commands:")
        print("  capture <type> <content>  - Capture a memory event")
        print("  search <query>            - Search memories")
        print("  consolidate               - Run consolidation")
        print("  status                    - Show memory status")
        return
    
    command = sys.argv[1]
    
    if command == "capture" and len(sys.argv) >= 4:
        event_type_str = sys.argv[2].upper()
        content = " ".join(sys.argv[3:])
        
        # Map string to EventType
        for et in EventType:
            if et.name == event_type_str:
                event = create_memory_event(et, content)
                append_to_session(event)
                print(f"Captured: {event.id}")
                return
        
        print(f"Unknown event type: {event_type_str}")
    
    elif command == "search" and len(sys.argv) >= 3:
        query = " ".join(sys.argv[2:])
        results = search_memories(query)
        for mem in results:
            print(f"[{mem.event_type}] (imp={mem.importance.current_score:.2f}) {mem.content[:80]}")
    
    elif command == "consolidate":
        report = run_consolidation()
        print(json.dumps(report, indent=2))
    
    elif command == "status":
        events = load_session_events()
        print(f"Session events: {len(events)}")
        working = load_working_state()
        print(f"Working state keys: {list(working.keys())}")
    
    else:
        print(f"Unknown command: {command}")


if __name__ == "__main__":
    main()

# ==============================================================================
# PATTERN MEMORY EXPORTS
# ==============================================================================

try:
    from .patterns import (
        Pattern,
        Prediction,
        PatternStore,
        learn_pattern,
        predict,
        before_response,
        after_response,
        update_accuracy,
        format_predictions_for_context,
    )
except ImportError:
    pass  # patterns module not available
