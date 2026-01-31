"""Tests for biomorphic memory system."""

import pytest
from datetime import datetime, timedelta
from biomorphic_memory import (
    EventType,
    MemoryEvent,
    ImportanceScore,
    ConsolidationState,
    create_memory_event,
    calculate_current_importance,
    on_memory_accessed,
)


class TestEventCreation:
    """Test memory event creation."""
    
    def test_create_problem_solved_event(self):
        event = create_memory_event(
            event_type=EventType.PROBLEM_SOLVED,
            content="Fixed the auth issue",
        )
        
        assert event.event_type == "problem_solved"
        assert event.importance.base_score == 0.9
        assert event.importance.stability == 1.0
        assert event.consolidation.status == "pending"
    
    def test_create_explicit_remember_event(self):
        event = create_memory_event(
            event_type=EventType.EXPLICIT_REMEMBER,
            content="Remember: meeting at 3pm",
        )
        
        assert event.importance.base_score == 1.0
    
    def test_importance_boost(self):
        event = create_memory_event(
            event_type=EventType.TASK_COMPLETED,
            content="Finished the task",
            importance_boost=0.3,
        )
        
        # Base is 0.3, boost is 0.3, total should be 0.6
        assert event.importance.base_score == 0.6


class TestDecayFunction:
    """Test the Ebbinghaus decay function."""
    
    def test_no_decay_immediately(self):
        event = create_memory_event(
            event_type=EventType.PROBLEM_SOLVED,
            content="Test event",
        )
        
        # Immediately after creation, no decay
        current = calculate_current_importance(event)
        assert current == pytest.approx(0.9, rel=0.01)
    
    def test_decay_after_time(self):
        event = create_memory_event(
            event_type=EventType.PROBLEM_SOLVED,
            content="Test event",
        )
        
        # Simulate 7 days passing (half-life at stability=1)
        past_time = (datetime.utcnow() - timedelta(days=7)).isoformat() + "Z"
        event.importance.last_accessed = past_time
        
        current = calculate_current_importance(event)
        # Should be approximately 50% of base (0.9 * 0.5 ≈ 0.45)
        assert current == pytest.approx(0.45, rel=0.1)
    
    def test_higher_stability_slower_decay(self):
        event = create_memory_event(
            event_type=EventType.PROBLEM_SOLVED,
            content="Test event",
        )
        
        # Set high stability
        event.importance.stability = 5.0
        
        # Simulate 7 days passing
        past_time = (datetime.utcnow() - timedelta(days=7)).isoformat() + "Z"
        event.importance.last_accessed = past_time
        
        current = calculate_current_importance(event)
        # With stability=5, decay is much slower
        assert current > 0.8  # Should retain more than 80%


class TestSpacedRepetition:
    """Test stability increase on access."""
    
    def test_access_increases_stability(self):
        event = create_memory_event(
            event_type=EventType.PATTERN_DETECTED,
            content="Test pattern",
        )
        
        initial_stability = event.importance.stability
        assert initial_stability == 1.0
        
        # Access the memory
        event = on_memory_accessed(event)
        
        assert event.importance.stability > initial_stability
        assert event.importance.access_count == 1
    
    def test_multiple_accesses_diminishing_returns(self):
        event = create_memory_event(
            event_type=EventType.PATTERN_DETECTED,
            content="Test pattern",
        )
        
        # Access 5 times
        for _ in range(5):
            event = on_memory_accessed(event)
        
        # Stability should be around 2.4 (diminishing returns)
        assert event.importance.stability > 2.0
        assert event.importance.stability < 3.0
        assert event.importance.access_count == 5


class TestSerialization:
    """Test event serialization."""
    
    def test_roundtrip(self):
        event = create_memory_event(
            event_type=EventType.DECISION_MADE,
            content="Decided to use Python",
            context={"tags": ["python", "lang"]},
        )
        
        # Serialize to dict
        d = event.to_dict()
        
        # Deserialize back
        restored = MemoryEvent.from_dict(d)
        
        assert restored.id == event.id
        assert restored.content == event.content
        assert restored.importance.base_score == event.importance.base_score


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
