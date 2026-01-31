#!/usr/bin/env python3
"""
Pattern-Prediction Memory System

Stores token patterns and their predicted outcomes.
Designed to attach to LLM agents (Clawdbot, Claude Code).

File-based, no external services required.
"""

import json
import hashlib
import os
from datetime import datetime
from pathlib import Path
from typing import Optional, List, Dict, Any, Tuple
from dataclasses import dataclass, asdict, field
import re

# ==============================================================================
# CONFIGURATION
# ==============================================================================

MEMORY_ROOT = Path(os.environ.get("MEMORY_ROOT", ".")).expanduser()
PATTERNS_FILE = "patterns.jsonl"
PATTERN_INDEX_FILE = "pattern_index.json"

# ==============================================================================
# DATA STRUCTURES
# ==============================================================================

@dataclass
class Prediction:
    """A predicted outcome for a pattern."""
    outcome: str
    probability: float
    examples: int
    valence: float = 0.0
    
    def to_dict(self) -> dict:
        return asdict(self)
    
    @classmethod
    def from_dict(cls, d: dict) -> "Prediction":
        return cls(**d)


@dataclass 
class Pattern:
    """A learned pattern with predictions."""
    id: str
    signature: str
    trigger_words: List[str]
    meaning: str
    category: str
    predictions: List[Prediction]
    frequency: int = 1
    last_seen: str = ""
    predictive_accuracy: float = 0.5
    created: str = ""
    
    def to_dict(self) -> dict:
        d = asdict(self)
        d["predictions"] = [p.to_dict() if isinstance(p, Prediction) else p for p in self.predictions]
        return d
    
    @classmethod
    def from_dict(cls, d: dict) -> "Pattern":
        d["predictions"] = [Prediction.from_dict(p) if isinstance(p, dict) else p for p in d.get("predictions", [])]
        return cls(**d)


# ==============================================================================
# SIGNATURE GENERATION
# ==============================================================================

STOPWORDS = {
    'the', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been', 'being',
    'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could',
    'should', 'may', 'might', 'must', 'shall', 'can', 'need', 'to', 'of',
    'in', 'for', 'on', 'with', 'at', 'by', 'from', 'as', 'into', 'through',
    'during', 'before', 'after', 'above', 'below', 'between', 'under',
    'again', 'further', 'then', 'once', 'here', 'there', 'when', 'where',
    'why', 'how', 'all', 'each', 'few', 'more', 'most', 'other', 'some',
    'such', 'no', 'nor', 'not', 'only', 'own', 'same', 'so', 'than', 'too',
    'very', 'just', 'and', 'but', 'if', 'or', 'because', 'while', 'i', 'me',
    'my', 'we', 'our', 'you', 'your', 'he', 'him', 'his', 'she', 'her',
    'it', 'its', 'they', 'them', 'their', 'what', 'which', 'who', 'this',
    'that', 'these', 'those', 'am'
}

def extract_key_words(text: str) -> List[str]:
    """Extract key words from text."""
    words = re.findall(r'\b[a-z]+\b', text.lower())
    seen = set()
    key_words = []
    for w in words:
        if w not in STOPWORDS and len(w) > 2 and w not in seen:
            seen.add(w)
            key_words.append(w)
    return key_words[:10]


def compute_signature(key_words: List[str]) -> str:
    """Compute signature hash from key words."""
    sorted_words = sorted(key_words)
    text = " ".join(sorted_words)
    return hashlib.md5(text.encode()).hexdigest()[:16]


# ==============================================================================
# PATTERN STORE
# ==============================================================================

class PatternStore:
    """File-based pattern storage."""
    
    def __init__(self, root: Path = None):
        self.root = Path(root or MEMORY_ROOT)
        self.patterns_file = self.root / PATTERNS_FILE
        self.index_file = self.root / PATTERN_INDEX_FILE
        self._index: Dict[str, str] = {}
        self._patterns: Dict[str, Pattern] = {}
        self._load()
    
    def _load(self):
        if self.patterns_file.exists():
            with open(self.patterns_file, "r") as f:
                for line in f:
                    if line.strip():
                        p = Pattern.from_dict(json.loads(line))
                        self._patterns[p.id] = p
        if self.index_file.exists():
            with open(self.index_file, "r") as f:
                self._index = json.load(f)
        else:
            self._rebuild_index()
    
    def _rebuild_index(self):
        self._index = {p.signature: p.id for p in self._patterns.values()}
        self._save_index()
    
    def _save_index(self):
        self.root.mkdir(parents=True, exist_ok=True)
        with open(self.index_file, "w") as f:
            json.dump(self._index, f)
    
    def _save_patterns(self):
        self.root.mkdir(parents=True, exist_ok=True)
        with open(self.patterns_file, "w") as f:
            for p in self._patterns.values():
                f.write(json.dumps(p.to_dict()) + "\n")
    
    def get_by_signature(self, signature: str) -> Optional[Pattern]:
        pid = self._index.get(signature)
        return self._patterns.get(pid) if pid else None
    
    def get_by_id(self, pattern_id: str) -> Optional[Pattern]:
        return self._patterns.get(pattern_id)
    
    def find_matching(self, text: str, threshold: float = 0.5) -> List[Tuple[Pattern, float]]:
        key_words = set(extract_key_words(text))
        if not key_words:
            return []
        matches = []
        for pattern in self._patterns.values():
            trigger_set = set(pattern.trigger_words)
            if not trigger_set:
                continue
            intersection = len(key_words & trigger_set)
            union = len(key_words | trigger_set)
            score = intersection / union if union > 0 else 0
            if score >= threshold:
                matches.append((pattern, score))
        matches.sort(key=lambda x: x[1], reverse=True)
        return matches
    
    def add_or_update(self, pattern: Pattern) -> Pattern:
        now = datetime.utcnow().isoformat() + "Z"
        existing = self.get_by_signature(pattern.signature)
        if existing:
            existing.frequency += 1
            existing.last_seen = now
            existing_outcomes = {p.outcome: p for p in existing.predictions}
            for pred in pattern.predictions:
                if pred.outcome in existing_outcomes:
                    ep = existing_outcomes[pred.outcome]
                    total = ep.examples + pred.examples
                    ep.probability = (ep.probability * ep.examples + pred.probability * pred.examples) / total
                    ep.examples = total
                else:
                    existing.predictions.append(pred)
            self._patterns[existing.id] = existing
            self._save_patterns()
            return existing
        else:
            if not pattern.id:
                pattern.id = f"pat_{datetime.utcnow().strftime('%Y%m%d%H%M%S')}_{len(self._patterns)}"
            if not pattern.created:
                pattern.created = now
            pattern.last_seen = now
            self._patterns[pattern.id] = pattern
            self._index[pattern.signature] = pattern.id
            self._save_patterns()
            self._save_index()
            return pattern
    
    def all(self) -> List[Pattern]:
        return list(self._patterns.values())
    
    def delete(self, pattern_id: str):
        if pattern_id in self._patterns:
            pattern = self._patterns.pop(pattern_id)
            self._index.pop(pattern.signature, None)
            self._save_patterns()
            self._save_index()


# ==============================================================================
# PATTERN LEARNING & PREDICTION
# ==============================================================================

def learn_pattern(
    trigger_text: str,
    outcome: str,
    category: str = "general",
    meaning: str = None,
    valence: float = 0.0,
    store: PatternStore = None
) -> Pattern:
    """Learn a pattern from observed trigger → outcome."""
    store = store or PatternStore()
    key_words = extract_key_words(trigger_text)
    signature = compute_signature(key_words)
    if not meaning:
        meaning = f"When seeing: {', '.join(key_words[:5])}"
    pattern = Pattern(
        id="",
        signature=signature,
        trigger_words=key_words,
        meaning=meaning,
        category=category,
        predictions=[Prediction(outcome=outcome, probability=1.0, examples=1, valence=valence)]
    )
    return store.add_or_update(pattern)


def predict(text: str, store: PatternStore = None, top_k: int = 3) -> List[Dict[str, Any]]:
    """Get predictions for input text."""
    store = store or PatternStore()
    matches = store.find_matching(text, threshold=0.3)
    predictions = []
    for pattern, match_score in matches[:top_k]:
        if pattern.predictions:
            top_pred = max(pattern.predictions, key=lambda p: p.probability)
            predictions.append({
                "pattern_id": pattern.id,
                "meaning": pattern.meaning,
                "category": pattern.category,
                "match_score": round(match_score, 2),
                "prediction": top_pred.outcome,
                "confidence": round(top_pred.probability, 2),
                "based_on": pattern.frequency,
                "accuracy": round(pattern.predictive_accuracy, 2)
            })
    return predictions


def update_accuracy(pattern_id: str, was_correct: bool, store: PatternStore = None):
    """Update pattern's predictive accuracy."""
    store = store or PatternStore()
    pattern = store.get_by_id(pattern_id)
    if pattern:
        alpha = 0.2
        pattern.predictive_accuracy = (1 - alpha) * pattern.predictive_accuracy + alpha * (1.0 if was_correct else 0.0)
        store.add_or_update(pattern)


# ==============================================================================
# AGENT INTEGRATION
# ==============================================================================

def format_predictions_for_context(predictions: List[Dict], max_chars: int = 500) -> str:
    """Format predictions for LLM context injection."""
    if not predictions:
        return ""
    lines = ["## Pattern Predictions", ""]
    for pred in predictions:
        conf = int(pred["confidence"] * 100)
        lines.append(f"**{pred['meaning']}** (match: {pred['match_score']:.0%})")
        lines.append(f"→ {pred['prediction']} ({conf}% confidence, {pred['accuracy']:.0%} accuracy)")
        lines.append("")
    result = "\n".join(lines)
    return result[:max_chars] + "..." if len(result) > max_chars else result


def before_response(user_message: str, store: PatternStore = None) -> Dict[str, Any]:
    """Call before generating response. Returns predictions to inject."""
    predictions = predict(user_message, store)
    return {
        "predictions": predictions,
        "context_injection": format_predictions_for_context(predictions),
        "has_predictions": len(predictions) > 0
    }


def after_response(
    user_message: str,
    assistant_response: str,
    outcome_positive: bool = None,
    store: PatternStore = None
):
    """Call after generating response. Learns from interaction."""
    if outcome_positive is None:
        pos = ["done", "success", "fixed", "solved", "complete", "thanks", "perfect"]
        neg = ["error", "failed", "issue", "problem", "can't", "wrong"]
        resp = assistant_response.lower()
        pos_count = sum(1 for s in pos if s in resp)
        neg_count = sum(1 for s in neg if s in resp)
        outcome_positive = pos_count > neg_count if pos_count != neg_count else None
    
    outcome = assistant_response.split('.')[0][:100]
    valence = 0.5 if outcome_positive else (-0.5 if outcome_positive is False else 0.0)
    learn_pattern(trigger_text=user_message, outcome=outcome, category="conversation", valence=valence, store=store)


# ==============================================================================
# CLI
# ==============================================================================

def main():
    import sys
    if len(sys.argv) < 2:
        print("Usage: patterns.py <command> [args]")
        print("Commands: predict, learn, list, stats")
        return
    
    cmd = sys.argv[1]
    store = PatternStore()
    
    if cmd == "predict" and len(sys.argv) >= 3:
        preds = predict(" ".join(sys.argv[2:]), store)
        for p in preds:
            print(f"[{p['category']}] {p['meaning']}")
            print(f"  → {p['prediction']} ({p['confidence']:.0%})\n")
        if not preds:
            print("No matching patterns.")
    
    elif cmd == "learn" and len(sys.argv) >= 4:
        pattern = learn_pattern(sys.argv[2], " ".join(sys.argv[3:]), store=store)
        print(f"Learned: {pattern.id}")
    
    elif cmd == "list":
        for p in store.all():
            print(f"[{p.id}] {p.meaning} (freq={p.frequency}, acc={p.predictive_accuracy:.0%})")
    
    elif cmd == "stats":
        patterns = store.all()
        if patterns:
            print(f"Patterns: {len(patterns)}")
            print(f"Avg frequency: {sum(p.frequency for p in patterns)/len(patterns):.1f}")
            print(f"Avg accuracy: {sum(p.predictive_accuracy for p in patterns)/len(patterns):.0%}")


if __name__ == "__main__":
    main()
