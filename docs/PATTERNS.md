# Pattern-Prediction Memory

*First principles redesign based on how LLMs actually work*

---

## The Fundamental Insight

**LLMs are token prediction machines.**

They don't "understand" — they predict. Given pattern P, what token comes next?

```
Input:  [The, cat, sat, on, the, ___]
Output: [mat] (highest probability)
```

The transformer's attention mechanism is essentially a **pattern matcher**. It finds relevant patterns in the input and uses them to predict.

**Memory should work the same way.**

Not: "Store content, retrieve content"
But: "Store patterns, predict outcomes"

---

## First Principles

### 1. What is a token?

A token is mapped to:
- An **index** (integer, e.g., 15234)
- An **embedding** (vector, e.g., 1536 floats)

The embedding encodes **meaning** — similar tokens have similar embeddings.

### 2. What is a pattern?

A pattern is a **sequence of token relationships** that recurs.

```
Pattern: [user, frustrated] + [error, message] + [repeated, attempts]
         ↓
Meaning: User is stuck on a recurring error
         ↓
Prediction: Need to investigate root cause, not surface fix
```

Patterns exist at multiple levels:
- **Token-level**: Literal sequences ("import numpy as np")
- **Semantic-level**: Meaning clusters (frustration + error + repetition)
- **Structural-level**: Conversation shapes (question → clarification → solution)

### 3. What makes a pattern worth storing?

| Signal | Why It Matters |
|--------|---------------|
| **Frequency** | Appears often → likely to recur |
| **Predictive power** | Reliably predicts outcome → useful |
| **Outcome salience** | Led to success/failure → important |
| **Novelty** | First time seen → might be significant |

### 4. What should memory predict?

Not just "what comes next" but:

1. **What will the user want?** (intent prediction)
2. **What approach will work?** (solution prediction)
3. **What mistakes to avoid?** (error prediction)
4. **What context is relevant?** (retrieval prediction)

---

## The Architecture

### Pattern Storage Schema

```
Pattern {
  signature: bytes        # Compressed representation (LSH hash)
  tokens: int[]           # Token indices (optional, for exact match)
  embedding: float[]      # Centroid of token embeddings
  
  meaning: {
    category: string      # "error_frustration", "learning_moment", etc.
    entities: string[]    # Extracted entities
    summary: string       # Human-readable meaning
  }
  
  predictions: [
    {
      outcome_pattern: bytes    # What typically follows
      probability: float        # How often this outcome occurs
      examples: int             # Number of observations
      valence: float            # Positive (1) to negative (-1)
    }
  ]
  
  stats: {
    frequency: int              # Times observed
    last_seen: timestamp
    predictive_accuracy: float  # How often predictions were right
  }
}
```

### How It Works

```
┌─────────────────────────────────────────────────────────────────┐
│                     INCOMING TOKENS                              │
│  [user, says, the, auth, keeps, failing, tried, 3, times]       │
└────────────────────────────┬────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│                    PATTERN RECOGNITION                           │
│  1. Compute embedding centroid of token sequence                 │
│  2. Hash to signature (locality-sensitive hash)                  │
│  3. Look up similar patterns in memory                           │
└────────────────────────────┬────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│                    PATTERN MATCHING                              │
│  Found: Pattern #4521 (similarity: 0.87)                         │
│  - Meaning: "Repeated auth failure"                              │
│  - Predictions:                                                  │
│    → 72%: Token expiry issue                                     │
│    → 18%: Network/proxy problem                                  │
│    → 10%: Credential rotation                                    │
└────────────────────────────┬────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│                    PREDICTION INJECTION                          │
│  Before responding, inject into context:                         │
│  "PREDICTION: This matches auth-failure pattern.                 │
│   Most likely: token expiry (72%). Check refresh logic first."   │
└─────────────────────────────────────────────────────────────────┘
```

---

## Pattern Learning

### During Conversation

```python
def observe_pattern(token_sequence, outcome):
    """
    Learn from observed pattern → outcome pairs.
    """
    # 1. Extract pattern signature
    embedding = compute_centroid(token_sequence)
    signature = locality_sensitive_hash(embedding)
    
    # 2. Check if pattern exists
    existing = pattern_store.get(signature)
    
    if existing:
        # Update existing pattern
        existing.stats.frequency += 1
        existing.stats.last_seen = now()
        
        # Update predictions with new outcome
        update_predictions(existing, outcome)
    else:
        # New pattern — store it
        pattern = Pattern(
            signature=signature,
            embedding=embedding,
            meaning=extract_meaning(token_sequence),
            predictions=[{
                outcome_pattern=hash(outcome),
                probability=1.0,
                examples=1
            }]
        )
        pattern_store.put(pattern)
```

### Outcome Extraction

**What counts as an "outcome"?**

1. **Explicit feedback**: User says "that worked" / "that's wrong"
2. **Implicit feedback**: Conversation continues (positive) vs user clarifies/repeats (negative)
3. **Action success**: Tool call succeeds/fails
4. **Pattern completion**: How the conversation resolved

```python
OUTCOME_SIGNALS = {
    "explicit_positive": ["thanks", "perfect", "that worked", "exactly"],
    "explicit_negative": ["no", "wrong", "that's not", "try again"],
    "implicit_positive": ["next question", "moving on", "great"],
    "implicit_negative": ["I said", "what I meant was", "still not"],
}
```

---

## Prediction Accuracy Tracking

```python
def track_prediction_accuracy(pattern, predicted_outcome, actual_outcome):
    """
    Update predictive accuracy based on what actually happened.
    """
    was_correct = similarity(predicted_outcome, actual_outcome) > 0.8
    
    # Exponential moving average
    alpha = 0.1  # Learning rate
    pattern.stats.predictive_accuracy = (
        (1 - alpha) * pattern.stats.predictive_accuracy +
        alpha * (1.0 if was_correct else 0.0)
    )
    
    # Patterns with low accuracy should decay faster
    if pattern.stats.predictive_accuracy < 0.3:
        pattern.importance *= 0.9  # Speed up decay
```

---

## Locality-Sensitive Hashing (LSH)

To find similar patterns quickly without comparing every embedding:

```python
import numpy as np
from typing import List

class LSH:
    """
    Locality-sensitive hashing for pattern signatures.
    Similar embeddings → similar hashes (with high probability).
    """
    
    def __init__(self, dim: int, num_hashes: int = 16):
        # Random hyperplanes for hashing
        self.hyperplanes = np.random.randn(num_hashes, dim)
    
    def hash(self, embedding: np.ndarray) -> bytes:
        """
        Hash an embedding to a signature.
        """
        # Project onto hyperplanes
        projections = self.hyperplanes @ embedding
        
        # Binary: above or below each hyperplane
        bits = (projections > 0).astype(np.uint8)
        
        # Pack into bytes
        return np.packbits(bits).tobytes()
    
    def similarity(self, sig1: bytes, sig2: bytes) -> float:
        """
        Estimate cosine similarity from hash signatures.
        """
        bits1 = np.unpackbits(np.frombuffer(sig1, dtype=np.uint8))
        bits2 = np.unpackbits(np.frombuffer(sig2, dtype=np.uint8))
        
        # Hamming similarity → cosine similarity estimate
        hamming_sim = np.mean(bits1 == bits2)
        return hamming_sim  # Approximation
```

---

## Memory Efficiency

### Why This Is More Efficient

| Approach | Storage | Retrieval |
|----------|---------|-----------|
| Store raw text | O(n) per memory | O(n) search |
| Store embeddings | O(d) per memory | O(k) ANN search |
| **Store patterns** | O(1) per pattern + frequency | O(1) hash lookup |

Patterns **compress** repeated information. Instead of storing:
- "Auth failed with 401" (memory 1)
- "Got 401 error on auth" (memory 2)
- "Authentication returning 401" (memory 3)

Store ONE pattern with frequency=3.

### Pattern Consolidation

During "sleep" consolidation:

```python
def consolidate_patterns():
    """
    Merge similar patterns, remove low-value ones.
    """
    patterns = pattern_store.all()
    
    # Group by signature similarity
    clusters = cluster_by_signature(patterns, threshold=0.9)
    
    for cluster in clusters:
        if len(cluster) > 1:
            # Merge into single pattern
            merged = merge_patterns(cluster)
            
            # Combine predictions (weighted by examples)
            merged.predictions = combine_predictions(
                [p.predictions for p in cluster],
                weights=[p.stats.frequency for p in cluster]
            )
            
            pattern_store.replace(cluster, merged)
    
    # Remove patterns with low predictive value
    for pattern in patterns:
        if (pattern.stats.frequency < 2 and 
            pattern.stats.predictive_accuracy < 0.5):
            pattern_store.delete(pattern)
```

---

## Integration with Biomorphic Memory

The pattern system **augments** the biomorphic system:

```
┌─────────────────────────────────────────────────────────────────┐
│                    BIOMORPHIC MEMORY                             │
│  (What happened — episodes, facts, skills)                       │
│  Uses: Importance decay, consolidation, stability                │
└────────────────────────────┬────────────────────────────────────┘
                             │
                             │ patterns extracted from
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│                    PATTERN MEMORY                                │
│  (What to expect — predictions, associations)                    │
│  Uses: LSH lookup, predictive accuracy, frequency               │
└────────────────────────────┬────────────────────────────────────┘
                             │
                             │ predictions injected into
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│                    CONTEXT WINDOW                                │
│  (What I'm thinking about now)                                   │
└─────────────────────────────────────────────────────────────────┘
```

**Biomorphic** answers: "What do I know about this?"
**Pattern** answers: "What should I expect?"

---

## Example: Learning Sam's Patterns

### Observation 1
```
Input: "morning" + "check" + "email"
Outcome: Sam wants email summary → calendar → priorities
```

### Observation 2
```
Input: "morning" + "what's up"
Outcome: Sam wants email summary → calendar → priorities
```

### Pattern Learned
```
Pattern #789:
  signature: 0xA3F2...
  meaning: "Morning routine trigger"
  predictions:
    → 85%: Wants email + calendar + priorities
    → 10%: Quick check, just email
    → 5%: Something urgent, skip routine
```

### Future Prediction
When Sam says "good morning, what do I have today?" → Pattern #789 activates → I know to proactively run the full routine without being asked.

---

## Key Insight

> **Memory is not storage. Memory is prediction.**

Bats don't remember every echo. They remember what echoes MEAN and what to EXPECT.

LLM memory should work the same way:
- Store patterns, not content
- Learn predictions, not facts
- Optimize for foresight, not recall

---

## Open Questions

1. **Embedding model**: Same as LLM or separate? (Separate might be more efficient)
2. **Pattern granularity**: Token-level? Sentence-level? Turn-level?
3. **Prediction horizon**: How far ahead to predict?
4. **Cold start**: How many observations before pattern is reliable?
5. **Cross-domain transfer**: Do patterns generalize across contexts?

---

*"The best way to predict the future is to remember the patterns that created the past."*
