# Integration Guide

Attach biomorphic memory to Clawdbot or Claude Code.

## Install

```bash
pip install git+https://github.com/ElipseTechnology/biomorphic-memory.git
```

## Clawdbot

Add to `AGENTS.md`:

```markdown
## Pattern Memory

Before responding, check for patterns:
- Run `predict(user_message)` to get predictions
- Consider predictions when responding

After responding, learn:
- If problem solved → positive pattern
- If error learned → negative pattern

Patterns stored in: `patterns.jsonl`
```

### Code Integration

```python
from biomorphic_memory import before_response, after_response

# Before response
pre = before_response(user_message)
if pre["has_predictions"]:
    context += pre["context_injection"]

# After response  
after_response(user_message, response, outcome_positive=True)
```

## Claude Code

Add to `CLAUDE.md`:

```markdown
## Pattern Memory

Learn patterns:
python -m biomorphic_memory.patterns learn "trigger" "outcome"

Get predictions:
python -m biomorphic_memory.patterns predict "user message"

List patterns:
python -m biomorphic_memory.patterns list
```

## Files

- `patterns.jsonl` - Learned patterns (one per line)
- `pattern_index.json` - Signature → ID lookup

## How It Works

1. Extract key words from text
2. Compute signature hash
3. Match against stored patterns (Jaccard similarity)
4. Return predictions with confidence scores
5. Track accuracy over time
