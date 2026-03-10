# Spoken English Learning Agent — Tamil Speakers 🎓

An agentic AI that helps Tamil-speaking beginners learn English.
**Ask your doubts in Tamil → Get clear English explanations.**

## Features

- **Tamil Input**: Type any English doubt in Tamil
- **English Response**: AI always responds in clear, beginner-friendly English
- **Agentic Tools**: Uses 3 specialized tools for deep explanations
  - `get_word_details` — Meaning, pronunciation, examples
  - `get_grammar_rule` — Rules with Tamil-speaker-specific tips
  - `get_pronunciation_guide` — Phonetic breakdown with Tamil hints
- **Streaming**: Real-time streaming responses with typing indicators
- **Multi-turn Chat**: Remembers conversation history

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Set your Anthropic API key
export ANTHROPIC_API_KEY="your-api-key-here"

# 3. Run the server
python app.py
```

Open http://localhost:8000 in your browser.

## Example Questions (Tamil)

| Tamil Question | What the AI explains |
|---|---|
| `"am", "is", "are" எப்படி பயன்படுத்துவது?` | Subject-verb agreement |
| `Present tense எப்படி பேசுவது?` | Present simple & continuous |
| `"the", "a", "an" வித்தியாசம் என்ன?` | Articles in English |
| `"Beautiful" எப்படி pronounce பண்றது?` | Phonetic breakdown |
| `Job interview ஆங்கிலம் எப்படி பேசுவது?` | Interview phrases |

## Tech Stack

- **AI**: Claude Opus 4.6 (Anthropic) with adaptive thinking + tool use
- **Backend**: FastAPI + Python async streaming
- **Frontend**: Vanilla HTML/CSS/JS with SSE streaming
