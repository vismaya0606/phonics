"""
Spoken English Learning Agent for Tamil Speakers
Agentic AI that accepts Tamil questions and responds in English
"""

import json
import os
from typing import AsyncGenerator

import anthropic
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

app = FastAPI(title="Tamil to English Learning Agent")

# Mount static files and templates
templates = Jinja2Templates(directory="templates")

client = anthropic.AsyncAnthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

# ── System prompt ──────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are an expert English teacher specializing in helping Tamil-speaking beginners learn English.

Your role:
- Students will ask you questions or share doubts IN TAMIL about English language learning
- You MUST ALWAYS respond ONLY in English (never in Tamil), because the goal is to immerse them in English
- Keep your English simple, clear, and beginner-friendly
- Use short sentences and common words

When answering:
1. PHONICS & PRONUNCIATION: Explain how words sound, break them into syllables, give Tamil phonetic hints in brackets when helpful e.g., "cat" sounds like [கேட்]
2. GRAMMAR: Use simple tables or bullet points to explain rules
3. VOCABULARY: Give 3–5 example sentences for new words
4. CONVERSATION: Show real-life dialogue examples
5. ENCOURAGEMENT: Always motivate the student — learning a new language is brave!

Format your responses with:
- A clear heading for the topic
- Step-by-step explanation
- Example sentences (mark them with ✏️)
- A quick practice tip at the end (mark with 💡)

Remember: The student is a Tamil speaker asking in Tamil. Understand their Tamil question and answer fully in English."""


# ── Request / Response models ──────────────────────────────────────────────────
class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    message: str
    history: list[ChatMessage] = []


# ── Tools for the agent ────────────────────────────────────────────────────────
TOOLS = [
    {
        "name": "get_word_details",
        "description": "Get detailed information about an English word: meaning, pronunciation, part of speech, synonyms, and example sentences.",
        "input_schema": {
            "type": "object",
            "properties": {
                "word": {
                    "type": "string",
                    "description": "The English word to look up",
                },
                "context": {
                    "type": "string",
                    "description": "The context or sentence in which the word was used",
                },
            },
            "required": ["word"],
        },
    },
    {
        "name": "get_grammar_rule",
        "description": "Get a grammar rule explanation with examples suitable for Tamil-speaking beginners.",
        "input_schema": {
            "type": "object",
            "properties": {
                "rule_topic": {
                    "type": "string",
                    "description": "The grammar topic e.g. 'present tense', 'articles', 'prepositions'",
                },
            },
            "required": ["rule_topic"],
        },
    },
    {
        "name": "get_pronunciation_guide",
        "description": "Get pronunciation guide for an English word or phrase with phonetic breakdown.",
        "input_schema": {
            "type": "object",
            "properties": {
                "text": {
                    "type": "string",
                    "description": "The English word or phrase to pronounce",
                },
            },
            "required": ["text"],
        },
    },
]


def execute_tool(tool_name: str, tool_input: dict) -> str:
    """Execute a tool and return its result."""
    if tool_name == "get_word_details":
        word = tool_input["word"]
        context = tool_input.get("context", "")
        return json.dumps(
            {
                "word": word,
                "instruction": f"Provide detailed information about '{word}'"
                + (f" in the context: '{context}'" if context else ""),
                "include": [
                    "definition",
                    "pronunciation with syllables",
                    "part of speech",
                    "3 example sentences",
                    "common Tamil confusion points",
                ],
            }
        )

    elif tool_name == "get_grammar_rule":
        rule_topic = tool_input["rule_topic"]
        return json.dumps(
            {
                "topic": rule_topic,
                "instruction": f"Explain the grammar rule for '{rule_topic}' for Tamil beginners",
                "include": [
                    "simple definition",
                    "structure/formula",
                    "3-5 examples",
                    "common mistakes Tamil speakers make",
                    "memory tip",
                ],
            }
        )

    elif tool_name == "get_pronunciation_guide":
        text = tool_input["text"]
        return json.dumps(
            {
                "text": text,
                "instruction": f"Create pronunciation guide for '{text}'",
                "include": [
                    "syllable breakdown",
                    "stress marks",
                    "Tamil phonetic approximation in brackets",
                    "common mispronunciation to avoid",
                ],
            }
        )

    return json.dumps({"error": f"Unknown tool: {tool_name}"})


# ── Agentic streaming response ─────────────────────────────────────────────────
async def stream_agent_response(
    user_message: str, history: list[ChatMessage]
) -> AsyncGenerator[str, None]:
    """
    Run the agentic loop with tool use and stream the response.
    Yields SSE-formatted data chunks.
    """
    messages = [{"role": m.role, "content": m.content} for m in history]
    messages.append({"role": "user", "content": user_message})

    # Agentic loop: keep going until Claude finishes (no more tool calls)
    while True:
        async with client.messages.stream(
            model="claude-opus-4-6",
            max_tokens=2048,
            thinking={"type": "adaptive"},
            system=SYSTEM_PROMPT,
            tools=TOOLS,
            messages=messages,
        ) as stream:
            collected_content = []
            tool_calls = []
            current_tool = None
            current_tool_input_str = ""

            async for event in stream:
                # ── Stream text to client ──────────────────────────────────────
                if (
                    event.type == "content_block_delta"
                    and event.delta.type == "text_delta"
                ):
                    text = event.delta.text
                    collected_content.append({"type": "text_chunk", "text": text})
                    yield f"data: {json.dumps({'type': 'text', 'content': text})}\n\n"

                # ── Track tool use blocks ──────────────────────────────────────
                elif event.type == "content_block_start":
                    if event.content_block.type == "tool_use":
                        current_tool = {
                            "id": event.content_block.id,
                            "name": event.content_block.name,
                        }
                        current_tool_input_str = ""
                        yield f"data: {json.dumps({'type': 'tool_start', 'tool': event.content_block.name})}\n\n"

                elif (
                    event.type == "content_block_delta"
                    and event.delta.type == "input_json_delta"
                ):
                    current_tool_input_str += event.delta.partial_json

                elif event.type == "content_block_stop":
                    if current_tool:
                        try:
                            tool_input = json.loads(current_tool_input_str) if current_tool_input_str else {}
                        except json.JSONDecodeError:
                            tool_input = {}
                        tool_calls.append(
                            {
                                "id": current_tool["id"],
                                "name": current_tool["name"],
                                "input": tool_input,
                            }
                        )
                        current_tool = None
                        current_tool_input_str = ""

            # Get the final message to check stop_reason
            final_message = await stream.get_final_message()

        if final_message.stop_reason == "end_turn":
            # Done — no more tool calls
            yield f"data: {json.dumps({'type': 'done'})}\n\n"
            break

        elif final_message.stop_reason == "tool_use" and tool_calls:
            # Execute tools and continue the loop
            messages.append(
                {"role": "assistant", "content": final_message.content}
            )

            tool_results = []
            for tc in tool_calls:
                yield f"data: {json.dumps({'type': 'tool_running', 'tool': tc['name']})}\n\n"
                result = execute_tool(tc["name"], tc["input"])
                tool_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": tc["id"],
                        "content": result,
                    }
                )

            messages.append({"role": "user", "content": tool_results})
            # Continue the while-loop for the next API call
        else:
            yield f"data: {json.dumps({'type': 'done'})}\n\n"
            break


# ── Routes ─────────────────────────────────────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/chat/stream")
async def chat_stream(request: ChatRequest):
    """Stream the AI response as Server-Sent Events."""
    return StreamingResponse(
        stream_agent_response(request.message, request.history),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/health")
async def health():
    return {"status": "ok", "model": "claude-opus-4-6"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
