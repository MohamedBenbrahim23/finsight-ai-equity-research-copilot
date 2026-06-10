"""
agent.py
--------
Core agent loop. Drives the OpenAI tool-calling conversation:

  1. Send the system + user prompt to the model with the available tools.
  2. If the model asks to call tools, run them and feed the results back.
  3. Repeat until the model stops calling tools and returns the final report.

The tool ORDER is decided by the model, not hardcoded here. The system prompt
(see prompts.py) is what requires all four tools to be used before the report.

Two public entry points:
  * run_research(ticker)  -> ResearchResult (markdown report + raw tool data).
                             Used by the Streamlit web app for structured output.
  * run_agent(ticker)     -> str (just the markdown report).
                             Backward-compatible wrapper used by the CLI.
"""

import json
import logging
import os
from dataclasses import dataclass, field
from datetime import datetime

from openai import OpenAI

from prompts import SYSTEM_PROMPT, build_user_prompt
from tools import TOOL_REGISTRY, TOOL_SCHEMAS

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "gpt-4.1-mini"
MAX_TOOL_ROUNDS = 8  # safety cap so the loop can never run forever


class AgentError(Exception):
    """Raised for unrecoverable setup or API problems (shown to the user)."""


@dataclass
class ResearchResult:
    """Everything one research run produces.

    Attributes:
        ticker:    the upper-cased ticker that was researched.
        report:    the final markdown research brief (used by CLI + web).
        model:     the OpenAI model that was used.
        tool_data: raw results keyed by tool name, e.g. {"get_stock_price": {...}}.
                   The web app uses these for reliable metric/news/sentiment cards.
        generated_at: local timestamp string for when the result was produced.
    """

    ticker: str
    report: str
    model: str
    tool_data: dict = field(default_factory=dict)
    generated_at: str = field(
        default_factory=lambda: datetime.now().strftime("%Y-%m-%d %H:%M")
    )


def _get_client():
    """Create the OpenAI client, failing clearly if the key is missing."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise AgentError("OPENAI_API_KEY is not set. Add it to your .env file.")
    return OpenAI(api_key=api_key)


def _run_tool(name, arguments):
    """Execute one tool call by name with already-parsed arguments."""
    func = TOOL_REGISTRY.get(name)
    if func is None:
        return {"error": f"Unknown tool '{name}'."}
    try:
        return func(**arguments)
    except TypeError as exc:
        # Model supplied invalid / missing arguments for the function.
        return {"error": f"Invalid arguments for {name}: {exc}"}
    except Exception as exc:
        logger.warning("Tool %s crashed: %s", name, exc)
        return {"error": f"Tool {name} failed: {exc}"}


def _assistant_turn_to_message(message):
    """Convert an SDK assistant message (with tool calls) back into a dict."""
    return {
        "role": "assistant",
        "content": message.content,
        "tool_calls": [
            {
                "id": tc.id,
                "type": "function",
                "function": {
                    "name": tc.function.name,
                    "arguments": tc.function.arguments,
                },
            }
            for tc in message.tool_calls
        ],
    }


def run_research(ticker, model=None):
    """Run the full agent loop and return a ResearchResult."""
    client = _get_client()
    model = model or os.getenv("OPENAI_MODEL") or DEFAULT_MODEL

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_prompt(ticker)},
    ]
    tool_data = {}  # latest successful result per tool name

    for round_num in range(MAX_TOOL_ROUNDS):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                tools=TOOL_SCHEMAS,
                tool_choice="auto",
            )
        except Exception as exc:
            raise AgentError(f"OpenAI API request failed: {exc}") from exc

        message = response.choices[0].message

        # No tool calls -> the model has produced the final report.
        if not message.tool_calls:
            content = message.content or "No report was generated."
            return ResearchResult(ticker.upper(), content, model, tool_data)

        # Record the assistant turn (it contains the tool-call requests)...
        messages.append(_assistant_turn_to_message(message))

        # ...then run each requested tool and feed the result back.
        for tool_call in message.tool_calls:
            name = tool_call.function.name
            try:
                arguments = json.loads(tool_call.function.arguments or "{}")
                result = _run_tool(name, arguments)
            except json.JSONDecodeError:
                result = {"error": f"Could not parse arguments for {name}."}

            # Keep the data around for the web dashboard. Prefer a successful
            # result over a later errored one for the same tool.
            if name not in tool_data or "error" not in result:
                tool_data[name] = result

            logger.debug("Round %d: called %s -> %s", round_num + 1, name, result)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": json.dumps(result, default=str),
                }
            )

    # Safety net: we hit the round cap. Ask once more, without tools, so the
    # model is forced to summarize whatever data it already has.
    try:
        response = client.chat.completions.create(model=model, messages=messages)
        content = response.choices[0].message.content or "No report was generated."
        return ResearchResult(ticker.upper(), content, model, tool_data)
    except Exception as exc:
        raise AgentError(f"OpenAI API request failed: {exc}") from exc


def run_agent(ticker, model=None):
    """Backward-compatible entry point: return just the markdown report.

    Used by the CLI (main.py). The web app uses run_research() for the full
    structured result.
    """
    return run_research(ticker, model=model).report
