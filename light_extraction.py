# -*- coding: utf-8 -*-
"""Light extraction mode for ilovelawyer-api's JSON panes (Legal Terminal plan, change 9).

A pane such as witness extraction or the reconstruction's scenes sends the case text in its own
prompt and asks for a tagged JSON block back. On the legal personas that turn used to run the
full research agent: about 19k tokens of persona prompt and tool schemas on every model call, a
tool loop, and a "most verbose and detailed response possible" line. With
ChatRequest.light_extraction set, the turn is one model call instead: a short system prompt, the
case documents block, the caller's prompt, no tools and an output cap.

Only the caller decides: ilovelawyer-api sets it on the panes that read nothing but their own
prompt. A legal question, and every pane that needs research or fetches documents, keeps the
full agent.
"""

LEGAL_PERSONAS = ("legal", "legal_uk", "legal_kr")

# Room for a large bundle's list (hundreds of rows) plus a reasoning model's own thinking, which
# counts against the same limit. A runaway reply stops here instead of running on.
MAX_OUTPUT_TOKENS = 32000

SYSTEM_PROMPT = (
    "You extract structured information from a legal case's documents for a lawyer's case "
    "analysis software. The user's message says exactly what to extract and the output format.\n"
    "- Follow that output format exactly: the tagged blocks it names, valid JSON inside them, "
    "and nothing else. No markdown fences, no headings, no [Sources] block, no commentary.\n"
    "- Use only the text you are given. Do not invent parties, dates, amounts or quotes. Copy a "
    "quote word for word, or leave it out.\n"
    "- Where the output format asks for a document id (docId, documentId and the like), copy "
    "the id exactly as the message gives it: the software checks every reference against it. "
    "In text meant for the lawyer, refer to documents by name.\n"
    "- If the text has nothing to extract, return the block with an empty list."
)


def applies(request, persona: str) -> bool:
    return bool(getattr(request, "light_extraction", False)) and persona in LEGAL_PERSONAS


def language_line(language) -> str:
    language = (language or "").strip()
    return f"\n\nWrite every text value in the `{language}`-locale language unless the user's message says otherwise." if language else ""


def messages(system_prompt: str, query: str) -> list:
    return [{"role": "system", "content": system_prompt}, {"role": "user", "content": query}]


def completion_args(model: str, msgs: list, reasoning_effort) -> dict:
    """Chat Completions kwargs for the one call: no tools, an output cap. A real reasoning effort
    is kept (with no tools attached, Chat Completions takes it); the "none" sentinel is not sent."""
    args = {"model": model, "messages": msgs, "max_completion_tokens": MAX_OUTPUT_TOKENS}
    if reasoning_effort and reasoning_effort != "none":
        args["reasoning_effort"] = reasoning_effort
    return args


def reply_text(completion) -> str:
    try:
        return (completion.choices[0].message.content or "").strip()
    except (AttributeError, IndexError, TypeError):
        return ""
