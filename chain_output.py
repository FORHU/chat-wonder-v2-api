"""Output contracts shared by the Chat Completions and Responses reasoning loops."""


JSON_OBJECT_PERSONAS = frozenset({"client_conversation", "intake_file"})


def output_format_args(persona, *, responses=False):
    # The task decides the fields (reply, extraction, source review, etc.).
    if persona not in JSON_OBJECT_PERSONAS:
        return {}
    if responses:
        return {"text": {"format": {"type": "json_object"}}}
    return {"response_format": {"type": "json_object"}}


def tool_limit_instruction(persona):
    if persona in JSON_OBJECT_PERSONAS:
        return "Use the research already gathered. Return the requested JSON object now."
    return (
        "[Constraints]\nYou have reached the maximum number of tool calls "
        "for this turn. Do NOT call any more tools, and do NOT narrate this "
        "limit anywhere in your prose answer. Write the best answer possible "
        "from the information already gathered above. If any document, "
        "authority, or issue could not be reviewed in time, list it under a "
        "final \"## Not Yet Reviewed\" section (that heading written in the "
        "language of your answer, e.g. \"## 아직 검토하지 못한 사항\" in a Korean "
        "answer) as a plain bullet list — do not "
        "mention tool calls, turn limits, or this constraint anywhere else in "
        "the answer."
    )
