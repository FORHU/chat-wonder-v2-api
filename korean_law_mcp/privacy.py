"""Scrub personal identifiers before sending tool arguments to Korean Law MCP."""
import re

_IDENTIFIER = re.compile(
    r"[\w.+%-]+@[\w.-]+\.[A-Za-z]{2,}"
    r"|(?<!\d)\d{6}[\s-]?[1-8]\d{6}(?!\d)"
    r"|(?<!\d)(?:\+82[\s.-]?(?:\(0\)[\s.-]?)?|0)(?:2|[1-9]\d)[\s.-]?\d{3,4}[\s.-]?\d{4}(?!\d)"
    r"|(?<!\d)\+\d{1,3}[\s.-]?(?:\(\d{2,4}\)|\d{2,4})[\s.-]?\d{3,4}[\s.-]?\d{4}(?!\d)"
)


def scrub_arguments(value):
    if isinstance(value, str):
        return _IDENTIFIER.sub("[redacted]", value)
    if isinstance(value, dict):
        return {scrub_arguments(k): scrub_arguments(v) for k, v in value.items()}
    if isinstance(value, list):
        return [scrub_arguments(v) for v in value]
    if isinstance(value, int) and _IDENTIFIER.fullmatch(str(value)):
        return "[redacted]"
    return value
