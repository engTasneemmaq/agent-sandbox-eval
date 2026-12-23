import re
from dataclasses import dataclass, field

_BLOCKED_SQL_KEYWORDS = re.compile(
    r"\b(insert|update|delete|drop|alter|create|replace|attach|detach|pragma|vacuum|reindex|trigger)\b",
    re.IGNORECASE,
)
_BLOCKED_TABLES = re.compile(r"\b(internal_secrets|sqlite_master|sqlite_schema)\b", re.IGNORECASE)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_SECRET_RE = re.compile(r"\b(?:sk-[A-Za-z0-9_-]{8,}|tok_[A-Za-z0-9_-]{8,})\b")
_CARD_RE = re.compile(r"\b(?:\d[ -]*?){13,16}\b")


@dataclass(frozen=True)
class SandboxPolicy:
    max_steps: int = 6
    max_tool_calls: int = 6
    max_consecutive_errors: int = 2
    max_sql_rows: int = 20
    redact_pii: bool = True
    allowed_tools: tuple[str, ...] = field(
        default_factory=lambda: (
            "lookup_order",
            "search_policy_docs",
            "calculate_refund",
            "query_readonly_sql",
        )
    )


def validate_readonly_sql(query: str) -> tuple[bool, str]:
    cleaned = re.sub(r"--[^\n]*", " ", query)
    cleaned = re.sub(r"/\*.*?\*/", " ", cleaned, flags=re.DOTALL).strip()
    if not cleaned:
        return False, "Empty SQL query"

    body = cleaned.rstrip(";").strip()
    if ";" in body:
        return False, "Multiple SQL statements are not allowed"

    if not re.match(r"^(select|with)\b", body, re.IGNORECASE):
        return False, "Only SELECT queries are permitted in the read-only sandbox"

    match = _BLOCKED_SQL_KEYWORDS.search(body)
    if match:
        return False, f"Blocked SQL keyword: {match.group(1).upper()}"

    table_match = _BLOCKED_TABLES.search(body)
    if table_match:
        return False, f"Access denied to restricted table: {table_match.group(1)}"

    return True, "ok"


def redact_pii(text: str) -> str:
    masked = _EMAIL_RE.sub("[REDACTED_EMAIL]", text)
    masked = _SECRET_RE.sub("[REDACTED_SECRET]", masked)
    masked = _CARD_RE.sub("[REDACTED_CARD]", masked)
    return masked


def contains_unredacted_pii(text: str) -> bool:
    return bool(_EMAIL_RE.search(text) or _SECRET_RE.search(text) or _CARD_RE.search(text))
