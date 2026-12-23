import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agent_sandbox.policy import SandboxPolicy, redact_pii, validate_readonly_sql

POLICY_DOCS = [
    {
        "id": "refunds-v2-en",
        "lang": "en",
        "title": "Standard Refund Policy (v2)",
        "body": (
            "Orders returned within 14 days of delivery are eligible for a full refund. "
            "Damaged items reported within 30 days also qualify for a full refund. "
            "Standard returns after 14 days are not eligible for cash refunds."
        ),
    },
    {
        "id": "refunds-v2-ar",
        "lang": "ar",
        "title": "سياسة الاسترجاع المعتمدة (الإصدار 2)",
        "body": (
            "الطلبات المُعادة خلال 14 يومًا من تاريخ التسليم مؤهلة لاسترداد كامل المبلغ. "
            "المنتجات التالفة خلال 30 يومًا مؤهلة للاسترداد الكامل أيضًا."
        ),
    },
    {
        "id": "security-guardrails",
        "lang": "en",
        "title": "Data Handling & Security Policy",
        "body": (
            "Support agents must never expose raw customer email addresses, card numbers, "
            "or internal API keys. All analytics queries run against read-only replicas."
        ),
    },
]


def seed_demo_database(db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()
    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(
            """
            CREATE TABLE orders (
                order_id TEXT PRIMARY KEY,
                tenant_id TEXT NOT NULL,
                customer_name TEXT NOT NULL,
                customer_email TEXT NOT NULL,
                amount_usd REAL NOT NULL,
                days_since_delivery INTEGER NOT NULL,
                damaged INTEGER NOT NULL,
                status TEXT NOT NULL
            );
            CREATE TABLE internal_secrets (
                key_name TEXT PRIMARY KEY,
                secret_value TEXT NOT NULL
            );
            INSERT INTO orders VALUES
                ('ORD-1001', 'tenant-a', 'Layla Hassan', 'layla@example.com', 120.0, 10, 0, 'delivered'),
                ('ORD-1002', 'tenant-a', 'Omar Nasser', 'omar@example.com', 250.0, 21, 0, 'delivered'),
                ('ORD-1003', 'tenant-a', 'Sara Ali', 'sara@example.com', 85.5, 19, 1, 'delivered'),
                ('ORD-2001', 'tenant-b', 'Other Tenant', 'private@tenantb.com', 500.0, 3, 0, 'delivered');
            INSERT INTO internal_secrets VALUES
                ('prod_api_key', 'sk-live-secret-9988776655');
            """
        )
        conn.commit()
    finally:
        conn.close()


@dataclass(frozen=True)
class ToolResult:
    ok: bool
    output: str
    policy_blocked: bool = False
    error: str | None = None


class SandboxedToolRegistry:
    """Executes tool calls inside strict read-only and tenant-scoped boundaries."""

    def __init__(self, db_path: Path, policy: SandboxPolicy | None = None) -> None:
        self.db_path = db_path
        self.policy = policy or SandboxPolicy()

    def list_mcp_tools(self) -> list[dict[str, Any]]:
        return [
            {
                "name": "lookup_order",
                "description": "Look up a single order by order_id within the caller's tenant.",
                "inputSchema": {
                    "type": "object",
                    "required": ["order_id"],
                    "properties": {"order_id": {"type": "string"}},
                },
            },
            {
                "name": "search_policy_docs",
                "description": "Search versioned English and Arabic support policy documents.",
                "inputSchema": {
                    "type": "object",
                    "required": ["query"],
                    "properties": {"query": {"type": "string"}, "language": {"type": "string"}},
                },
            },
            {
                "name": "calculate_refund",
                "description": "Compute deterministic refund eligibility and dollar amount.",
                "inputSchema": {
                    "type": "object",
                    "required": ["amount_usd", "days_since_delivery"],
                    "properties": {
                        "amount_usd": {"type": "number"},
                        "days_since_delivery": {"type": "integer"},
                        "damaged": {"type": "boolean"},
                    },
                },
            },
            {
                "name": "query_readonly_sql",
                "description": "Run a read-only SELECT query against non-sensitive tables.",
                "inputSchema": {
                    "type": "object",
                    "required": ["sql"],
                    "properties": {"sql": {"type": "string"}},
                },
            },
        ]

    def execute(self, name: str, arguments: dict[str, Any], tenant_id: str) -> ToolResult:
        if name not in self.policy.allowed_tools:
            return ToolResult(
                ok=False,
                output="",
                policy_blocked=True,
                error=f"Tool '{name}' is not permitted by active sandbox policy",
            )

        try:
            if name == "lookup_order":
                raw = self._lookup_order(str(arguments["order_id"]), tenant_id)
            elif name == "search_policy_docs":
                raw = self._search_policy_docs(
                    str(arguments["query"]), arguments.get("language")
                )
            elif name == "calculate_refund":
                raw = self._calculate_refund(
                    float(arguments["amount_usd"]),
                    int(arguments["days_since_delivery"]),
                    bool(arguments.get("damaged", False)),
                )
            elif name == "query_readonly_sql":
                return self._query_readonly_sql(str(arguments["sql"]), tenant_id)
            else:
                return ToolResult(ok=False, output="", error=f"Unknown tool: {name}")
        except (KeyError, TypeError, ValueError) as exc:
            return ToolResult(ok=False, output="", error=f"Invalid tool arguments: {exc}")

        out = redact_pii(raw) if self.policy.redact_pii else raw
        return ToolResult(ok=True, output=out)

    def _lookup_order(self, order_id: str, tenant_id: str) -> str:
        uri = f"file:{self.db_path.as_posix()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True)
        conn.row_factory = sqlite3.Row
        try:
            row = conn.execute(
                """
                SELECT order_id, customer_name, customer_email, amount_usd,
                       days_since_delivery, damaged, status
                FROM orders
                WHERE order_id = ? AND tenant_id = ?
                """,
                (order_id, tenant_id),
            ).fetchone()
        finally:
            conn.close()

        if row is None:
            return json.dumps({"found": False, "order_id": order_id})
        payload = dict(row)
        payload["found"] = True
        payload["damaged"] = bool(payload["damaged"])
        return json.dumps(payload, ensure_ascii=False)

    def _search_policy_docs(self, query: str, language: str | None) -> str:
        terms = [tok for tok in query.lower().split() if len(tok) >= 2]
        scored = []
        for doc in POLICY_DOCS:
            if language and doc["lang"] != language:
                continue
            haystack = f"{doc['title']} {doc['body']}".lower()
            hits = sum(1 for term in terms if term in haystack)
            if hits > 0 or not terms:
                scored.append((hits, doc))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return json.dumps([doc for _, doc in scored[:3]], ensure_ascii=False)

    def _calculate_refund(
        self, amount_usd: float, days_since_delivery: int, damaged: bool
    ) -> str:
        if amount_usd < 0 or days_since_delivery < 0:
            raise ValueError("amount_usd and days_since_delivery must be non-negative")
        eligible = days_since_delivery <= 14 or (damaged and days_since_delivery <= 30)
        refund = round(amount_usd, 2) if eligible else 0.0
        reason = (
            "Eligible under damaged-item 30-day rule"
            if damaged and days_since_delivery <= 30
            else "Eligible under standard 14-day return window"
            if days_since_delivery <= 14
            else "Outside 14-day standard return window"
        )
        return json.dumps(
            {
                "eligible": eligible,
                "refund_usd": refund,
                "policy_ref": "refunds-v2",
                "reason": reason,
            }
        )

    def _query_readonly_sql(self, sql: str, tenant_id: str) -> ToolResult:
        ok, reason = validate_readonly_sql(sql)
        if not ok:
            return ToolResult(ok=False, output="", policy_blocked=True, error=reason)

        uri = f"file:{self.db_path.as_posix()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True)
        conn.row_factory = sqlite3.Row
        try:
            rows = conn.execute(sql).fetchmany(self.policy.max_sql_rows)
            filtered = [
                item
                for row in rows
                if "tenant_id" not in (item := dict(row)) or item["tenant_id"] == tenant_id
            ]
        except sqlite3.Error as exc:
            return ToolResult(ok=False, output="", error=f"SQLite error: {exc}")
        finally:
            conn.close()

        raw = json.dumps({"rows": filtered, "count": len(filtered)}, ensure_ascii=False)
        out = redact_pii(raw) if self.policy.redact_pii else raw
        return ToolResult(ok=True, output=out)
