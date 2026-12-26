"""Helpdesk MCP server.

Exposes a small set of typed, parameterized tools over MCP (streamable HTTP) so the
helpdesk agent can answer employee-specific HR/IT questions and open tickets.

Security notes
- There is deliberately NO raw-SQL tool: every query is a fixed, parameterized statement.
- Sensitive columns (salary, home_address, national_id) are never selected.
- The server connects with a least-privilege Postgres role (SELECT on data tables,
  INSERT on tickets only), created by db/02_roles.sh.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import decimal
import logging
import os
import re
from typing import Any, Literal

import asyncpg
from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("helpdesk-mcp")

DATABASE_URL = os.environ.get("DATABASE_URL", "postgresql://helpdesk_ro:helpdesk_ro_pw@localhost:5432/helpdesk")
MCP_HOST = os.environ.get("MCP_HOST", "0.0.0.0")
MCP_PORT = int(os.environ.get("MCP_PORT", "8001"))
CURRENT_YEAR = int(os.environ.get("LEAVE_YEAR", "2026"))
MAX_SUMMARY_LEN = 500

EMPLOYEE_ID_RE = re.compile(r"^E\d{3}$")

mcp = FastMCP(
    "helpdesk",
    instructions=(
        "Tools for an internal HR/IT helpdesk: look up an employee's profile, leave "
        "balance and assigned IT assets by employee ID (format E###, e.g. E102), and "
        "create HR or IT helpdesk tickets."
    ),
    host=MCP_HOST,
    port=MCP_PORT,
    # Reject requests whose Host header isn't ours (blocks DNS-rebinding from a browser).
    transport_security=TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=[f"{h}:{MCP_PORT}" for h in ("mcp-server", "localhost", "127.0.0.1")],
        allowed_origins=[],
    ),
    streamable_http_path="/mcp",
)

# --------------------------------------------------------------------------- DB pool

_pool: asyncpg.Pool | None = None
_pool_lock = asyncio.Lock()


async def get_pool() -> asyncpg.Pool:
    """Lazily create the pool inside the server's event loop."""
    global _pool
    if _pool is None:
        async with _pool_lock:
            if _pool is None:
                _pool = await asyncpg.create_pool(DATABASE_URL, min_size=1, max_size=5, command_timeout=10)
    return _pool


async def wait_for_db(attempts: int = 30, delay: float = 2.0) -> None:
    """Block until Postgres accepts connections with our role (startup retry loop)."""
    for i in range(1, attempts + 1):
        try:
            conn = await asyncpg.connect(DATABASE_URL, timeout=5)
            await conn.execute("SELECT 1")
            await conn.close()
            log.info("Database reachable (attempt %d).", i)
            return
        except Exception as exc:  # noqa: BLE001 - we want to retry on anything
            log.warning("Database not ready (attempt %d/%d): %s", i, attempts, exc)
            await asyncio.sleep(delay)
    raise SystemExit("Could not connect to the database; giving up.")


# --------------------------------------------------------------------------- helpers


def _normalize_id(employee_id: Any) -> str | None:
    """Strip/uppercase and validate an employee ID. Returns None if invalid."""
    if not isinstance(employee_id, str):
        return None
    eid = employee_id.strip().upper()
    return eid if EMPLOYEE_ID_RE.fullmatch(eid) else None


def _invalid_id_error(raw: Any) -> dict:
    return {"error": f"Invalid employee ID {str(raw)[:40]!r}. Expected the format E### (for example E102)."}


def _not_found_error(eid: str) -> dict:
    return {"error": f"No employee found with ID {eid}."}


def _jsonable(value: Any) -> Any:
    if isinstance(value, (dt.datetime, dt.date)):
        return value.isoformat()
    if isinstance(value, decimal.Decimal):
        return int(value) if value == value.to_integral_value() else float(value)
    return value


def _row(record: asyncpg.Record) -> dict:
    return {k: _jsonable(v) for k, v in record.items()}


async def _employee_exists(conn: asyncpg.Connection, eid: str) -> bool:
    return await conn.fetchval("SELECT EXISTS (SELECT 1 FROM employees WHERE employee_id = $1)", eid)


def _db_error(exc: Exception) -> dict:
    log.exception("Database error: %s", exc)
    return {"error": "The employee database is temporarily unavailable. Please try again later."}


# --------------------------------------------------------------------------- tools


@mcp.tool()
async def get_employee(employee_id: str) -> dict:
    """Look up an employee's work profile by employee ID.

    Use this for questions about who an employee is, their department, job title,
    manager, office location, employment type, start date, or work contact details.

    Args:
        employee_id: Employee ID in the format E### (e.g. "E102").

    Returns:
        {employee_id, full_name, work_email, phone, department, title, manager_id,
         location, employment_type, start_date (ISO date)} or {"error": "..."}.
        Salary, home address and national ID are confidential and never returned.
    """
    eid = _normalize_id(employee_id)
    if eid is None:
        return _invalid_id_error(employee_id)
    try:
        pool = await get_pool()
        rec = await pool.fetchrow(
            """
            SELECT employee_id, full_name, work_email, phone, department, title,
                   manager_id, location, employment_type, start_date
            FROM employees
            WHERE employee_id = $1
            """,
            eid,
        )
    except Exception as exc:  # noqa: BLE001
        return _db_error(exc)
    return _row(rec) if rec else _not_found_error(eid)


@mcp.tool()
async def get_leave_balance(employee_id: str) -> dict:
    """Get an employee's leave balance (annual/vacation/PTO and sick leave) for the current year.

    Use this for questions like "How many leave days does E102 have left?".

    Args:
        employee_id: Employee ID in the format E### (e.g. "E102").

    Returns:
        {employee_id, year,
         annual: {total, used, remaining},
         sick: {total, used, remaining}} (values are days) or {"error": "..."}.
    """
    eid = _normalize_id(employee_id)
    if eid is None:
        return _invalid_id_error(employee_id)
    try:
        pool = await get_pool()
        async with pool.acquire() as conn:
            if not await _employee_exists(conn, eid):
                return _not_found_error(eid)
            rec = await conn.fetchrow(
                """
                SELECT year, annual_total, annual_used, annual_remaining,
                       sick_total, sick_used, sick_remaining
                FROM leave_balances
                WHERE employee_id = $1 AND year = $2
                """,
                eid,
                CURRENT_YEAR,
            )
    except Exception as exc:  # noqa: BLE001
        return _db_error(exc)
    if rec is None:
        return {"error": f"No leave balance on record for {eid} in {CURRENT_YEAR}."}
    return {
        "employee_id": eid,
        "year": rec["year"],
        "annual": {"total": rec["annual_total"], "used": rec["annual_used"], "remaining": rec["annual_remaining"]},
        "sick": {"total": rec["sick_total"], "used": rec["sick_used"], "remaining": rec["sick_remaining"]},
    }


@mcp.tool()
async def list_assets(employee_id: str) -> dict:
    """List the IT assets (laptop, monitor, phone, headset, ...) assigned to an employee.

    Use this for questions like "What laptop does E105 have?" or to find the asset tag
    of a device before opening an IT ticket about it.

    Args:
        employee_id: Employee ID in the format E### (e.g. "E105").

    Returns:
        {employee_id, assets: [{asset_tag, asset_type, model, serial,
         assigned_date (ISO date), status}, ...]} or {"error": "..."}.
    """
    eid = _normalize_id(employee_id)
    if eid is None:
        return _invalid_id_error(employee_id)
    try:
        pool = await get_pool()
        async with pool.acquire() as conn:
            if not await _employee_exists(conn, eid):
                return _not_found_error(eid)
            recs = await conn.fetch(
                """
                SELECT asset_tag, asset_type, model, serial, assigned_date, status
                FROM assets
                WHERE employee_id = $1
                ORDER BY asset_tag
                """,
                eid,
            )
    except Exception as exc:  # noqa: BLE001
        return _db_error(exc)
    return {"employee_id": eid, "assets": [_row(r) for r in recs]}


@mcp.tool()
async def create_ticket(
    employee_id: str,
    category: Literal["HR", "IT"],
    summary: str,
    priority: Literal["low", "medium", "high"] = "medium",
) -> dict:
    """Create a helpdesk ticket on behalf of an employee.

    Use this only when the employee asks for something to be done or reported (e.g. a
    broken monitor, access request, payroll issue) rather than for a question that the
    policy documents can answer.

    Args:
        employee_id: Employee ID in the format E### (e.g. "E103").
        category: "IT" for hardware/software/access issues, "HR" for leave, payroll,
            benefits and other people matters.
        summary: Short description of the issue (max 500 characters; longer text is truncated).
        priority: "low", "medium" (default) or "high".

    Returns:
        {ticket_id (e.g. "TCK-0001"), employee_id, category, priority, status,
         summary, created_at (ISO timestamp)} or {"error": "..."}.
    """
    eid = _normalize_id(employee_id)
    if eid is None:
        return _invalid_id_error(employee_id)
    cat = str(category).strip().upper()
    if cat not in ("HR", "IT"):
        return {"error": "category must be 'HR' or 'IT'."}
    prio = str(priority).strip().lower()
    if prio not in ("low", "medium", "high"):
        return {"error": "priority must be 'low', 'medium' or 'high'."}
    text = " ".join(str(summary or "").split())[:MAX_SUMMARY_LEN]
    if not text:
        return {"error": "summary must not be empty."}
    try:
        pool = await get_pool()
        async with pool.acquire() as conn:
            if not await _employee_exists(conn, eid):
                return _not_found_error(eid)
            rec = await conn.fetchrow(
                """
                INSERT INTO tickets (employee_id, category, summary, priority)
                VALUES ($1, $2, $3, $4)
                RETURNING ticket_id, employee_id, category, priority, status, summary, created_at
                """,
                eid,
                cat,
                text,
                prio,
            )
    except Exception as exc:  # noqa: BLE001
        return _db_error(exc)
    log.info("Created ticket %s for %s (%s/%s)", rec["ticket_id"], eid, cat, prio)
    return _row(rec)


if __name__ == "__main__":
    asyncio.run(wait_for_db())
    log.info("Starting helpdesk MCP server on http://%s:%d/mcp", MCP_HOST, MCP_PORT)
    mcp.run(transport="streamable-http")
