"""
DAEMIO — AI Workspace Backend
FastAPI + OpenAI-compatible model API + SQLite/local workspace.

Safety design:
- The model can only use the explicit workspace tools below.
- File operations are restricted to DAEMIO_WORKSPACE.
- No shell, arbitrary Python execution, or unrestricted network tool is exposed.
- Deployment is a separate endpoint and requires explicit user approval.
- Set authentication (for example, DAEMIO_AUTH_TOKEN) before exposing this API publicly.
"""

from __future__ import annotations

from dotenv import load_dotenv

# Load .env before reading any environment variables.
load_dotenv()

import ast
import base64
import binascii
import smtplib
import ssl
import time
from collections import defaultdict, deque
from email.message import EmailMessage
import json
import logging
import os
import re
import shutil
import sqlite3
import tempfile
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import httpx
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

APP_NAME = "DAEMIO"
APP_VERSION = "1.0.0"

BASE_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = Path(
    os.getenv("DAEMIO_WORKSPACE", str(BASE_DIR / "daemio_workspace"))
).resolve()
WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)

IS_VERCEL = bool(os.getenv("VERCEL"))
DB_PATH = Path(
    os.getenv(
        "DAEMIO_DB_PATH",
        "/tmp/daemio.db" if IS_VERCEL else str(BASE_DIR / "daemio.db"),
    )
)
DB_PATH.parent.mkdir(parents=True, exist_ok=True)

API_KEY = "sk-live-b2e5f5231c6f14fbec0f54d18883a2f91217bb62a2a4823b960aafb8f52c88cf"
API_BASE_URL = os.getenv(
    "DAEMIO_BASE_URL", "https://api.aicredits.in/v1"
).rstrip("/")
MODEL_NAME = os.getenv("DAEMIO_MODEL", "openai/gpt-oss-120b")
MODEL_TIMEOUT = float(os.getenv("DAEMIO_MODEL_TIMEOUT", "180"))
MAX_AGENT_ITERATIONS = max(
    1, min(int(os.getenv("MAX_AGENT_ITERATIONS", "10")), 15)
)

MAX_FILE_SIZE = 20_000
MAX_TOTAL_WORKSPACE_FILES = 10
MAX_CHAT_CHARS = 20_000
MAX_HISTORY_MESSAGES = 30
MAX_OUTPUT_CHARS = 24_000

# ---------------------------------------------------------------------------
# DAEMIOWALL CUSTOMER AGENT — EDITABLE COMPANY DETAILS
# ---------------------------------------------------------------------------

COMPANY_NAME = "DAEMIOWALL"
AI_AGENT_NAME = "DAEMIO"
COMPANY_EMAIL = "hellodaemiowalltechcom@gmail.com"
COMPANY_PHONE = "9629650393"
COMPANY_WEBSITE = "https://daemiowalltech.com"
COMPANY_TAGLINE = "HUMAN + AI COLLABORATION"
COMPANY_SERVICES = [
    "Custom AI Agents",
    "Website Development",
    "Mobile & Web Apps",
    "Prototypes & MVPs",
    "AI Integration & Automation",
    "Free Digital Resources",
]
VOICE_INPUT_ENABLED = True
TEXT_CHAT_ENABLED = True
VOICE_RECORDING_CONSENT_REQUIRED = True
CUSTOMER_CONFIRMATION_REQUIRED = True
PRICING_DISCLOSURE_ALLOWED = False
VOICE_TRANSCRIPTION_MODEL = os.getenv("DAEMIO_TRANSCRIPTION_MODEL", "whisper-1")
MAX_VOICE_BYTES = 8 * 1024 * 1024

# SMTP credentials are intentionally read from server environment variables.
# Do not place email passwords or API keys in public source code.
SMTP_HOST = os.getenv("DAEMIO_SMTP_HOST", "").strip()
SMTP_PORT = int(os.getenv("DAEMIO_SMTP_PORT", "587"))
SMTP_USERNAME = os.getenv("DAEMIO_SMTP_USERNAME", "").strip()
SMTP_PASSWORD = os.getenv("DAEMIO_SMTP_PASSWORD", "").strip()
SMTP_FROM = os.getenv("DAEMIO_SMTP_FROM", SMTP_USERNAME or COMPANY_EMAIL).strip()


AUTH_TOKEN = os.getenv("DAEMIO_AUTH_TOKEN", "").strip()
ALLOWED_ORIGINS = [
    item.strip()
    for item in os.getenv(
        "ALLOWED_ORIGINS",
        "http://localhost:3000,http://127.0.0.1:3000,"
        "http://localhost:5173,http://127.0.0.1:5173,"
        "https://daemiowalltech.com,https://www.daemiowalltech.com",
    ).split(",")
    if item.strip()
]

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger("daemio")

app = FastAPI(title="DAEMIO AI Workspace API", version=APP_VERSION)
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
)

# ---------------------------------------------------------------------------
# Database and temporary Vercel memory
# ---------------------------------------------------------------------------

VERCEL_MEMORY: dict[str, list[dict[str, Any]]] = {}
WEBSITE_AGENT_MEMORY: dict[str, list[dict[str, str]]] = {}
WEBSITE_AGENT_ENQUIRIES: dict[str, dict[str, Any]] = {}
_RATE_BUCKETS: dict[str, deque[float]] = defaultdict(deque)


def db_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH), timeout=20)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with db_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS conversations (
                conversation_id TEXT PRIMARY KEY,
                project_id TEXT,
                messages_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS projects (
                project_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS website_agent_conversations (
                conversation_id TEXT PRIMARY KEY,
                messages_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS website_agent_enquiries (
                reference TEXT PRIMARY KEY,
                customer_name TEXT NOT NULL,
                customer_email TEXT NOT NULL,
                customer_phone TEXT,
                service TEXT,
                summary TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.commit()


init_db()


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def check_auth(authorization: str | None) -> None:
    if not AUTH_TOKEN:
        return
    expected = f"Bearer {AUTH_TOKEN}"
    if authorization != expected:
        raise HTTPException(status_code=401, detail="Authentication required.")


def load_history(conversation_id: str) -> list[dict[str, Any]]:
    if IS_VERCEL:
        return VERCEL_MEMORY.get(conversation_id, [])[-MAX_HISTORY_MESSAGES:]

    with db_connection() as conn:
        row = conn.execute(
            "SELECT messages_json FROM conversations WHERE conversation_id = ?",
            (conversation_id,),
        ).fetchone()

    if not row:
        return []

    try:
        data = json.loads(row["messages_json"])
        return data[-MAX_HISTORY_MESSAGES:] if isinstance(data, list) else []
    except (TypeError, json.JSONDecodeError):
        return []


def save_history(
    conversation_id: str,
    project_id: str | None,
    messages: list[dict[str, Any]],
) -> None:
    messages = messages[-MAX_HISTORY_MESSAGES:]

    if IS_VERCEL:
        VERCEL_MEMORY[conversation_id] = messages
        return

    with db_connection() as conn:
        conn.execute(
            """
            INSERT INTO conversations
                (conversation_id, project_id, messages_json, updated_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(conversation_id) DO UPDATE SET
                project_id = excluded.project_id,
                messages_json = excluded.messages_json,
                updated_at = excluded.updated_at
            """,
            (conversation_id, project_id, json.dumps(messages), now_iso()),
        )
        conn.commit()


def save_project(project_id: str, title: str) -> None:
    stamp = now_iso()
    with db_connection() as conn:
        conn.execute(
            """
            INSERT INTO projects (project_id, title, created_at, updated_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(project_id) DO UPDATE SET
                title = excluded.title,
                updated_at = excluded.updated_at
            """,
            (project_id, title[:160], stamp, stamp),
        )
        conn.commit()


# ---------------------------------------------------------------------------
# Request and response models
# ---------------------------------------------------------------------------

class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=MAX_CHAT_CHARS)
    conversation_id: str | None = Field(default=None, max_length=128)
    project_id: str | None = Field(default=None, max_length=128)
    mode: Literal["chat", "plan", "research", "build", "solve"] = "chat"
    personality: str = Field(default="professional", max_length=40)


class DeployRequest(BaseModel):
    approved: bool = False
    provider: Literal["netlify"] = "netlify"
    site_id: str | None = Field(default=None, max_length=200)


class VerifyRequest(BaseModel):
    filename: str | None = None


# ---------------------------------------------------------------------------
# Workspace security and file helpers
# ---------------------------------------------------------------------------

ALLOWED_EXTENSIONS = {
    ".html", ".htm", ".css", ".js", ".mjs", ".json", ".txt", ".md",
    ".py", ".ts", ".tsx", ".jsx", ".yml", ".yaml", ".toml", ".svg",
}


def safe_workspace_path(filename: str) -> Path:
    if not isinstance(filename, str) or not filename.strip():
        raise ValueError("A filename is required.")

    raw = filename.replace("\\", "/").strip()
    candidate = Path(raw)

    if candidate.is_absolute() or re.match(r"^[A-Za-z]:", raw):
        raise ValueError("Absolute paths are not allowed.")

    if any(part in {"..", ""} for part in raw.split("/")):
        raise ValueError("Path traversal is not allowed.")

    resolved = (WORKSPACE_DIR / candidate).resolve()
    if resolved != WORKSPACE_DIR and WORKSPACE_DIR not in resolved.parents:
        raise ValueError("Path is outside the DAEMIO workspace.")

    return resolved


def check_extension(path: Path) -> None:
    if path.suffix.lower() not in ALLOWED_EXTENSIONS:
        raise ValueError(f"File type '{path.suffix}' is not allowed.")


def workspace_file_count() -> int:
    return sum(1 for path in WORKSPACE_DIR.rglob("*") if path.is_file())


def list_workspace_files() -> list[dict[str, Any]]:
    results = []

    for path in sorted(WORKSPACE_DIR.rglob("*")):
        if not path.is_file():
            continue

        try:
            stat = path.stat()
            results.append(
                {
                    "name": path.relative_to(WORKSPACE_DIR).as_posix(),
                    "size": stat.st_size,
                    "modified_at": datetime.fromtimestamp(
                        stat.st_mtime, timezone.utc
                    ).isoformat(),
                }
            )
        except OSError:
            continue

    return results


def write_workspace_file(filename: str, content: str) -> dict[str, Any]:
    path = safe_workspace_path(filename)
    check_extension(path)

    if len(content.encode("utf-8")) > MAX_FILE_SIZE:
        raise ValueError(f"File exceeds the {MAX_FILE_SIZE}-byte limit.")

    is_new = not path.exists()
    if is_new and workspace_file_count() >= MAX_TOTAL_WORKSPACE_FILES:
        raise ValueError("Workspace file limit reached.")

    path.parent.mkdir(parents=True, exist_ok=True)

    # Atomic replacement prevents partially written files.
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            dir=str(path.parent),
            delete=False,
        ) as temp_file:
            temp_file.write(content)
            temp_path = Path(temp_file.name)

        temp_path.replace(path)
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink(missing_ok=True)

    return {
        "status": "created" if is_new else "updated",
        "filename": path.relative_to(WORKSPACE_DIR).as_posix(),
        "bytes": path.stat().st_size,
    }


def read_workspace_file(filename: str) -> dict[str, Any]:
    path = safe_workspace_path(filename)

    if not path.is_file():
        raise ValueError("File not found.")

    if path.stat().st_size > MAX_FILE_SIZE:
        raise ValueError("File is too large to read through the agent.")

    return {
        "filename": path.relative_to(WORKSPACE_DIR).as_posix(),
        "content": path.read_text(encoding="utf-8", errors="replace"),
    }


def delete_workspace_file(filename: str) -> dict[str, Any]:
    path = safe_workspace_path(filename)

    if not path.is_file():
        raise ValueError("File not found.")

    path.unlink()
    return {
        "status": "deleted",
        "filename": path.relative_to(WORKSPACE_DIR).as_posix(),
    }


# ---------------------------------------------------------------------------
# Personalities and engine catalogue
# ---------------------------------------------------------------------------

PERSONALITIES = {
    "professional": "Clear, professional, practical, and concise.",
    "strategist": "Think strategically, identify trade-offs, and organize execution.",
    "developer": "Act as a careful software engineer. Explain implementation decisions.",
    "researcher": "Separate verified facts, assumptions, and open questions.",
    "teacher": "Teach step by step with beginner-friendly explanations.",
    "creative": "Generate original concepts while keeping them practical and buildable.",
}

ENGINES = [
    {
        "id": "agent-production",
        "name": "Agent Production Engine",
        "purpose": "Design specialist agents and coordinate their responsibilities.",
    },
    {
        "id": "innovation",
        "name": "Innovation Engine",
        "purpose": "Turn real-world problems into structured solution concepts.",
    },
    {
        "id": "creation",
        "name": "Creation Engine",
        "purpose": "Build apps, websites, prototypes, and project files.",
    },
    {
        "id": "research",
        "name": "Research Engine",
        "purpose": "Organize evidence, compare options, and summarize findings.",
    },
    {
        "id": "execution",
        "name": "Execution Engine",
        "purpose": "Coordinate approved multi-step workflows.",
    },
    {
        "id": "knowledge",
        "name": "Knowledge Engine",
        "purpose": "Maintain project context and reusable knowledge.",
    },
    {
        "id": "collaboration",
        "name": "Collaboration Engine",
        "purpose": "Prepare tasks, assignments, and review workflows for people and AI.",
    },
    {
        "id": "governance",
        "name": "Governance Engine",
        "purpose": "Apply permissions, approval gates, and audit-friendly safeguards.",
    },
]


def system_prompt(mode: str, personality: str, project_id: str | None) -> str:
    style = PERSONALITIES.get(personality, PERSONALITIES["professional"])

    return f"""
You are DAEMIO, the AI workspace agent inside DAEMIOWALL.
Your job is to help people plan, research, create, inspect, and improve real projects.
You are an agentic workspace assistant, not merely a conversational chatbot.

Operating mode: {mode}
Personality: {style}
Project ID: {project_id or "not specified"}

Core principles:
1. Understand the goal, make a short plan when work has multiple steps, then use tools.
2. Use workspace tools for file creation, updates, reading, and listing.
3. Do not claim a file was created, tested, or deployed unless a tool confirms it.
4. Never invent research evidence, credentials, test results, or deployment URLs.
5. Never request or print API keys, passwords, or private credentials.
6. Do not run shell commands, arbitrary Python, or code from user files.
7. Deployment is not available as a model tool. The user must separately call the
   deployment endpoint with approved=true. Never imply deployment happened from chat.
8. Keep file names relative to the workspace. Use complete file contents when writing.
9. If the user asks for a website, produce a coherent set of files (for example
   index.html, styles.css, app.js) and explain how to run it.
10. If requirements are unclear, make safe, reversible assumptions and state them.
11. Use the exact product spelling DAEMIO and company spelling DAEMIOWALL.
12. The platform core is named DAEMIO CORE.
"""


# ---------------------------------------------------------------------------
# Model tool definitions
# ---------------------------------------------------------------------------

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List files currently inside the DAEMIO workspace.",
            "parameters": {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a text file from the DAEMIO workspace.",
            "parameters": {
                "type": "object",
                "properties": {"filename": {"type": "string"}},
                "required": ["filename"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or update a text/code file in the DAEMIO workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filename": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["filename", "content"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delete_file",
            "description": (
                "Delete a file from the DAEMIO workspace when the user "
                "explicitly requests deletion."
            ),
            "parameters": {
                "type": "object",
                "properties": {"filename": {"type": "string"}},
                "required": ["filename"],
                "additionalProperties": False,
            },
        },
    },
]


def execute_tool(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    try:
        if name == "list_files":
            return {"files": list_workspace_files()}

        if name == "read_file":
            return read_workspace_file(str(arguments.get("filename", "")))

        if name == "write_file":
            return write_workspace_file(
                str(arguments.get("filename", "")),
                str(arguments.get("content", "")),
            )

        if name == "delete_file":
            return delete_workspace_file(str(arguments.get("filename", "")))

        return {"error": "Unknown tool."}

    except (ValueError, OSError) as exc:
        return {"error": str(exc)}


# ---------------------------------------------------------------------------
# Model API and agent loop
# ---------------------------------------------------------------------------

async def model_chat(
    messages: list[dict[str, Any]],
    use_tools: bool = True,
) -> dict[str, Any]:
    if not API_KEY:
        raise HTTPException(
            status_code=503,
            detail=(
                "Model API is not configured. "
                "Set AICREDITS_API_KEY in the server environment."
            ),
        )

    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
    }

    payload: dict[str, Any] = {
        "model": MODEL_NAME,
        "messages": messages,
        "temperature": 0.35,
    }

    if use_tools:
        payload["tools"] = TOOLS
        payload["tool_choice"] = "auto"

    try:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(MODEL_TIMEOUT)
        ) as client:
            response = await client.post(
                f"{API_BASE_URL}/chat/completions",
                headers=headers,
                json=payload,
            )
            response.raise_for_status()
            return response.json()

    except httpx.TimeoutException as exc:
        logger.warning("Model request timed out")
        raise HTTPException(
            status_code=504,
            detail="The model request timed out. Please retry.",
        ) from exc

    except httpx.HTTPStatusError as exc:
        logger.error(
            "Model API returned %s: %s",
            exc.response.status_code,
            exc.response.text[:1200],
        )
        raise HTTPException(
            status_code=502,
            detail=(
                f"Model provider error ({exc.response.status_code}). "
                "Check the model name and API account."
            ),
        ) from exc

    except httpx.HTTPError as exc:
        logger.exception("Model connection failed")
        raise HTTPException(
            status_code=502,
            detail="Could not connect to the model provider.",
        ) from exc

    except ValueError as exc:
        logger.exception("Model provider returned invalid JSON")
        raise HTTPException(
            status_code=502,
            detail="The model provider returned an invalid response.",
        ) from exc


def parse_tool_arguments(raw: str) -> dict[str, Any]:
    try:
        value = json.loads(raw or "{}")
        return value if isinstance(value, dict) else {}
    except (json.JSONDecodeError, TypeError):
        return {}


async def run_agent(
    user_message: str,
    history: list[dict[str, Any]],
    mode: str,
    personality: str,
    project_id: str | None,
) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": system_prompt(mode, personality, project_id),
        }
    ]
    messages.extend(history[-MAX_HISTORY_MESSAGES:])
    messages.append({"role": "user", "content": user_message})

    actions: list[dict[str, Any]] = []
    final_text = ""

    for _iteration in range(MAX_AGENT_ITERATIONS):
        result = await model_chat(messages, use_tools=True)
        choices = result.get("choices") or []

        if not choices:
            raise HTTPException(
                status_code=502,
                detail="Model returned an empty response.",
            )

        assistant_message = choices[0].get("message") or {}
        messages.append(assistant_message)

        tool_calls = assistant_message.get("tool_calls") or []
        if not tool_calls:
            final_text = str(assistant_message.get("content") or "").strip()
            break

        for call in tool_calls:
            function = call.get("function") or {}
            tool_name = function.get("name", "")
            args = parse_tool_arguments(function.get("arguments", "{}"))
            tool_result = execute_tool(tool_name, args)

            actions.append(
                {
                    "tool": tool_name,
                    "arguments": {
                        key: (
                            "[content omitted]"
                            if key == "content"
                            else value
                        )
                        for key, value in args.items()
                    },
                    "result": tool_result,
                }
            )

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.get("id", ""),
                    "content": json.dumps(
                        tool_result,
                        ensure_ascii=False,
                    ),
                }
            )
    else:
        final_text = (
            "I reached the configured agent-iteration limit before finishing. "
            "The confirmed tool actions are listed below. You can ask me to continue."
        )

    if not final_text:
        final_text = (
            "The requested operation finished. "
            "Review the confirmed workspace actions below."
        )

    return final_text[:MAX_OUTPUT_CHARS], messages, actions


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------

def verify_one_file(filename: str) -> dict[str, Any]:
    try:
        path = safe_workspace_path(filename)
    except ValueError as exc:
        return {
            "filename": filename,
            "ok": False,
            "error": str(exc),
        }

    if not path.is_file():
        return {
            "filename": filename,
            "ok": False,
            "error": "File not found.",
        }

    suffix = path.suffix.lower()

    try:
        content = path.read_text(encoding="utf-8", errors="strict")

        if suffix == ".json":
            json.loads(content)
            return {
                "filename": filename,
                "ok": True,
                "check": "valid JSON",
            }

        if suffix == ".py":
            ast.parse(content)
            return {
                "filename": filename,
                "ok": True,
                "check": "Python syntax parsed",
            }

        if suffix in {".js", ".mjs"}:
            return {
                "filename": filename,
                "ok": True,
                "check": (
                    "readable JavaScript; "
                    "runtime not executed"
                ),
            }

        if suffix in {".html", ".htm"}:
            has_html = bool(re.search(r"<html[\s>]", content, re.I))
            return {
                "filename": filename,
                "ok": has_html,
                "check": (
                    "HTML root tag found"
                    if has_html
                    else "HTML root tag not found"
                ),
            }

        return {
            "filename": filename,
            "ok": True,
            "check": "readable UTF-8 text",
        }

    except (
        OSError,
        UnicodeError,
        json.JSONDecodeError,
        SyntaxError,
    ) as exc:
        return {
            "filename": filename,
            "ok": False,
            "error": str(exc),
        }


def verify_workspace(filename: str | None = None) -> dict[str, Any]:
    if filename:
        results = [verify_one_file(filename)]
    else:
        results = [
            verify_one_file(item["name"])
            for item in list_workspace_files()
        ]

    return {
        "ok": all(item["ok"] for item in results),
        "checked": len(results),
        "results": results,
    }


# ---------------------------------------------------------------------------
# Deployment — separate, explicit approval gate
# ---------------------------------------------------------------------------

def create_workspace_zip() -> Path:
    temp_dir = Path(tempfile.mkdtemp(prefix="daemio-deploy-"))
    archive = temp_dir / "site.zip"

    with zipfile.ZipFile(
        archive,
        "w",
        compression=zipfile.ZIP_DEFLATED,
    ) as zip_file:
        for path in WORKSPACE_DIR.rglob("*"):
            if not path.is_file():
                continue

            relative_parts = path.relative_to(WORKSPACE_DIR).parts

            if any(
                part in {
                    ".git",
                    "__pycache__",
                    ".venv",
                    "venv",
                    "node_modules",
                }
                for part in relative_parts
            ):
                continue

            if path.name.lower() in {
                ".env",
                ".env.local",
                ".env.production",
                "credentials.json",
            }:
                continue

            zip_file.write(
                path,
                path.relative_to(WORKSPACE_DIR).as_posix(),
            )

    return archive


async def deploy_to_netlify(site_id: str | None) -> dict[str, Any]:
    token = os.getenv("NETLIFY_AUTH_TOKEN", "").strip()
    target_site = (
        site_id or os.getenv("NETLIFY_SITE_ID", "")
    ).strip()

    if not token or not target_site:
        raise HTTPException(
            status_code=503,
            detail=(
                "Netlify deployment is not configured. "
                "Set NETLIFY_AUTH_TOKEN and NETLIFY_SITE_ID."
            ),
        )

    archive = create_workspace_zip()

    try:
        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/zip",
            "Accept": "application/json",
        }

        archive_bytes = archive.read_bytes()

        async with httpx.AsyncClient(
            timeout=httpx.Timeout(MODEL_TIMEOUT)
        ) as client:
            response = await client.post(
                (
                    "https://api.netlify.com/api/v1/sites/"
                    f"{target_site}/deploys"
                ),
                headers=headers,
                content=archive_bytes,
            )
            response.raise_for_status()
            data = response.json()

            return {
                "status": data.get("state", "submitted"),
                "deploy_id": data.get("id"),
                "url": data.get("ssl_url") or data.get("url"),
                "admin_url": data.get("admin_url"),
            }

    except httpx.HTTPStatusError as exc:
        logger.error(
            "Netlify deployment failed: %s",
            exc.response.text[:1000],
        )
        raise HTTPException(
            status_code=502,
            detail="Netlify rejected the deployment request.",
        ) from exc

    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=502,
            detail="Could not connect to Netlify.",
        ) from exc

    finally:
        shutil.rmtree(archive.parent, ignore_errors=True)


# ---------------------------------------------------------------------------
# API routes
# ---------------------------------------------------------------------------

@app.get("/")
async def root():
    return {
        "company": "DAEMIOWALL",
        "platform": APP_NAME,
        "core": "DAEMIO CORE",
        "message": "DAEMIO AI Workspace API is running.",
        "website_customer_agent": "/website-agent/info",
        "docs": "/docs",
    }


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "service": "daemio-api",
        "version": APP_VERSION,
    }


@app.get("/status")
async def status(
    authorization: str | None = Header(default=None),
):
    check_auth(authorization)

    return {
        "status": "online",
        "platform": "DAEMIO",
        "company": "DAEMIOWALL",
        "core": "DAEMIO CORE",
        "model_configured": bool(API_KEY),
        "model": MODEL_NAME if API_KEY else None,
        "memory_mode": (
            "temporary in-memory (serverless)"
            if IS_VERCEL
            else "SQLite persistent local"
        ),
        "workspace": str(WORKSPACE_DIR),
        "workspace_file_count": workspace_file_count(),
        "max_agent_iterations": MAX_AGENT_ITERATIONS,
        "deployment_requires_approval": True,
        "website_customer_agent_enabled": True,
        "website_voice_input_enabled": VOICE_INPUT_ENABLED,
        "netlify_configured": bool(
            os.getenv("NETLIFY_AUTH_TOKEN")
            and os.getenv("NETLIFY_SITE_ID")
        ),
    }


@app.get("/personalities")
async def personalities(
    authorization: str | None = Header(default=None),
):
    check_auth(authorization)
    return {"personalities": PERSONALITIES}


@app.get("/engines")
async def engines(
    authorization: str | None = Header(default=None),
):
    check_auth(authorization)
    return {
        "platform": "DAEMIO",
        "core": "DAEMIO CORE",
        "engines": ENGINES,
    }


@app.get("/api/capabilities")
async def capabilities(
    authorization: str | None = Header(default=None),
):
    check_auth(authorization)

    return {
        "platform": "DAEMIO",
        "company": "DAEMIOWALL",
        "core": "DAEMIO CORE",
        "engines": ENGINES,
        "features": [
            "multi-step agent orchestration",
            "project-aware conversations",
            "six assistant personalities",
            "workspace file create, update, read, list, and delete",
            "basic file verification",
            "explicitly approved Netlify deployment",
            "local SQLite conversation history",
        ],
    }


@app.post("/chat")
async def chat(
    req: ChatRequest,
    authorization: str | None = Header(default=None),
):
    check_auth(authorization)

    conversation_id = req.conversation_id or str(uuid.uuid4())
    project_id = req.project_id

    if project_id:
        save_project(
            project_id,
            f"DAEMIO project {project_id}",
        )

    history = load_history(conversation_id)

    answer, _full_messages, actions = await run_agent(
        user_message=req.message,
        history=history,
        mode=req.mode,
        personality=req.personality,
        project_id=project_id,
    )

    # Store only user/assistant conversational turns.
    # Do not store system prompts or tool payloads in conversation history.
    updated_history = history + [
        {"role": "user", "content": req.message},
        {"role": "assistant", "content": answer},
    ]

    save_history(
        conversation_id,
        project_id,
        updated_history,
    )

    return {
        "status": "success",
        "platform": "DAEMIO",
        "conversation_id": conversation_id,
        "project_id": project_id,
        "mode": req.mode,
        "response": answer,
        "actions": actions,
        "iterations_limit": MAX_AGENT_ITERATIONS,
        "deployment_performed": False,
    }


@app.get("/workspace/files")
async def workspace_files(
    authorization: str | None = Header(default=None),
):
    check_auth(authorization)

    return {
        "workspace": "DAEMIO",
        "files": list_workspace_files(),
    }


@app.post("/workspace/verify")
async def workspace_verify(
    req: VerifyRequest,
    authorization: str | None = Header(default=None),
):
    check_auth(authorization)
    return verify_workspace(req.filename)


@app.post("/workspace/deploy")
async def workspace_deploy(
    req: DeployRequest,
    authorization: str | None = Header(default=None),
):
    check_auth(authorization)

    if not req.approved:
        raise HTTPException(
            status_code=403,
            detail=(
                "Deployment blocked. Review the workspace and submit "
                "approved=true to confirm deployment."
            ),
        )

    verification = verify_workspace()

    if not verification["ok"]:
        raise HTTPException(
            status_code=400,
            detail={
                "message": (
                    "Workspace verification failed; "
                    "deployment was not started."
                ),
                "verification": verification,
            },
        )

    result = await deploy_to_netlify(req.site_id)

    return {
        "status": "deployment_submitted",
        "provider": "netlify",
        "approval_received": True,
        "deployment": result,
    }


@app.get("/workspace/health")
async def workspace_health(
    authorization: str | None = Header(default=None),
):
    check_auth(authorization)

    return {
        "ok": True,
        "workspace_exists": WORKSPACE_DIR.exists(),
        "files": workspace_file_count(),
        "verification": verify_workspace(),
    }


# ---------------------------------------------------------------------------
# DAEMIOWALL WEBSITE CUSTOMER AGENT — CHAT, VOICE TRANSCRIPTION, ENQUIRIES
# ---------------------------------------------------------------------------

class WebsiteAgentChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=8_000)
    conversation_id: str | None = Field(default=None, max_length=128)


class WebsiteAgentTranscriptionRequest(BaseModel):
    audio_base64: str = Field(min_length=16, max_length=12_000_000)
    mime_type: str = Field(default="audio/webm", max_length=100)
    consent: bool = False


class WebsiteAgentEnquiryRequest(BaseModel):
    customer_name: str = Field(min_length=1, max_length=120)
    customer_email: str = Field(min_length=3, max_length=254)
    customer_phone: str | None = Field(default=None, max_length=40)
    service: str | None = Field(default=None, max_length=160)
    summary: str = Field(min_length=5, max_length=8_000)
    confirmed: bool = False


def website_agent_rate_limit(request: Request, bucket: str, limit: int = 25, window: int = 60) -> None:
    """Small per-process guardrail; use an edge/WAF limit for multi-instance production."""
    host = request.client.host if request.client else "unknown"
    key = f"{bucket}:{host}"
    now = time.monotonic()
    events = _RATE_BUCKETS[key]
    while events and now - events[0] > window:
        events.popleft()
    if len(events) >= limit:
        raise HTTPException(status_code=429, detail="Too many requests. Please wait a moment and try again.")
    events.append(now)


def website_agent_load_history(conversation_id: str) -> list[dict[str, str]]:
    if IS_VERCEL:
        return WEBSITE_AGENT_MEMORY.get(conversation_id, [])[-20:]
    with db_connection() as conn:
        row = conn.execute(
            "SELECT messages_json FROM website_agent_conversations WHERE conversation_id = ?",
            (conversation_id,),
        ).fetchone()
    if not row:
        return []
    try:
        data = json.loads(row["messages_json"])
        if isinstance(data, list):
            return [item for item in data[-20:] if isinstance(item, dict) and item.get("role") in {"user", "assistant"}]
    except (TypeError, json.JSONDecodeError):
        pass
    return []


def website_agent_save_history(conversation_id: str, messages: list[dict[str, str]]) -> None:
    messages = messages[-20:]
    if IS_VERCEL:
        WEBSITE_AGENT_MEMORY[conversation_id] = messages
        return
    with db_connection() as conn:
        conn.execute(
            """
            INSERT INTO website_agent_conversations (conversation_id, messages_json, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(conversation_id) DO UPDATE SET
                messages_json = excluded.messages_json,
                updated_at = excluded.updated_at
            """,
            (conversation_id, json.dumps(messages, ensure_ascii=False), now_iso()),
        )
        conn.commit()


def website_agent_system_prompt() -> str:
    services = "\n".join(f"- {service}" for service in COMPANY_SERVICES)
    return f"""You are {AI_AGENT_NAME}, the customer-facing AI representative of {COMPANY_NAME}.
Company tagline: {COMPANY_TAGLINE}
Website: {COMPANY_WEBSITE}
Company email: {COMPANY_EMAIL}
Company phone: {COMPANY_PHONE}
Services:
{services}

Your role:
- Welcome website visitors and converse naturally, politely, clearly, and professionally.
- Explain the company, its services, and the general project discussion process.
- Ask one useful follow-up question at a time when a customer's request is unclear.
- Help visitors describe a project, its goals, expected features, platform, and requirements.
- Collect only details needed for an enquiry. Do not repeatedly ask for information already supplied.
- When a visitor wants to submit an enquiry, prepare a concise summary and ask them to confirm it before submission.
- Explain that an enquiry is not a confirmed contract, accepted project, or guaranteed delivery commitment.
- Share the company email and phone number when requested.
- Never invent prices, estimates, discounts, timelines, client names, portfolio examples, guarantees, or company capabilities.
- If asked for pricing, say the team must review the requirements and contact the customer.
- Do not claim an enquiry has been emailed or received unless the submission endpoint confirms it.
- Do not claim to make phone calls. Customers can contact the company using the supplied phone number.
- For voice messages, work only with audio the visitor deliberately records and submits after permission. The transcription is shown for review before it is used.
- Keep replies reasonably concise and answer in the language the visitor uses when possible.
"""


@app.get("/website-agent/info")
async def website_agent_info():
    return {
        "company_name": COMPANY_NAME,
        "agent_name": AI_AGENT_NAME,
        "tagline": COMPANY_TAGLINE,
        "email": COMPANY_EMAIL,
        "phone": COMPANY_PHONE,
        "website": COMPANY_WEBSITE,
        "services": COMPANY_SERVICES,
        "text_chat_enabled": TEXT_CHAT_ENABLED,
        "voice_input_enabled": VOICE_INPUT_ENABLED,
        "voice_recording_consent_required": VOICE_RECORDING_CONSENT_REQUIRED,
    }


@app.get("/website-agent/health")
async def website_agent_health():
    return {
        "status": "online",
        "agent": AI_AGENT_NAME,
        "text_chat_enabled": TEXT_CHAT_ENABLED,
        "voice_input_enabled": VOICE_INPUT_ENABLED,
        "model_configured": bool(API_KEY),
        "email_notifications_configured": bool(SMTP_HOST and SMTP_USERNAME and SMTP_PASSWORD),
    }


@app.post("/website-agent/chat")
async def website_agent_chat(req: WebsiteAgentChatRequest, request: Request):
    if not TEXT_CHAT_ENABLED:
        raise HTTPException(status_code=503, detail="Website text chat is currently disabled.")
    website_agent_rate_limit(request, "website-chat", limit=30, window=60)
    if not API_KEY:
        raise HTTPException(status_code=503, detail="The AI model is not configured on the server.")

    message = req.message.strip()
    if not message:
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    conversation_id = (req.conversation_id or str(uuid.uuid4())).strip()
    if not re.fullmatch(r"[A-Za-z0-9_-]{8,128}", conversation_id):
        raise HTTPException(status_code=400, detail="Invalid conversation ID.")

    history = website_agent_load_history(conversation_id)
    model_messages: list[dict[str, Any]] = [
        {"role": "system", "content": website_agent_system_prompt()},
        *history,
        {"role": "user", "content": message},
    ]
    result = await model_chat(model_messages, use_tools=False)
    choices = result.get("choices") or []
    if not choices:
        raise HTTPException(status_code=502, detail="The AI returned an empty response.")
    reply = str((choices[0].get("message") or {}).get("content") or "").strip()
    if not reply:
        raise HTTPException(status_code=502, detail="The AI returned an empty message.")

    updated = history + [
        {"role": "user", "content": message},
        {"role": "assistant", "content": reply},
    ]
    website_agent_save_history(conversation_id, updated)
    return {
        "status": "success",
        "agent": AI_AGENT_NAME,
        "conversation_id": conversation_id,
        "reply": reply,
        "response": reply,
    }


@app.post("/website-agent/transcribe")
async def website_agent_transcribe(req: WebsiteAgentTranscriptionRequest, request: Request):
    if not VOICE_INPUT_ENABLED:
        raise HTTPException(status_code=503, detail="Voice input is disabled.")
    website_agent_rate_limit(request, "website-voice", limit=8, window=60)
    if VOICE_RECORDING_CONSENT_REQUIRED and not req.consent:
        raise HTTPException(status_code=400, detail="Please confirm permission before submitting a voice recording.")
    if not API_KEY:
        raise HTTPException(status_code=503, detail="The speech-to-text service is not configured.")

    try:
        audio_bytes = base64.b64decode(req.audio_base64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise HTTPException(status_code=400, detail="Invalid audio data.") from exc
    if not audio_bytes or len(audio_bytes) > MAX_VOICE_BYTES:
        raise HTTPException(status_code=413, detail="Audio must be between 1 byte and 8 MB.")

    mime_type = req.mime_type.split(";", 1)[0].strip().lower()
    allowed_audio_types = {
        "audio/webm", "audio/ogg", "audio/wav", "audio/mpeg", "audio/mp4",
        "audio/m4a", "audio/x-m4a", "audio/aac", "audio/flac",
    }
    if mime_type not in allowed_audio_types:
        raise HTTPException(status_code=415, detail="Unsupported audio format.")

    extension = {
        "audio/webm": "webm", "audio/ogg": "ogg", "audio/wav": "wav",
        "audio/mpeg": "mp3", "audio/mp4": "mp4", "audio/m4a": "m4a",
        "audio/x-m4a": "m4a", "audio/aac": "aac", "audio/flac": "flac",
    }[mime_type]
    headers = {"Authorization": f"Bearer {API_KEY}"}
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(MODEL_TIMEOUT)) as client:
            response = await client.post(
                f"{API_BASE_URL}/audio/transcriptions",
                headers=headers,
                data={"model": VOICE_TRANSCRIPTION_MODEL},
                files={"file": (f"customer-voice.{extension}", audio_bytes, mime_type)},
            )
            response.raise_for_status()
            data = response.json()
    except httpx.HTTPStatusError as exc:
        logger.error("Transcription provider returned %s: %s", exc.response.status_code, exc.response.text[:800])
        raise HTTPException(status_code=502, detail="The speech-to-text provider could not transcribe this recording. Check provider support for the configured transcription model.") from exc
    except httpx.HTTPError as exc:
        logger.exception("Speech-to-text request failed")
        raise HTTPException(status_code=502, detail="Could not connect to the speech-to-text provider.") from exc

    transcript = str(data.get("text") or "").strip()
    if not transcript:
        raise HTTPException(status_code=422, detail="No speech was detected in the recording.")
    # Audio bytes are not stored by this endpoint; only the returned transcript is sent to the browser.
    return {"status": "success", "transcript": transcript, "audio_stored": False}


def send_website_enquiry_email(reference: str, details: WebsiteAgentEnquiryRequest) -> None:
    if not (SMTP_HOST and SMTP_USERNAME and SMTP_PASSWORD and SMTP_FROM):
        raise HTTPException(status_code=503, detail="Company email notifications are not configured on the server yet.")

    email = EmailMessage()
    email["Subject"] = f"DAEMIOWALL website enquiry — {reference}"
    email["From"] = SMTP_FROM
    email["To"] = COMPANY_EMAIL
    email.set_content(
        f"""New customer enquiry submitted through DAEMIO.

Reference: {reference}
Customer name: {details.customer_name}
Customer email: {details.customer_email}
Customer phone: {details.customer_phone or 'Not provided'}
Service: {details.service or 'Not specified'}

Customer-confirmed project summary:
{details.summary}

This is an enquiry for review, not an accepted contract.
"""
    )

    context = ssl.create_default_context()
    try:
        with smtplib.SMTP(SMTP_HOST, SMTP_PORT, timeout=20) as server:
            server.ehlo()
            server.starttls(context=context)
            server.ehlo()
            server.login(SMTP_USERNAME, SMTP_PASSWORD)
            server.send_message(email)
    except (OSError, smtplib.SMTPException) as exc:
        logger.exception("Could not send DAEMIOWALL enquiry email")
        raise HTTPException(status_code=502, detail="The enquiry email could not be sent. Please use the company contact details instead.") from exc


@app.post("/website-agent/enquiry")
async def website_agent_enquiry(req: WebsiteAgentEnquiryRequest, request: Request):
    website_agent_rate_limit(request, "website-enquiry", limit=5, window=300)
    if not req.confirmed:
        raise HTTPException(status_code=400, detail="Customer confirmation is required before submitting an enquiry.")
    if not re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", req.customer_email.strip()):
        raise HTTPException(status_code=422, detail="Please provide a valid customer email address.")
    if req.service and req.service not in COMPANY_SERVICES:
        raise HTTPException(status_code=422, detail="Please select one of the listed company services.")

    reference = "DW-" + datetime.now(timezone.utc).strftime("%y%m%d") + "-" + uuid.uuid4().hex[:8].upper()
    send_website_enquiry_email(reference, req)

    if not IS_VERCEL:
        with db_connection() as conn:
            conn.execute(
                """INSERT INTO website_agent_enquiries
                (reference, customer_name, customer_email, customer_phone, service, summary, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (reference, req.customer_name.strip(), req.customer_email.strip(),
                 (req.customer_phone or "").strip(), req.service or "", req.summary.strip(), now_iso()),
            )
            conn.commit()

    return {
        "status": "submitted",
        "reference": reference,
        "message": "Your enquiry has been emailed to DAEMIOWALL. The team will review it and contact you using the details you provided.",
        "company_email": COMPANY_EMAIL,
    }


# ---------------------------------------------------------------------------
# Local entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host=os.getenv("HOST", "127.0.0.1"),
        port=int(os.getenv("PORT", "8000")),
        reload=os.getenv("DAEMIO_RELOAD", "false").lower() == "true",
    )
