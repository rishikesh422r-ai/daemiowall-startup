"""
DAEMIO backend foundation.
This is a safe API scaffold, not a finished autonomous agent runtime.
Connect a model provider, persistent database, authentication and audited tools
before enabling real customer workflows.
"""
import os
from typing import Literal
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

app = FastAPI(title="DAEMIO API", version="0.1.0")

allowed_origins = os.getenv("ALLOWED_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in allowed_origins],
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

class WorkspaceRequest(BaseModel):
    message: str = Field(min_length=1, max_length=12000)
    mode: Literal["chat", "research", "plan", "build", "solve"] = "chat"
    project_id: str | None = None

@app.get("/health")
def health():
    return {"status": "ok", "service": "daemio-api", "version": "0.1.0"}

@app.get("/api/capabilities")
def capabilities():
    return {
        "platform": "DAEMIO",
        "core": "DEEMIO",
        "engines": [
            "agent-production", "innovation", "creation", "research",
            "execution", "knowledge", "collaboration", "governance"
        ],
        "status": "foundation"
    }

@app.post("/api/workspace")
def workspace(req: WorkspaceRequest):
    # Replace this placeholder with an authenticated model-router/orchestrator.
    # Do not execute tools or deploy code directly from an untrusted prompt.
    return {
        "status": "accepted",
        "mode": req.mode,
        "project_id": req.project_id,
        "message": "Workspace API foundation is connected. Configure the DEEMIO model router to enable AI responses.",
        "next_step": "Connect a model provider and persistent project memory."
    }
