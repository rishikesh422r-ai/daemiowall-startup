# Daemiowall — DAEMIO Human + AI Innovation Ecosystem

**Repository:** `Daemiowall`  
**Product:** `DAEMIO`  
**AI core name:** `DEEMIO`

This repository contains the DAEMIO public landing page and an initial FastAPI backend foundation.

## Included website sections

- Premium responsive DAEMIO landing page
- AI Agent Production
- Real-World Problem Solving
- App & Website Studio
- Idea & Innovation Hub
- Human + AI Collaboration
- Eight-engine intelligence architecture
- Discover → Research → Design → Build → Validate journey
- DAEMIO Workspace concept preview
- Vision and contact sections

## Eight specialist engines presented

1. Agent Production Engine
2. Innovation Engine
3. Creation Engine
4. Research Engine
5. Execution Engine
6. Knowledge Engine
7. Collaboration Engine
8. Governance Engine

## Backend foundation included

- `GET /health` — service health check
- `GET /api/capabilities` — platform and engine metadata
- `POST /api/workspace` — workspace API placeholder

**Important:** The landing-page sections and engine descriptions are currently presentation/content. The backend endpoint is a foundation only. Real agent production, multi-agent orchestration, model-powered research, app generation, persistent memory, authentication, customer workspaces, approval execution and deployment automation are not implemented in this package.

## Project files

```text
Daemiowall/
├── index.html
├── styles.css
├── app.js
├── main.py
├── requirements.txt
├── .env.example
├── ENGINE_ARCHITECTURE.md
├── FEATURE_STATUS.md
└── README.md
```

## Run the website locally

From this repository folder:

```bash
python -m http.server 5173
```

Open `http://localhost:5173`.

## Run the backend locally

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

API health: `http://127.0.0.1:8000/health`

## Vercel

Import the `Daemiowall` GitHub repository as a static website project. Use the repository root, no build command, and `.` as the output directory. The FastAPI backend is a separate service foundation and must be deployed to a Python-compatible backend host before the website can use it.

Never upload `.env`, API keys, passwords or customer secrets to GitHub.
