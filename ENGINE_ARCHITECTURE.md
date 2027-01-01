# DAEMIO / DEEMIO Engine Architecture

## Core
DEEMIO Core is the orchestration and intelligence layer. It routes requests, maintains approved context, selects specialist capabilities and enforces permissions.

## Specialist engines
1. Agent Production — define, configure, evaluate and publish agents.
2. Innovation — frame problems, research evidence and develop solution concepts.
3. Creation — generate and maintain application and website projects.
4. Research — retrieve, compare and summarize source material.
5. Execution — run approved workflows with status, retries and logs.
6. Knowledge — manage project memory and retrieval.
7. Collaboration — coordinate people, tasks and reviews.
8. Governance — authentication, authorization, approval, audit and safety policies.

## Suggested production services
- Frontend: Vercel
- Backend API/orchestrator: persistent Python hosting
- Database: managed PostgreSQL
- Object storage: S3-compatible service
- Queue: managed Redis/queue or cloud task service
- Model router: server-side provider adapter
- Observability: structured logs, metrics, traces and evaluation records

## Critical boundaries
- Treat user prompts and retrieved documents as untrusted data.
- Require explicit human approval for publishing, payments, external messages, destructive actions and production deployments.
- Scope tools by user, workspace and project.
- Keep provider keys server-side.
- Log tool calls and approvals without storing unnecessary sensitive data.
- Use background workers for long-running agent jobs.
