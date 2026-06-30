# AI Email Assistant - Project Overview

This project is an automated AI-driven Email Assistant built with **LangGraph** (agent state machine) and **FastAPI** (REST API backend), using **MongoDB** for session persistence.

## Features
1. **Unread Email Fetching:** Automatically scans Gmail inbox via secure IMAP.
2. **AI Summarization:** Summarizes email bodies exceeding 250 words using Groq (Llama-3.1).
3. **Context-Aware Drafting:** Generates replies personalized to the recipient's first name, signed off as the user, and with zero placeholders.
4. **State Persistence:** Preserves conversational states using a MongoDB cloud cluster, enabling stateless web service operation.
5. **Human-in-the-Loop Send:** Requires explicit user approval before triggering SMTP to send threaded replies.

## Directory Structure
- `app/`: Source code package.
  - `utils.py`: Secure IMAP (read) & SMTP (send) client configurations.
  - `backend.py`: LangGraph workflow, nodes, and router setup.
  - `api.py`: FastAPI server configuration and routing endpoints.
- `notebooks/`: Playgrounds for step-by-step interactive runs.
- `docs/`: Coding standards and architecture overviews.
- `main.py`: Root entry point to launch the Uvicorn web server.
