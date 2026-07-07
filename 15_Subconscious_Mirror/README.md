# Project Proposal: Subconscious Mirror Persona

An AI-powered, privacy-first journal and conversational self-reflection partner.

---

## 1. Overview
Traditional journaling requires significant effort and provides little active feedback. The **Subconscious Mirror Persona** is a cognitive-partner system designed for low-friction voice/text journaling. It runs background analyses to catalog emotional sentiment, identify cognitive biases, extract themes, and construct an interactive, conversational "mirror" representing the user's subconscious mind.

```mermaid
graph TD
    A[User Raw Input: Voice/Text] --> B[FastAPI Backend]
    B --> C[Speech-to-Text Node]
    C --> D[Cognitive Analyzer Node]
    D -->|Extract Metadada| E[(MongoDB: Raw Logs & Tags)]
    D -->|Vector Embeddings| F[(Vector DB: Semantic Index)]
    G[Mirror Chat Interface] <-->|Retrieves History & Context| F
    G <-->|Loads Contextual Prompts| E
    G <-->|User Interaction| H((Conversational Partner))
```

---

## 2. Key Features

### A. Raw Voice-First Ingestion
*   **Low-Friction Log:** A button triggers microphone recording. The user records raw thoughts without worrying about grammar, structure, or formatting.
*   **Automatic Transcription:** The backend handles voice-to-text conversion and clean-up (removing stutters and filler words).

### B. Background Cognitive Analysis
Upon receipt of any log, the agent executes analytical pipelines to extract:
*   **Core Themes:** High-level categorization (e.g., *Job Satisfaction*, *Creative Blocks*, *Interpersonal Dynamics*, *Physical Health*).
*   **Cognitive Distortions:** Flagging common unhelpful thinking styles using Cognitive Behavioral Therapy (CBT) models, such as:
    *   *Catastrophizing* (expecting the worst-case scenario).
    *   *All-or-Nothing Thinking* (seeing things in black-and-white).
    *   *Mind Reading* (assuming you know what others think).
*   **Emotional Heatmap:** Tracking sentiment fluctuations over time (e.g., anxious, content, driven, fatigued).

### C. The "Subconscious Mirror" Chat
An interactive interface where the user chats with their own accumulated thoughts. The agent is primed with a system instruction to act as a supportive reflection of the user's subconscious.
*   **Semantic Memory Access:** Uses vector retrieval to search past entries and reference historical contexts matching the active conversation.
*   **Insights Engine:** Users can ask:
    *   *"What was my general attitude toward my career goals last quarter?"*
    *   *"Help me trace back when this feeling of burnout first started showing up in my logs."*
    *   *"Tell me two unrelated topics I've logged recently that seem to be connected."*

---

## 3. System Architecture & Tech Stack

The architecture is designed to support both local (private) and cloud deployments:

| Component | Technology | Description |
| :--- | :--- | :--- |
| **Frontend UI** | Streamlit or React | Lightweight interface for audio recording and chat history. |
| **API Server** | FastAPI | High-performance backend routing endpoints. |
| **Orchestrator** | LangGraph | State machine managing ingestion, analysis, and conversational memory. |
| **Text Embedding** | SentenceTransformers | Generates vector representation of journal entries locally. |
| **Vector DB** | ChromaDB / LanceDB | Locally stored, serverless vector search indexes. |
| **Primary Database** | SQLite or MongoDB | Stores raw entries, transcription text, and analytical metadata tags. |
| **Inference Engine** | Ollama (Local) or Groq / OpenAI | Serves local models (e.g., `Llama-3-8B`, `Mistral-7B`) or secure cloud LLMs. |

---

## 4. LangGraph Workflow Nodes

The system operates on two distinct graph flows: **Ingestion Graph** and **Reflection Chat Graph**.

### A. Ingestion Graph (Triggered on entry upload)
1.  **`transcribe_node`:** Converts audio file to text (using OpenAI Whisper or local equivalent).
2.  **`analyze_node`:** Runs LLM to classify sentiment, extract theme tags, and check for cognitive distortions.
3.  **`store_node`:** Saves raw text + metadata into the database.
4.  **`vectorize_node`:** Generates embeddings of the text and indexes them in the Vector DB.

### B. Reflection Chat Graph (Conversational interface)
1.  **`retrieve_context`:** Performs semantic search on the user's query against the Vector DB to find relevant past thoughts.
2.  **`generate_system_prompt`:** Builds a custom prompt injected with retrieved memories and current metadata patterns.
3.  **`mirror_chat_node`:** LLM processes the query and generates a response acting as the user's subconscious mirror.

---

## 5. Security & Privacy-First Guidelines

To guarantee complete privacy of highly sensitive journal data:

*   **Encryption at Rest:** All data stored in SQLite/MongoDB is encrypted using AES-256. The decryption key is derived from a user-supplied master password entered at login and never stored in the database.
*   **Fully Offline Capability:** Support running the entire stack locally using Ollama and local Whisper. No telemetry or network connections are required.
*   **PII Filtering:** Local sanitization checks are performed to ensure usernames, tokens, or locations are not sent to external APIs if cloud LLM endpoints are selected.

---

## 6. Phased Implementation Plan

### Phase 1: Command Line Interface & Local Storage (Week 1)
*   Set up a Python CLI to accept text inputs.
*   Configure local SQLite database and ChromaDB.
*   Integrate Ollama to analyze input text for sentiment, themes, and CBT distortions.

### Phase 2: Web Dashboard & Audio Recording (Week 2)
*   Build a simple Streamlit interface with a voice recording widget.
*   Implement backend audio file reception and transcription (using Whisper).
*   Add visual graphs (charts tracking mood changes and theme counts over time).

### Phase 3: Conversational Memory & Vector Retrieval (Week 3)
*   Establish the LangGraph reflection loop.
*   Enable the semantic retriever to pull 3-5 relevant historical logs matching the user's chat query.
*   Tune the system prompt to make the "Mirror" persona engaging, non-judgmental, and highly reflective.

### Phase 4: Security Hardening (Week 4)
*   Add AES-256 encryption on database files.
*   Verify the fully offline mode runs smoothly on local hardware.
