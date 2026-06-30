# Codebase Standards

All code written within this project must strictly adhere to the following standards:

## 1. File Structure & Imports
- Group imports in three distinct blocks separated by a blank line:
  1. Standard library imports (e.g., `os`, `sys`, `re`).
  2. Third-party package imports (e.g., `fastapi`, `langgraph`, `dotenv`).
  3. Local module imports (e.g., `from app.utils import ...`).
- Always load env variables at the absolute top of the file using `load_dotenv(find_dotenv())`.

## 2. Functions & Type Hints
- Every function must have explicit type hints for both parameters and return values.
- Every function must include a clear, multiline docstring describing the purpose, arguments, and return values.

## 3. Logging Rules
- Do not use print statements. Always use the standard `logging` library.
- Configure logging in each module: `logger = logging.getLogger("email_agent.<module_name>")`.
- Log the initialization, entry into each node, critical decisions, and errors (with `exc_info=True` for exceptions).

## 4. LangGraph Nodes & State
- State structures must inherit from `TypedDict` and specify explicit types for every key.
- Router functions must return a strict `Literal` type of next node actions.
