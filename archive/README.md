# archive/

Step-by-step build scripts, not used by the app.

These are the standalone prototypes AgentMind grew out of (a minimal LangGraph
pipeline, agentic RAG, a multi-tool agent, Corrective RAG, Self-RAG, LangSmith
tracing, a FastAPI wrapper, terminal streaming) plus the MLflow UI launcher.
The live API (`api.py`), the Docker image and the tests do not import anything
from this folder.

They were written to run from the repository root (they resolve `papers/` and
`chroma_db_*` relative to their own location), so copy a script back to the root
if you want to run it.
