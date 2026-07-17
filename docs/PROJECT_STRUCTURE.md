# Project Structure

The repository is organized by responsibility:

- `src/research_agent/`: core LangGraph workflow, state, and API server entrypoint.
- `agents/`: individual agent definitions when the project grows beyond one graph.
- `tools/`: custom callable tools used by the agent.
- `prompts/`: reusable prompt templates.
- `config/`: non-secret YAML or JSON configuration.
- `data/`: sample and test data only.
- `notebooks/`: exploratory analysis notebooks.
- `tests/`: automated tests.
- `docs/`: documentation and setup notes.

Secrets belong in `.env`, which is intentionally excluded from Git.
