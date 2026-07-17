# Ollama LangGraph Research Agent

This project is a LangGraph research agent powered by a local Ollama model, with optional Tavily live web search.

## Project Structure

```text
ollama-langgraph-research-agent/
|-- src/research_agent/  # core agent graph and API server code
|-- agents/              # individual agent definitions
|-- tools/               # custom tools used by agents
|-- prompts/             # prompt templates
|-- config/              # non-secret config files
|-- data/                # sample or test data only
|-- notebooks/           # exploration notebooks
|-- tests/               # automated tests
|-- docs/                # project documentation
|-- requirements.txt
|-- requirements-server.txt
|-- README.md
`-- .gitignore
```

## Environment

Create a local `.env` file from `.env.example`:

```powershell
Copy-Item .env.example .env
```

Supported values:

```env
OLLAMA_MODEL=llama3.1:8b
OLLAMA_BASE_URL=http://localhost:11434
TAVILY_API_KEY=
```

`TAVILY_API_KEY` is optional. With it, the agent performs live web search. Without it, the agent runs locally with the Ollama model's built-in knowledge.

## Start Ollama

Install Ollama, then pull and serve a model:

```powershell
ollama pull llama3.1:8b
ollama serve
```

Ollama usually runs at:

```text
http://localhost:11434
```

## Install Dependencies

```powershell
cd C:\Users\User\ollama-langgraph-research-agent
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

For the API server, also install:

```powershell
pip install -r requirements-server.txt
```

## Run The Agent

```powershell
$env:PYTHONPATH = "src"
python -m research_agent.agent
```

## Run The API Server

```powershell
$env:PYTHONPATH = "src"
python -m research_agent.server
```

Then open:

```text
http://localhost:8000/research/playground
```

## Useful Ollama Commands

```powershell
ollama list
ollama pull llama3.1:8b
ollama run llama3.1:8b
```
