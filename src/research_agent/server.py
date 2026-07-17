"""Serve the Ollama research agent as a REST API."""

from fastapi import FastAPI
from langserve import add_routes

from research_agent.agent import agent_with_memory

app = FastAPI(
    title="Ollama Research Agent API",
    description="AI research agent powered by LangGraph, Ollama, and optional Tavily search.",
    version="1.0.0",
)

add_routes(app, agent_with_memory, path="/research")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
