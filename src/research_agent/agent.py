"""Research agent built with LangGraph and Ollama."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Annotated, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from tavily import TavilyClient

PROJECT_ROOT = Path(__file__).resolve().parents[2]

load_dotenv(PROJECT_ROOT / ".env")


class ResearchState(TypedDict):
    """The agent's working memory."""

    messages: Annotated[list, add_messages]
    research_topic: str
    search_queries: list[str]
    sources: list[dict]
    analysis: str
    final_report: str
    iteration: int
    max_iterations: int


llm = ChatOllama(
    model=os.getenv("OLLAMA_MODEL", "llama3.1:8b"),
    base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
    temperature=0.1,
)

tavily_api_key = os.getenv("TAVILY_API_KEY")
tavily = TavilyClient(api_key=tavily_api_key) if tavily_api_key else None


def generate_queries(state: ResearchState) -> dict:
    """Turn the research topic into specific search queries."""
    topic = state["research_topic"]
    iteration = state.get("iteration", 0)
    existing_info = state.get("analysis", "")

    prompt = [
        SystemMessage(
            content=(
                "You are a research assistant. Generate 3 specific, diverse "
                "search queries about the given topic. Return only the queries, "
                "one per line. No numbering, no extra text."
            )
        ),
        HumanMessage(
            content=(
                f"Research topic: {topic}\n"
                f"Iteration: {iteration}\n\n"
                f"Already known:\n{existing_info}\n\n"
                "Generate queries that fill knowledge gaps."
            )
        ),
    ]
    response = llm.invoke(prompt)

    new_queries = [
        query.strip(" -\t")
        for query in response.content.strip().split("\n")
        if query.strip()
    ][:3]

    return {
        "search_queries": state.get("search_queries", []) + new_queries,
        "messages": [response],
    }


def search_web(state: ResearchState) -> dict:
    """Execute search queries and collect results."""
    all_results = list(state.get("sources", []))
    recent_queries = state.get("search_queries", [])[-3:]

    if tavily is None:
        return {
            "sources": [
                {
                    "title": "Local Ollama model knowledge",
                    "url": "local://ollama",
                    "content": (
                        "No TAVILY_API_KEY was configured, so no live web search was "
                        "performed. The agent will continue using the local Ollama "
                        "model's built-in knowledge."
                    ),
                    "query": ", ".join(recent_queries),
                }
            ]
        }

    for query in recent_queries:
        try:
            response = tavily.search(
                query=query,
                max_results=3,
                include_raw_content=False,
            )

            for result in response.get("results", []):
                result_url = result.get("url")
                if result_url and not any(item.get("url") == result_url for item in all_results):
                    all_results.append(
                        {
                            "title": result.get("title", ""),
                            "url": result_url,
                            "content": result.get("content", ""),
                            "query": query,
                        }
                    )
        except Exception as exc:
            print(f"Search failed for {query!r}: {exc}")

    return {"sources": all_results}


def analyze_results(state: ResearchState) -> dict:
    """Analyze search results and decide whether we have enough information."""
    sources = state.get("sources", [])

    if not sources:
        return {
            "analysis": "No search results found. Need to try different queries.",
            "iteration": state.get("iteration", 0) + 1,
        }

    source_text = format_sources(sources)

    response = llm.invoke(
        [
            SystemMessage(
                content=(
                    "You are a research analyst. Analyze the search results about "
                    "the topic. Provide key findings, facts that need citation, "
                    "confidence level as low/medium/high, and any gaps that still "
                    "need more research. Be specific and cite source numbers."
                )
            ),
            HumanMessage(
                content=(
                    f"Topic: {state['research_topic']}\n\n"
                    f"Sources:\n{source_text}"
                )
            ),
        ]
    )

    return {
        "analysis": response.content,
        "iteration": state.get("iteration", 0) + 1,
        "messages": [response],
    }


def write_report(state: ResearchState) -> dict:
    """Write a structured research report from the final analysis."""
    source_text = format_sources(state.get("sources", []))

    response = llm.invoke(
        [
            SystemMessage(
                content=(
                    "You are a research writer. Write a clear, well-structured "
                    "research report based on the analysis and sources provided. "
                    "Include an executive summary, key findings with citations "
                    "like [1] and [2], conclusions, and a source list. Write for "
                    "a technical audience. Be factual and specific."
                )
            ),
            HumanMessage(
                content=(
                    f"Topic: {state['research_topic']}\n\n"
                    f"Analysis:\n{state.get('analysis', '')}\n\n"
                    f"Sources:\n{source_text}"
                )
            ),
        ]
    )

    return {
        "final_report": response.content,
        "messages": [response],
    }


def should_continue_research(state: ResearchState) -> str:
    """Decide whether to keep researching or write the final report."""
    iteration = state.get("iteration", 0)
    max_iterations = state.get("max_iterations", 3)
    analysis = state.get("analysis", "").lower()

    if iteration >= max_iterations:
        return "write_report"

    needs_more = [
        "low confidence",
        "significant gaps",
        "need more",
        "needs more",
        "insufficient",
        "no search results",
    ]
    if any(phrase in analysis for phrase in needs_more):
        return "generate_queries"

    return "write_report"


def format_sources(sources: list[dict]) -> str:
    """Format source dictionaries for the model."""
    lines = []
    for index, source in enumerate(sources, 1):
        lines.append(
            "\n".join(
                [
                    f"[{index}] {source.get('title', 'Untitled')}",
                    f"URL: {source.get('url', '')}",
                    f"Query: {source.get('query', '')}",
                    f"Content: {source.get('content', '')}",
                ]
            )
        )
    return "\n\n".join(lines)


workflow = StateGraph(ResearchState)

workflow.add_node("generate_queries", generate_queries)
workflow.add_node("search_web", search_web)
workflow.add_node("analyze_results", analyze_results)
workflow.add_node("write_report", write_report)

workflow.add_edge(START, "generate_queries")
workflow.add_edge("generate_queries", "search_web")
workflow.add_edge("search_web", "analyze_results")
workflow.add_conditional_edges(
    "analyze_results",
    should_continue_research,
    {
        "generate_queries": "generate_queries",
        "write_report": "write_report",
    },
)
workflow.add_edge("write_report", END)

memory = InMemorySaver()
agent_with_memory = workflow.compile(checkpointer=memory)


def run_agent(topic: str) -> str:
    """Run the agent and return the final report."""
    initial_state: ResearchState = {
        "research_topic": topic,
        "messages": [],
        "search_queries": [],
        "sources": [],
        "analysis": "",
        "final_report": "",
        "iteration": 0,
        "max_iterations": 3,
    }
    config = {"configurable": {"thread_id": "session-001"}}

    final_report = ""
    for event in agent_with_memory.stream(initial_state, config=config):
        for node_name, output in event.items():
            print(f"\nNode: {node_name}")

            if node_name == "generate_queries" and "search_queries" in output:
                print(f"Queries: {output['search_queries'][-3:]}")
            elif node_name == "search_web" and "sources" in output:
                print(f"Found {len(output['sources'])} total sources")
            elif node_name == "analyze_results" and "analysis" in output:
                print(f"Analysis preview: {output['analysis'][:220]}...")
            elif node_name == "write_report" and "final_report" in output:
                final_report = output["final_report"]
                print("\n" + "=" * 70)
                print("RESEARCH REPORT")
                print("=" * 70)
                print(final_report)

    return final_report


if __name__ == "__main__":
    print("=" * 60)
    print("Ollama LangGraph Research Agent")
    print("=" * 60)

    user_topic = input("Enter a research topic: ").strip()
    if not user_topic:
        user_topic = "How are companies using AI agents in production in 2026?"

    print(f"\nResearching: {user_topic}")
    print("-" * 60)
    try:
        run_agent(user_topic)
        print("\nResearch complete.")
    except Exception as exc:
        message = str(exc)
        if "Connection refused" in message or "Failed to connect" in message:
            raise SystemExit(
                "Could not connect to Ollama. Start Ollama, pull the model in .env, "
                "and confirm it is available at http://localhost:11434."
            ) from None
        raise
