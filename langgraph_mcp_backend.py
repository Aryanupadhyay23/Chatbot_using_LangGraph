from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_groq import ChatGroq
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.tools import tool, BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient
from dotenv import load_dotenv

import os
import aiosqlite
import requests
import asyncio
import threading

load_dotenv()

# Create a dedicated async event loop for background tasks
_ASYNC_LOOP = asyncio.new_event_loop()

# Start the async event loop in a separate daemon thread
_ASYNC_THREAD = threading.Thread(
    target=_ASYNC_LOOP.run_forever,
    daemon=True
)
_ASYNC_THREAD.start()


# Submit a coroutine to the background event loop
def _submit_async(coro):
    return asyncio.run_coroutine_threadsafe(coro, _ASYNC_LOOP)


# Run an async coroutine synchronously
def run_async(coro):
    return _submit_async(coro).result()


# Submit an async task without waiting for the result
def submit_async_task(coro):
    return _submit_async(coro)


# Load API keys from environment variables
groq_api_key = os.getenv("GROQ_API_KEY")
alpha_vantage_api = os.getenv("ALPHA_VANTAGE_API_KEY")

# Initialize Groq LLM
llm = ChatGroq(
    model="openai/gpt-oss-120b",
    api_key=groq_api_key,
    temperature=0
)

# Initialize DuckDuckGo search tool
search_tool = DuckDuckGoSearchRun(region="us-en")


# Tool to fetch stock prices from Alpha Vantage
@tool
def get_stock_price(symbol: str) -> dict:
    """
    Fetch latest stock price for a given symbol using Alpha Vantage.
    """
    url = (
        f"https://www.alphavantage.co/query"
        f"?function=GLOBAL_QUOTE"
        f"&symbol={symbol}"
        f"&apikey={alpha_vantage_api}"
    )

    try:
        r = requests.get(url, timeout=10)
        return r.json()
    except Exception as e:
        return {"error": str(e)}


# Configure MCP servers
client = MultiServerMCPClient(
    {
        "arith": {
            "transport": "stdio",
            "command": r"C:\Python311\python.exe",
            "args": [
                r"C:\Users\dell\OneDrive\Documents\Desktop\mcp-math-local-server\main.py"
            ],
        },
        "expense": {
            "transport": "streamable_http",
            "url": "https://expense-tracker-mcp-23.fastmcp.app/mcp",
            "headers": {
                "Authorization": f"Bearer {os.getenv('EXPENSE_TRACKER_KEY')}"
            }
        }
    }
)


# Load tools from all MCP servers
def load_mcp_tools() -> list[BaseTool]:
    try:
        return run_async(client.get_tools())
    except Exception:
        return []


# Fetch MCP tools during startup
mcp_tools = load_mcp_tools()

# Combine built-in tools and MCP tools
tools = [search_tool, get_stock_price, *mcp_tools]

# Bind tools to the LLM
llm_with_tools = llm.bind_tools(tools) if tools else llm


# Define graph state
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


# Main LLM node
async def chat_node(state: ChatState):
    messages = state["messages"]
    response = await llm_with_tools.ainvoke(messages)
    return {"messages": [response]}


# Create tool execution node
tool_node = ToolNode(tools) if tools else None


# Initialize async SQLite checkpointer
async def _init_checkpointer():
    conn = await aiosqlite.connect("chatbot.db")
    return AsyncSqliteSaver(conn)


# Create checkpointer instance
checkpointer = run_async(_init_checkpointer())

# Build LangGraph workflow
graph = StateGraph(ChatState)

graph.add_node("chat_node", chat_node)
graph.add_edge(START, "chat_node")

if tool_node:
    graph.add_node("tools", tool_node)
    graph.add_conditional_edges("chat_node", tools_condition)
    graph.add_edge("tools", "chat_node")
else:
    graph.add_edge("chat_node", END)

# Compile graph with checkpointing enabled
chatbot = graph.compile(checkpointer=checkpointer)


# Get all saved conversation thread IDs
async def _alist_threads():
    all_threads = set()

    async for checkpoint in checkpointer.alist(None):
        all_threads.add(
            checkpoint.config["configurable"]["thread_id"]
        )

    return list(all_threads)


# Return all thread IDs synchronously
def retrieve_all_threads():
    return run_async(_alist_threads())