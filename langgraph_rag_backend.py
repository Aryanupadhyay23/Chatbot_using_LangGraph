import os
import json
import aiosqlite
import requests
import asyncio
import threading
import PyPDF2
import io
from typing import TypedDict, Annotated
from dotenv import load_dotenv

# ADDED ToolMessage import for sanitization
from langchain_core.messages import BaseMessage, ToolMessage 
from langchain_groq import ChatGroq
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.tools import tool, BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient

load_dotenv()

# =========================== Background Async Loop ===========================
_ASYNC_LOOP = asyncio.new_event_loop()

_ASYNC_THREAD = threading.Thread(
    target=_ASYNC_LOOP.run_forever,
    daemon=True
)
_ASYNC_THREAD.start()

def _submit_async(coro):
    return asyncio.run_coroutine_threadsafe(coro, _ASYNC_LOOP)

def run_async(coro):
    return _submit_async(coro).result()

def submit_async_task(coro):
    return _submit_async(coro)

# =========================== LLM & API Keys ===========================
groq_api_key = os.getenv("GROQ_API_KEY")
alpha_vantage_api = os.getenv("ALPHA_VANTAGE_API_KEY")

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    api_key=groq_api_key,
    temperature=0
)

# =========================== Tools (Search, Stock, PDF) ===========================
search_tool = DuckDuckGoSearchRun(region="us-en")

@tool
def get_stock_price(symbol: str) -> str:
    """Fetch latest stock price for a given symbol using Alpha Vantage."""
    url = (
        f"https://www.alphavantage.co/query"
        f"?function=GLOBAL_QUOTE"
        f"&symbol={symbol}"
        f"&apikey={alpha_vantage_api}"
    )
    try:
        r = requests.get(url, timeout=10)
        return json.dumps(r.json())
    except Exception as e:
        return json.dumps({"error": str(e)})

# PDF Document Storage
_DOCUMENT_STORE = {} 
_DOCUMENT_META = {}  

def ingest_pdf(pdf_bytes: bytes, thread_id: str, filename: str) -> dict:
    """Extracts text from PDF and stores it for the specific chat thread."""
    reader = PyPDF2.PdfReader(io.BytesIO(pdf_bytes))
    text = ""
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"
    
    _DOCUMENT_STORE[thread_id] = text
    
    meta = {
        "filename": filename,
        "documents": len(reader.pages),
        "chunks": len(text) // 1000 + 1 
    }
    _DOCUMENT_META[thread_id] = meta
    return meta

def thread_document_metadata(thread_id: str) -> dict:
    """Returns document metadata for a thread."""
    return _DOCUMENT_META.get(thread_id, {})

@tool
def query_document(query: str, thread_id: str) -> str:
    """
    Search the ingested PDF document for the current thread.
    Use this tool when the user asks questions about the uploaded PDF.
    """
    doc_text = _DOCUMENT_STORE.get(thread_id)
    if not doc_text:
        return "No document has been uploaded for this thread yet."
    
    snippet_length = 3000 
    return f"Here is the document content to answer the query '{query}':\n\n{doc_text[:snippet_length]}..."

# =========================== MCP Configuration ===========================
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

def load_mcp_tools() -> list[BaseTool]:
    try:
        return run_async(client.get_tools())
    except Exception:
        return []

mcp_tools = load_mcp_tools()

# Combine all tools
tools = [search_tool, get_stock_price, query_document, *mcp_tools]
llm_with_tools = llm.bind_tools(tools) if tools else llm

# =========================== LangGraph Workflow ===========================
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

async def chat_node(state: ChatState):
    messages = state["messages"]
    
    sanitized_messages = []
    
    # GROQ SANITIZATION: Intercept and fix any bad outputs from tools before they hit the LLM
    for msg in messages:
        if isinstance(msg, ToolMessage):
            content = msg.content
            
            # 1. Force dictionaries/lists to strings
            if not isinstance(content, str):
                content = json.dumps(content)
                
            # 2. Prevent completely empty strings or empty arrays which Groq rejects
            if not content.strip() or content in ['""', "[]", "{}"]:
                content = "Tool executed successfully, but returned no data/empty results."
                
            # Create a clean copy of the ToolMessage
            sanitized_messages.append(
                ToolMessage(content=content, name=msg.name, tool_call_id=msg.tool_call_id)
            )
        else:
            sanitized_messages.append(msg)
            
    response = await llm_with_tools.ainvoke(sanitized_messages)
    return {"messages": [response]}


tool_node = ToolNode(tools) if tools else None

async def _init_checkpointer():
    conn = await aiosqlite.connect("chatbot.db")
    return AsyncSqliteSaver(conn)

checkpointer = run_async(_init_checkpointer())

graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_edge(START, "chat_node")

if tool_node:
    graph.add_node("tools", tool_node)
    graph.add_conditional_edges("chat_node", tools_condition)
    graph.add_edge("tools", "chat_node")
else:
    graph.add_edge("chat_node", END)

chatbot = graph.compile(checkpointer=checkpointer)

# =========================== Thread Management ===========================
async def _alist_threads():
    all_threads = set()
    async for checkpoint in checkpointer.alist(None):
        all_threads.add(checkpoint.config["configurable"]["thread_id"])
    return list(all_threads)

def retrieve_all_threads():
    return run_async(_alist_threads())