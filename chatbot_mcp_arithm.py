from typing import TypedDict, Annotated

from dotenv import load_dotenv

from langgraph.graph import StateGraph, START
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from langchain_core.messages import BaseMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool

from langchain_groq import ChatGroq
import os
import asyncio
from langchain_mcp_adapters.client import MultiServerMCPClient

# Load environment variables
load_dotenv()

groq_api_key = os.getenv("GROQ_API_KEY")

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    api_key=groq_api_key,
)

# MCP client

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
            },
        },
    }
)


# State
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


async def build_graph():

    tools = await client.get_tools()

    # Print all discovered tools
    print("\n" + "=" * 60)
    print("TOOLS DISCOVERED FROM MCP SERVERS")
    print("=" * 60)

    for idx, tool in enumerate(tools, start=1):
        print(f"\n[{idx}] Tool Name : {tool.name}")

        if hasattr(tool, "description"):
            print(f"    Description : {tool.description}")

    print("\nTotal Tools:", len(tools))
    print("=" * 60 + "\n")

    llm_with_tools = llm.bind_tools(tools)

    async def chat_node(state: ChatState):
            messages = state["messages"]
            
            # Intercept and sanitize messages for Groq's strict API
            safe_messages = []
            for msg in messages:
                if msg.type == "tool":
                    # If content is a list, dict, or empty, convert it to a string.
                    # If it's completely empty, provide a safe fallback string.
                    if not msg.content or (isinstance(msg.content, list) and len(msg.content) == 0):
                        safe_content = "[]" 
                    elif not isinstance(msg.content, str):
                        safe_content = str(msg.content)
                    else:
                        safe_content = msg.content
                    
                    # Rebuild the ToolMessage to avoid Pydantic immutability errors
                    safe_messages.append(
                        ToolMessage(
                            content=safe_content,
                            name=msg.name,
                            tool_call_id=msg.tool_call_id
                        )
                    )
                else:
                    safe_messages.append(msg)

            # Pass the sanitized messages to the LLM
            response = await llm_with_tools.ainvoke(safe_messages)

            return {"messages": [response]}

    tool_node = ToolNode(tools)

    graph = StateGraph(ChatState)

    graph.add_node("chat_node", chat_node)
    graph.add_node("tools", tool_node)

    graph.add_edge(START, "chat_node")

    graph.add_conditional_edges(
        "chat_node",
        tools_condition
    )

    graph.add_edge(
        "tools",
        "chat_node"
    )

    chatbot = graph.compile()

    return chatbot


async def main():
    chatbot = await build_graph()

    result = await chatbot.ainvoke({"messages": [HumanMessage(content="list down my all expenses")]})
    print(result["messages"][-1].content)

if __name__ == "__main__":
    asyncio.run(main())

