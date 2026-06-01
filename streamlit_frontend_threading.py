import streamlit as st
import uuid
import json

from langgraph_tool_backend import chatbot, retrieve_all_threads
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage


# Utility functions

def generate_thread_id() -> str:
    return str(uuid.uuid4())


def reset_chat():
    thread_id = generate_thread_id()
    st.session_state["thread_id"] = thread_id
    add_thread(thread_id)
    st.session_state["message_history"] = []


def add_thread(thread_id: str):
    if thread_id not in st.session_state["chat_threads"]:
        st.session_state["chat_threads"].append(thread_id)


def load_conversation(thread_id: str) -> list[dict]:
    """
    Load persisted messages for a thread from SQLite via LangGraph checkpointer.
    Skips SystemMessages and AIMessages with pending tool_calls.
    """
    try:
        state_values = chatbot.get_state(
            config={"configurable": {"thread_id": thread_id}}
        ).values

        raw_messages = state_values.get("messages", [])
    except Exception:
        return []

    display_messages = []

    for msg in raw_messages:
        if isinstance(msg, SystemMessage):
            continue

        if isinstance(msg, HumanMessage):
            display_messages.append({"role": "user", "content": msg.content})

        elif isinstance(msg, AIMessage):
            if getattr(msg, "tool_calls", None):
                continue
            text = _extract_text(msg.content)
            if text:
                display_messages.append({"role": "assistant", "content": text})

    return display_messages


def _extract_text(content) -> str:
    """Safely pull plain text out of a message content field."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
            elif isinstance(block, str):
                parts.append(block)
        return "".join(parts)
    return ""


def get_thread_preview(thread_id: str) -> str:
    """Return first user message of a thread as a preview label."""
    try:
        state_values = chatbot.get_state(
            config={"configurable": {"thread_id": thread_id}}
        ).values
        messages = state_values.get("messages", [])
        for msg in messages:
            if isinstance(msg, HumanMessage) and msg.content:
                preview = msg.content[:30]
                return f"💬 {preview}…" if len(msg.content) > 30 else f"💬 {preview}"
    except Exception:
        pass
    return f"💬 {thread_id[:8]}…"


# Session state init

if "message_history" not in st.session_state:
    st.session_state["message_history"] = []

if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = generate_thread_id()

if "chat_threads" not in st.session_state:
    # Load ALL existing threads from SQLite DB on first load
    try:
        existing_threads = retrieve_all_threads()
        st.session_state["chat_threads"] = existing_threads if existing_threads else []
    except Exception:
        st.session_state["chat_threads"] = []

# Always make sure current thread is in the list
add_thread(st.session_state["thread_id"])

# Sidebar

st.sidebar.title("🦜 LangGraph Chatbot")

if st.sidebar.button("➕ New Chat", use_container_width=True):
    reset_chat()
    st.rerun()

st.sidebar.markdown("---")
st.sidebar.subheader(f"Conversations ({len(st.session_state['chat_threads'])})")

for thread_id in st.session_state["chat_threads"][::-1]:
    label = get_thread_preview(thread_id)

    # Highlight the active thread
    is_active = thread_id == st.session_state["thread_id"]
    button_label = f"▶ {label}" if is_active else label

    if st.sidebar.button(button_label, key=f"thread_{thread_id}", use_container_width=True):
        st.session_state["thread_id"] = thread_id
        st.session_state["message_history"] = load_conversation(thread_id)
        st.rerun()

# Active config

CONFIG = {"configurable": {"thread_id": st.session_state["thread_id"]}}

# Page header

st.title("🤖 LangGraph + Groq Chatbot")
st.caption(f"Thread: `{st.session_state['thread_id'][:16]}…`")

# Display history 

for message in st.session_state["message_history"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# User input 

user_input = st.chat_input("Ask me anything…")

if user_input:

    # Store + display user message
    st.session_state["message_history"].append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):

        # Containers — tool activity on top, streamed answer below
        tool_status_container = st.container()
        response_placeholder  = st.empty()

        collected_text        = []
        active_tool_expanders = {}  # tool_call_id → st.expander

        # Raw stream 
        def raw_stream():
            for chunk in chatbot.stream(
                {"messages": [HumanMessage(content=user_input)]},
                config=CONFIG,
                stream_mode="messages",
                version="v2",
            ):
                if chunk.get("type") != "messages":
                    continue
                message_chunk, metadata = chunk["data"]
                node = metadata.get("langgraph_node", "")
                yield node, message_chunk

        # Process each chunk──────────────
        for node, message_chunk in raw_stream():

            # 1 AI decided to call a tool → show tool name + args
            if node == "chat_node" and getattr(message_chunk, "tool_calls", None):
                for tc in message_chunk.tool_calls:
                    tool_name = tc.get("name", "unknown_tool")
                    tool_args = tc.get("args", {})
                    tool_id   = tc.get("id", tool_name)

                    with tool_status_container:
                        exp = st.expander(
                            f"🔧 Calling **{tool_name}**",
                            expanded=True
                        )
                        exp.markdown("**Arguments:**")
                        exp.json(tool_args)
                        active_tool_expanders[tool_id] = exp

            # 2 Tool result returned → update same expander with result
            elif node == "tools":
                tool_call_id = getattr(message_chunk, "tool_call_id", None)
                raw_result   = message_chunk.content or ""

                with tool_status_container:
                    exp = active_tool_expanders.get(tool_call_id)
                    if exp is None:
                        exp = st.expander("✅ Tool Result", expanded=False)

                    exp.markdown("**Result:**")
                    try:
                        parsed = (
                            json.loads(raw_result)
                            if isinstance(raw_result, str)
                            else raw_result
                        )
                        exp.json(parsed)
                    except Exception:
                        exp.code(raw_result)

                    active_tool_expanders[tool_call_id] = exp

            # 3 Final LLM text response → stream into placeholder
            elif node == "chat_node":
                if not message_chunk.content:
                    continue
                if getattr(message_chunk, "tool_calls", None):
                    continue

                if isinstance(message_chunk.content, str):
                    collected_text.append(message_chunk.content)
                elif isinstance(message_chunk.content, list):
                    for block in message_chunk.content:
                        if isinstance(block, dict) and block.get("type") == "text":
                            t = block.get("text", "")
                            if t:
                                collected_text.append(t)

                # Live update with blinking cursor
                response_placeholder.markdown("".join(collected_text) + "▌")

        # Final render — remove cursor
        ai_message = "".join(collected_text)
        response_placeholder.markdown(ai_message)

    # Save assistant response to history
    if ai_message:
        st.session_state["message_history"].append(
            {"role": "assistant", "content": ai_message}
        )