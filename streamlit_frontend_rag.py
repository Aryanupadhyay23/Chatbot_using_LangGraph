import streamlit as st
import uuid
import json
import queue
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

# Import the logic safely from the backend file
from langgraph_rag_backend import (
    chatbot, 
    retrieve_all_threads, 
    submit_async_task, 
    ingest_pdf, 
    thread_document_metadata
)

# =========================== Utilities ===========================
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
    try:
        state_values = chatbot.get_state(config={"configurable": {"thread_id": thread_id}}).values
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
    try:
        state_values = chatbot.get_state(config={"configurable": {"thread_id": thread_id}}).values
        messages = state_values.get("messages", [])
        for msg in messages:
            if isinstance(msg, HumanMessage) and msg.content:
                preview = msg.content[:30]
                return f"💬 {preview}…" if len(msg.content) > 30 else f"💬 {preview}"
    except Exception:
        pass
    return f"💬 {thread_id[:8]}…"

# ======================= Session Initialization ===================
if "message_history" not in st.session_state:
    st.session_state["message_history"] = []
if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = generate_thread_id()
if "chat_threads" not in st.session_state:
    try:
        existing_threads = retrieve_all_threads()
        st.session_state["chat_threads"] = existing_threads if existing_threads else []
    except Exception:
        st.session_state["chat_threads"] = []
if "ingested_docs" not in st.session_state:
    st.session_state["ingested_docs"] = {}

add_thread(st.session_state["thread_id"])
thread_key = str(st.session_state["thread_id"])
thread_docs = st.session_state["ingested_docs"].setdefault(thread_key, {})

# ============================ Sidebar ============================
st.sidebar.title("🦜 LangGraph MCP + RAG")
st.sidebar.caption(f"**Thread:** `{thread_key[:16]}...`")

if st.sidebar.button("➕ New Chat", use_container_width=True):
    reset_chat()
    st.rerun()

st.sidebar.divider()

# PDF Upload Section
if thread_docs:
    latest_doc = list(thread_docs.values())[-1]
    st.sidebar.success(
        f"📄 Using `{latest_doc.get('filename')}`\n\n"
        f"*(Pages: {latest_doc.get('documents')})*"
    )
else:
    st.sidebar.info("No PDF indexed for this thread yet.")

uploaded_pdf = st.sidebar.file_uploader("Upload a PDF for this chat", type=["pdf"])
if uploaded_pdf:
    if uploaded_pdf.name in thread_docs:
        st.sidebar.info(f"`{uploaded_pdf.name}` already processed.")
    else:
        with st.sidebar.status("Indexing PDF…", expanded=True) as status_box:
            summary = ingest_pdf(
                pdf_bytes=uploaded_pdf.getvalue(),
                thread_id=thread_key,
                filename=uploaded_pdf.name,
            )
            thread_docs[uploaded_pdf.name] = summary
            status_box.update(label="✅ PDF indexed successfully", state="complete", expanded=False)
            st.rerun()

st.sidebar.divider()

# Conversation History
st.sidebar.subheader(f"Conversations ({len(st.session_state['chat_threads'])})")
for thread_id in st.session_state["chat_threads"][::-1]:
    label = get_thread_preview(thread_id)
    is_active = thread_id == st.session_state["thread_id"]
    button_label = f"▶ {label}" if is_active else label
    
    if st.sidebar.button(button_label, key=f"thread_{thread_id}", use_container_width=True):
        st.session_state["thread_id"] = thread_id
        st.session_state["message_history"] = load_conversation(thread_id)
        st.session_state["ingested_docs"].setdefault(thread_id, {})
        st.rerun()

# ============================ Main Layout ========================
st.title("🤖 Multi-Utility Agent")

# Active configuration for LangGraph
CONFIG = {"configurable": {"thread_id": st.session_state["thread_id"]}}

# Display Chat History
for message in st.session_state["message_history"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# User Input
user_input = st.chat_input("Ask about your document, math, stocks, or expenses...")

if user_input:
    st.session_state["message_history"].append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        tool_status_container = st.container()
        response_placeholder = st.empty()
        collected_text = []
        active_tool_expanders = {}

        def raw_stream():
            event_queue = queue.Queue()
            
            async def run_stream():
                try:
                    # Provide thread_id explicitly to the prompt so the model passes it to tools correctly
                    enriched_input = f"{user_input}\n\n[System Note: Your current thread_id for tool usage is '{thread_key}']"
                    
                    async for chunk in chatbot.astream(
                        {"messages": [HumanMessage(content=enriched_input)]},
                        config=CONFIG,
                        stream_mode="messages",
                    ):
                        event_queue.put(chunk)
                except Exception as exc:
                    event_queue.put(("error", exc))
                finally:
                    event_queue.put(None)
            
            submit_async_task(run_stream())
            
            while True:
                item = event_queue.get()
                if item is None:
                    break
                if isinstance(item, tuple) and item[0] == "error":
                    raise item[1]
                message_chunk, metadata = item
                node = metadata.get("langgraph_node", "")
                yield node, message_chunk

        for node, message_chunk in raw_stream():
            
            # AI tool call intention
            if node == "chat_node" and getattr(message_chunk, "tool_calls", None):
                for tc in message_chunk.tool_calls:
                    tool_name = tc.get("name", "unknown_tool")
                    tool_args = tc.get("args", {})
                    tool_id = tc.get("id", tool_name)
                    
                    with tool_status_container:
                        exp = st.expander(f"🔧 Calling **{tool_name}**", expanded=True)
                        exp.markdown("**Arguments:**")
                        exp.json(tool_args)
                        active_tool_expanders[tool_id] = exp
            
            # Tool result returned
            elif node == "tools":
                tool_call_id = getattr(message_chunk, "tool_call_id", None)
                raw_result = message_chunk.content or ""
                
                with tool_status_container:
                    exp = active_tool_expanders.get(tool_call_id)
                    if exp is None:
                        exp = st.expander("✅ Tool Result", expanded=False)
                    exp.markdown("**Result:**")
                    try:
                        parsed = json.loads(raw_result) if isinstance(raw_result, str) else raw_result
                        exp.json(parsed)
                    except Exception:
                        exp.text(raw_result[:1000] + ("..." if len(raw_result) > 1000 else "")) 
                    active_tool_expanders[tool_call_id] = exp
            
            # Final text response stream
            elif node == "chat_node":
                if not message_chunk.content or getattr(message_chunk, "tool_calls", None):
                    continue
                
                if isinstance(message_chunk.content, str):
                    collected_text.append(message_chunk.content)
                elif isinstance(message_chunk.content, list):
                    for block in message_chunk.content:
                        if isinstance(block, dict) and block.get("type") == "text":
                            t = block.get("text", "")
                            if t:
                                collected_text.append(t)
                
                response_placeholder.markdown("".join(collected_text) + "▌")
        
        # Final render
        ai_message = "".join(collected_text)
        response_placeholder.markdown(ai_message)

    # Save to history
    if ai_message:
        st.session_state["message_history"].append({"role": "assistant", "content": ai_message})
        st.rerun()