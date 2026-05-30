import streamlit as st
from langgraph_backend import chatbot
from langchain_core.messages import HumanMessage

CONFIG = {
    "configurable": {
        "thread_id": "thread-1"
    }
}

# Session State
if "message_history" not in st.session_state:
    st.session_state["message_history"] = []

# Display previous messages
for message in st.session_state["message_history"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# User Input
user_input = st.chat_input("Type here")

if user_input:

    # Store and display user message
    st.session_state["message_history"].append(
        {
            "role": "user",
            "content": user_input
        }
    )

    with st.chat_message("user"):
        st.markdown(user_input)

    def stream_generator():
        for chunk in chatbot.stream(
            {"messages": [HumanMessage(content=user_input)]},
            config=CONFIG,
            stream_mode="messages",
            version="v2"
        ):

            if chunk["type"] == "messages":
                message_chunk, metadata = chunk["data"]

                if message_chunk.content:

                    for block in message_chunk.content:
                        if block.get("type") == "text":
                            yield block.get("text", "")

    # Stream assistant response
    with st.chat_message("assistant"):
        ai_message = st.write_stream(stream_generator())

    # Save assistant response
    st.session_state["message_history"].append(
        {
            "role": "assistant",
            "content": ai_message
        }
    )