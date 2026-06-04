import streamlit as st
from langchain_core.messages import HumanMessage
from simple_chatbot import get_app
import uuid

# ---------------------------- Utility Functions -----------------------------

def generate_thread_id():
    return str(uuid.uuid4())

def add_threads(thread_id):
    if thread_id not in st.session_state.chat_threads:
        st.session_state.chat_threads.insert(0, thread_id)

def reset_chat():

    new_thread = generate_thread_id()

    st.session_state.thread_id = new_thread

    add_threads(new_thread)

    st.session_state.chat_data[new_thread] = []

# ---------------------------- Title -----------------------------

st.title("My Chatbot")

# ---------------------------- Session State -----------------------------

if "thread_id" not in st.session_state:
    st.session_state.thread_id = generate_thread_id()

if "chat_threads" not in st.session_state:
    st.session_state.chat_threads = []

if "chat_data" not in st.session_state:
    st.session_state.chat_data = {}

add_threads(st.session_state.thread_id)

if st.session_state.thread_id not in st.session_state.chat_data:
    st.session_state.chat_data[st.session_state.thread_id] = []

# ---------------------------- Sidebar -----------------------------

st.sidebar.title("LangGraph Bot")

if st.sidebar.button("New Chat"):
    reset_chat()

st.sidebar.header("Recent Conversations")

for thread_id in st.session_state.chat_threads:

    if st.sidebar.button(str(thread_id)):
        st.session_state.thread_id = thread_id

# ---------------------------- Show Messages -----------------------------

for msg in st.session_state.chat_data[st.session_state.thread_id]:

    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# ---------------------------- Chat Input -----------------------------

user_text = st.chat_input("Type your message here...")

if user_text:

    with st.chat_message("user"):
        st.write(user_text)

    st.session_state.chat_data[st.session_state.thread_id].append(
        {
            "role": "user",
            "content": user_text
        }
    )

    chatbot = get_app()

    config = {"configurable": {"thread_id": st.session_state.thread_id}
    }

    def stream_generator():

        for chunk, metadata in chatbot.stream(
            {"messages": [HumanMessage(content=user_text)]},
            config=config,
            stream_mode="messages"
        ):

            if metadata["langgraph_node"] == "chatbot":
                yield chunk.content

    with st.chat_message("assistant"):

        ai_answer = st.write_stream(stream_generator())

    st.session_state.chat_data[st.session_state.thread_id].append(
        {
            "role": "assistant",
            "content": ai_answer
        }
    )