import streamlit as st
import uuid
from langchain_core.messages import HumanMessage
from chatbot_backend import workflow, get_chat_history, get_all_threads, get_chat_title

# ------------------------------ Utility functions -------------------------------------

def generate_thread_id():
    return str(uuid.uuid4())

def reset_chat():

    new_thread = generate_thread_id()
    st.session_state.thread_id = new_thread

    if new_thread not in st.session_state.chat_threads:
        st.session_state.chat_threads.insert(0, new_thread)

    st.session_state.chat_data[new_thread] = []

def generate_title_llm(thread_id):

    messages = st.session_state.chat_data[thread_id]

    conversation = "\n".join([m["content"] for m in messages if m["role"] == "user"])

    prompt = f"Generate a short (max 5 words), specific title for this conversation:\n{conversation}"
    
    response = workflow.invoke(
        {"messages": [HumanMessage(content=prompt)]},
        config={"configurable": {"thread_id": f"title-{thread_id}"}}
    )
    return response["messages"][-1].content.strip() or "New Chat"

# ------------------------------------session -------------------------------------

st.title("My Chatbot")

if "thread_id" not in st.session_state:
    st.session_state.thread_id = generate_thread_id()

if "chat_threads" not in st.session_state:
    st.session_state.chat_threads = [t["id"] for t in get_all_threads()]

if "chat_data" not in st.session_state:
    st.session_state.chat_data = {}

if "chat_titles" not in st.session_state:
    st.session_state.chat_titles = {tid: get_chat_title(tid) for tid in st.session_state.chat_threads}

if st.session_state.thread_id not in st.session_state.chat_threads:
    st.session_state.chat_threads.insert(0, st.session_state.thread_id)

if st.session_state.thread_id not in st.session_state.chat_data:
    st.session_state.chat_data[st.session_state.thread_id] = get_chat_history(st.session_state.thread_id)

# ------------------------------ Sidebar ------------------------------------------

st.sidebar.title("LangGraph Bot")

if st.sidebar.button("New Chat", use_container_width=True):
    reset_chat()
    st.rerun()

st.sidebar.header("Recent Conversations")

for tid in st.session_state.chat_threads:

    title = st.session_state.chat_titles.get(tid, "Untitled")

    if st.sidebar.button(title, key=tid, use_container_width=True):
        st.session_state.thread_id = tid
        st.rerun()

# --------------------------- Chat Interface -------------------------------------

for msg in st.session_state.chat_data[st.session_state.thread_id]:

    with st.chat_message(msg["role"]):
        st.write(msg["content"])

user_text = st.chat_input("Type your message...")

if user_text:
    with st.chat_message("user"):
        st.write(user_text)
    
    st.session_state.chat_data[st.session_state.thread_id].append({
        "role": "user", 
        "content": user_text})

    def stream_response():
        chat_title =st.session_state.chat_titles.get(st.session_state.thread_id, "New Chat")
        config = {
            "configurable": {"thread_id": st.session_state.thread_id},
            "run_name": "Chat_runs",
            "metadata": {"thread_id": st.session_state.thread_id},
        }

        for chunk, metadata in workflow.stream(
            {"messages": [HumanMessage(content=user_text)]},
            config=config,
            stream_mode="messages"
        ):
            if metadata["langgraph_node"] == "chatbot":
                yield chunk.content

    with st.chat_message("assistant"):
        ai_answer = st.write_stream(stream_response())

    st.session_state.chat_data[st.session_state.thread_id].append({"role": "assistant", "content": ai_answer})

    if len(st.session_state.chat_data[st.session_state.thread_id]) <= 6:
        try:
            new_title = generate_title_llm(st.session_state.thread_id)

            if new_title != st.session_state.chat_titles.get(st.session_state.thread_id):
                st.session_state.chat_titles[st.session_state.thread_id] = new_title
                st.rerun()

        except Exception:
            pass
