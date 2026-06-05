import streamlit as st
import uuid
from langchain_core.messages import HumanMessage
import chatbot_backend

# We define these locally to bypass potential import/caching issues with Streamlit

def get_app():
    return chatbot_backend.get_app()

def get_chat_history(thread_id):
    return chatbot_backend.get_chat_history(thread_id)

def get_all_threads():
    return chatbot_backend.get_all_threads()

def get_chat_title(thread_id):
    """Fetches the chat title from the backend, handling missing attribute gracefully."""
    if hasattr(chatbot_backend, 'get_chat_title'):
        return chatbot_backend.get_chat_title(thread_id)
    
    try:
        app = get_app()
        config = {"configurable": {"thread_id": f"title-{thread_id}"}}
        state = app.get_state(config)
        messages = state.values.get("messages", [])
        if messages:
            return messages[-1].content.strip()
    except Exception:
        pass
    return "New Chat"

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

def generate_chat_title_llm(chatbot, thread_id):

    messages = st.session_state.chat_data[thread_id]
    conversation = ""

    for msg in messages:
        if msg["role"] == "user":
            conversation += msg["content"] + "\n"

    prompt = f"""
    Generate a short meaningful chat title
    based on this conversation.

    Rules:
    - Max 5 words
    - No quotes
    - No punctuation
    - Make it specific

    Conversation:
    {conversation}
    """

    response = chatbot.invoke(
        {"messages": [HumanMessage(content=prompt)]},
        config={"configurable": {"thread_id": f"title-{thread_id}"}}
    )
    title = response["messages"][-1].content.strip()

    if not title:
        title = "New Chat"

    return title
# ---------------------------- Title -----------------------------

st.title("My Chatbot")

# ---------------------------- Session State -----------------------------

if "thread_id" not in st.session_state:
    st.session_state.thread_id = generate_thread_id()

if "chat_threads" not in st.session_state:
    threads = get_all_threads()
    st.session_state.chat_threads = [t["id"] for t in threads]

if "chat_data" not in st.session_state:
    st.session_state.chat_data = {}

add_threads(st.session_state.thread_id)

if st.session_state.thread_id not in st.session_state.chat_data:
    st.session_state.chat_data[st.session_state.thread_id] = get_chat_history(st.session_state.thread_id)

if "chat_titles" not in st.session_state:
    st.session_state.chat_titles = {tid: get_chat_title(tid) for tid in st.session_state.chat_threads}

# ---------------------------- Sidebar -----------------------------

st.sidebar.title("LangGraph Bot")

if st.sidebar.button("New Chat",use_container_width='stretch'):
    reset_chat()
    st.rerun()

st.sidebar.header("Recent Conversations")

for thread_id in st.session_state.chat_threads:

    title = st.session_state.chat_titles.get(thread_id,"New Chat")

    if st.sidebar.button(title, key=thread_id,use_container_width='stretch'):
        st.session_state.thread_id = thread_id
        st.rerun()

# ---------------------------- Show Messages -----------------------------

if st.session_state.thread_id not in st.session_state.chat_data:
    st.session_state.chat_data[st.session_state.thread_id] = get_chat_history(st.session_state.thread_id)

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

    message_count = len(st.session_state.chat_data[st.session_state.thread_id])

    if message_count <= 6:
        try:
            old_title = st.session_state.chat_titles.get(st.session_state.thread_id, "New Chat")
            title = generate_chat_title_llm(chatbot, st.session_state.thread_id)
            
            if title != old_title:
                st.session_state.chat_titles[st.session_state.thread_id] = title
                st.rerun()
        except Exception as e:
            st.error(f"Error generating title: {e}")
