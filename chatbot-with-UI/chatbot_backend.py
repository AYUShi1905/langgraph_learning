from typing import Annotated, TypedDict, Literal
from langgraph.graph import StateGraph, START, END
from dotenv import load_dotenv
import os

from langchain_groq import ChatGroq
from langchain_core.messages import BaseMessage, HumanMessage,AIMessage
from langgraph.graph.message import add_messages

from langgraph.checkpoint.memory import MemorySaver

from langgraph.checkpoint.mongodb import MongoDBSaver
from pymongo import MongoClient


load_dotenv()

# --------------------DB connection-----------------------------------------------

client = MongoClient(os.getenv("MONGO_URI"))
db_name = client["Langgraph_Chatbot"]
collection_name = db_name["checkpoints"]

print("Database connected successfully")




# -----------------------Chatbot-Logic------------------------------------

class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

llm = ChatGroq(model="llama-3.1-8b-instant", api_key=os.getenv("GROQ_API_KEY"))

def chatbot_node(state: ChatState):
    messages = state['messages']
    res = llm.invoke(messages)
    return {"messages": [res]}

checkpointer = MongoDBSaver(
    client=client,
    db_name="Langgraph_Chatbot",
    collection_name= 'checkpoints'

)

graph = StateGraph(ChatState)
graph.add_node("chatbot", chatbot_node)
graph.add_edge(START, "chatbot")
graph.add_edge("chatbot", END)

workflow = graph.compile(checkpointer=checkpointer)

def get_app():
    return workflow

def get_chat_title(thread_id: str):
    config = {"configurable": {"thread_id": f"title-{thread_id}"}}
    state = workflow.get_state(config)
    messages = state.values.get("messages", [])
    if messages:
        return messages[-1].content.strip()
    return "New Chat"

def get_chat_history(thread_id: str):

    config = {"configurable": {"thread_id": thread_id}}

    state = workflow.get_state(config)

    messages = state.values.get("messages", [])

    history = []

    for msg in messages:

        if isinstance(msg, HumanMessage):
            role = "user"
        elif isinstance(msg, AIMessage):
            role = "ai"
        else:
            role = "unknown"

        history.append({
            "role": role,
            "content": msg.content
        })

    return history

def get_all_threads():

    thread_ids = set()

    for checkpoint in checkpointer.list(None):

        thread_id = checkpoint.config["configurable"]["thread_id"]
        if not thread_id.startswith("title-"):
            thread_ids.add(thread_id)

    return [{"id": tid} for tid in thread_ids]

def chat():
    print("type 'quit', 'exit', or 'q' to stop the chat.\n")
    
    thread_id = "1"
    config = {"configurable": {"thread_id": thread_id}}
    
    while True:

        user_input = input("User: ")

        if user_input.lower() in ["quit", "exit", "q"]:
            print("Bot: Goodbye!")
            break

        state = workflow.invoke(
            {"messages": [HumanMessage(content=user_input)]},
            config=config
        )

        print("\nBot:", state["messages"][-1].content)
        print("-" * 30)

if __name__ == "__main__":
    chat()
