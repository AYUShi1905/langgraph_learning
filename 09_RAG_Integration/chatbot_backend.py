from typing import Annotated, TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

from langgraph.checkpoint.mongodb import MongoDBSaver

from langchain_groq import ChatGroq
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage

from pymongo import MongoClient
from dotenv import load_dotenv
import os

from tools import search_tool,calculator
from langgraph.prebuilt import ToolNode,tools_condition

load_dotenv()

# Database Connection
client = MongoClient(os.getenv("MONGO_URI"))
checkpointer = MongoDBSaver(client, "Langgraph_Chatbot", "checkpoints")

# Chatbot Logic
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

llm = ChatGroq(model="llama-3.1-8b-instant", api_key=os.getenv("GROQ_API_KEY"))

tools = [search_tool,calculator]  

llm_with_tools = llm.bind_tools(tools)

def chatbot_node(state: ChatState):

    response = llm_with_tools.invoke(state['messages'], config={"run_name": "Main_Chatbot_LLM"})
    return {"messages": [response]}

tool_node = ToolNode(tools)

graph = StateGraph(ChatState)
graph.add_node("chatbot", chatbot_node)
graph.add_node("tools",tool_node)

graph.add_edge(START, "chatbot")
graph.add_conditional_edges("chatbot",tools_condition)
graph.add_edge("tools","chatbot")

workflow = graph.compile(checkpointer=checkpointer)

# Helper Functions
def get_chat_title(thread_id: str):
    
    config = {"configurable": {"thread_id": f"title-{thread_id}"}}
    state = workflow.get_state(config)

    messages = state.values.get("messages", [])

    return messages[-1].content.strip() if messages else "New Chat"

def get_chat_history(thread_id: str):
    config = {"configurable": {"thread_id": thread_id}}
    state = workflow.get_state(config)

    messages = state.values.get("messages", [])
    
    history = []
    for msg in messages:
        role = {
            HumanMessage: "user",
            AIMessage: "ai",
        }.get(type(msg), "unknown")

        history.append({"role": role, "content": msg.content})
        
    return history

def get_all_threads():
    return [
        {"id": tid}
        for tid in {
            cp.config["configurable"]["thread_id"]
            for cp in checkpointer.list(None)
        }
        if not tid.startswith("title-")
    ]

def chat():
    print("Type 'quit', 'exit', or 'q' to stop.")
    config = {"configurable": {"thread_id": "1"}}
    
    while True:
        user_input = input("User: ")
        if user_input.lower() in ["quit", "exit", "q"]:
            break

        state = workflow.invoke(
            {"messages": [HumanMessage(content=user_input)]},
            config=config
        )
        print("\nBot:", state["messages"][-1].content)
        print("-" * 30)

if __name__ == "__main__":
    chat()
