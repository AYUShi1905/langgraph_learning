from typing import Annotated, TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

from langgraph.checkpoint.mongodb import MongoDBSaver

from langchain_groq import ChatGroq
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage

from pymongo import MongoClient
from dotenv import load_dotenv
import os

from langgraph.prebuilt import ToolNode,tools_condition
from langchain_core.tools import tool
from langchain_community.tools import DuckDuckGoSearchRun

load_dotenv()

# Database Connection
client = MongoClient(os.getenv("MONGO_URI"))
checkpointer = MongoDBSaver(client, "Langgraph_Chatbot", "checkpoints")

# Chatbot Logic
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

llm = ChatGroq(model="llama-3.1-8b-instant", api_key=os.getenv("GROQ_API_KEY"))

# Tools
search_tool = DuckDuckGoSearchRun(region='us-en')

@tool
def calculator(first_no : float,second_no : float,operation:str) -> dict:

    """
    Perform basic arithmetic operation on the given numbers and the supported operation are : add,sub,mul,div.
    """

    try:
        if operation == 'add':
            answer = first_no + second_no
        elif operation == 'sub':
            answer = first_no - second_no
        elif operation == 'mul':
            answer = first_no * second_no
        elif operation == 'div':
            if second_no == 0:
                print("Error : Number is not divisible by 0")
            else:
                answer = first_no / second_no
        else:
            print("Invalid Operation.")

        return {"first_no": first_no,"second_no":second_no,"operation":operation,"answer":answer}

    except Exception as e:
        return {"error" : str(e)}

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
