from typing import Annotated, TypedDict, Literal
from langgraph.graph import StateGraph, START, END
from dotenv import load_dotenv
import os

from langchain_groq import ChatGroq
from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.graph.message import add_messages

from langgraph.checkpoint.memory import MemorySaver

load_dotenv()

class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

llm = ChatGroq(model="llama-3.1-8b-instant", api_key=os.getenv("GROQ_API_KEY"))

def chatbot_node(state: ChatState):
    messages = state['messages']
    res = llm.invoke(messages)
    return {"messages": [res]}

memory = MemorySaver()
graph = StateGraph(ChatState)
graph.add_node("chatbot", chatbot_node)
graph.add_edge(START, "chatbot")
graph.add_edge("chatbot", END)

workflow = graph.compile(checkpointer=memory)

def get_app():
    return workflow

def chat():
    print("type 'quit', 'exit', or 'q' to stop the chat.\n")
    
    config = {"configurable": {"thread_id": "1"}}
    
    while True:
        user_input = input("User: ")

        if user_input.lower() in ["quit", "exit", "q"]:
            print("Bot: Goodbye!")
            break
        
        state = workflow.invoke({"messages": [HumanMessage(content=user_input)]}, config)
        
        print(f"\nUser: {user_input}")
        print("Bot:", state["messages"][-1].content)
        print("-" * 30)

if __name__ == "__main__":
    chat()
