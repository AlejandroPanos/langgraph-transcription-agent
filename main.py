from dotenv import load_dotenv
from typing import TypedDict, List
from langgraph.graph import StateGraph, START, END
from langchain_openai import ChatOpenAI
import openai
from tkinter import filedialog

load_dotenv()


# 1. Define the global state
class State(TypedDict):
    notes: str  # Original input text
    participants: List[str]  # Identified participants
    topics: List[str]  # Main topics
    action_items: List[str]  # Action items and owners
    minutes: str  # Formal meeting minutes
    summary: str  # Executive summary


# 2. Initialize the state graph
graph = StateGraph(State)

# 3. Define the node functions

# 4. Add nodes to the graph

# 5. Connect nodes in sequence

# 6. Add nodes to the graph

# 7. Initialize the graph with its initial state
