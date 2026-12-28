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
def get_meeting_participants(state: State):
    participants = state["participants"]
    return participants


def get_meeting_topics(state: State):
    topics = state["topics"]
    return topics


def get_action_items(state: State):
    action_items = state["action_items"]
    return action_items


def get_meeting_minutes(state: State):
    minutes = state["minutes"]
    return minutes


def get_meeting_summary(state: State):
    summary = state["summary"]
    return summary


# 4. Add nodes to the graph
graph.add_node("participants", get_meeting_participants)
graph.add_node("topics", get_meeting_topics)
graph.add_node("action_items", get_action_items)
graph.add_node("minutes", get_meeting_minutes)
graph.add_node("summary", get_meeting_summary)

# 5. Connect nodes in sequence
graph.add_edge(START, "participants")
graph.add_edge("participants", "topics")
graph.add_edge("topics", "action_items")
graph.add_edge("action_items", "minutes")
graph.add_edge("minutes", "summary")
graph.add_edge("summary", END)

# 6. Compile graph
compiled_graph = graph.compile()

# 7. Initialize the graph with its initial state
initial_state = State(
    notes="", participants=[], topics=[], action_items=[], minutes="", summary=""
)

res = compiled_graph.invoke(initial_state)
print(res)
