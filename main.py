from dotenv import load_dotenv
from typing import TypedDict, List, Annotated
from langgraph.graph import StateGraph, START, END
from langchain_openai import ChatOpenAI
import os
import openai
from tkinter import Tk, filedialog
from operator import add

load_dotenv()

# LLM
llm = ChatOpenAI(model="gpt-6-luna")


# 1. Define the global state
class State(TypedDict):
    notes: str  # Original input text
    participants: List[str]  # Identified participants
    topics: List[str]  # Main topics
    action_items: List[str]  # Action items and owners
    minutes: str  # Formal meeting minutes
    summary: str  # Executive summary
    logs: Annotated[list[str], add]  # Log of all actions performed on the state


# 2. Define the node functions
def get_meeting_participants(state: State):
    """Extract the list of meeting participants from the state."""
    prompt = f"""
    Extract ONLY the list of meeting participants from the following notes:

    {state['notes']}

    Return only the list of participants separated by commas. 
    Example: Alice, Bob, Charlie
    """
    response = llm.invoke(prompt)
    participants = [p.strip() for p in response.content.split(",") if p.strip()]

    print(f"Extracted participants: {participants}")

    return {
        "participants": participants,
        "logs": [f"Extracted participants: {participants}"],
    }


def get_meeting_topics(state: State):
    """Extract the main topics from the meeting notes."""
    prompt = f"""
    Extract ONLY the main topics from the following notes:

    {state['notes']}

    Return only the list of topics separated by semicolons.
    Example: Budget; Project Timeline; Risks
    """
    response = llm.invoke(prompt)
    topics = [t.strip() for t in response.content.split(";") if t.strip()]

    print(f"Extracted topics: {topics}")

    return {"topics": topics, "logs": [f"Extracted topics: {topics}"]}


def get_action_items(state: State):
    """Extract the action items from the meeting notes."""
    prompt = f"""
    Extract ONLY the action items from the following notes:

    {state['notes']}

    Return only the list of action items separated by semicolons.
    Example: Alice to prepare budget; Bob to update project timeline
    """
    response = llm.invoke(prompt)
    action_items = [a.strip() for a in response.content.split(";") if a.strip()]

    if action_items == []:
        action_items = ["No action items found"]

    print(f"Extracted action items: {action_items}")
    return {
        "action_items": action_items,
        "logs": [f"Extracted action items: {action_items}"],
    }


def get_meeting_minutes(state: State):
    """Extract the formal meeting minutes from the state."""
    participants = state["participants"]
    topics = state["topics"]
    action_items = (
        state["action_items"] if state["action_items"] else ["No action items found"]
    )

    prompt = f"""
    Prepare formal meeting minutes based on the following details:

    Participants: {', '.join(participants)}
    Topics: {'; '.join(topics)}
    Action Items: {'; '.join(action_items)}

    Generate a professional minute with 150 words maximum. It should include:
    - A brief summary of the discussion
    - Decisions made
    - Assigned action items
    - Any follow-up required
    """
    response = llm.invoke(prompt)
    return {"minutes": response.content, "logs": [f"Generated meeting minutes"]}


def get_meeting_summary(state: State):
    """Extract the meeting summary from the state."""
    participants = state["participants"]
    topics = state["topics"]
    action_items = (
        state["action_items"] if state["action_items"] else ["No action items found"]
    )

    prompt = f"""
    Prepare a meeting summary based on the following details:

    Participants: {', '.join(participants)}
    Topics: {'; '.join(topics)}
    Action Items: {'; '.join(action_items)}

    Generate a professional summary with 30 words maximum.
    """
    response = llm.invoke(prompt)
    return {"summary": response.content, "logs": [f"Generated meeting summary"]}


# 3. Create the workflow for processing meeting minutes
def create_workflow():
    """Create and compile the meeting-minutes workflow."""
    graph = StateGraph(State)

    graph.add_node("participants", get_meeting_participants)
    graph.add_node("topics", get_meeting_topics)
    graph.add_node("action_items", get_action_items)
    graph.add_node("minutes", get_meeting_minutes)
    graph.add_node("summary", get_meeting_summary)

    graph.add_edge(START, "participants")
    graph.add_edge("participants", "topics")
    graph.add_edge("topics", "action_items")
    graph.add_edge("action_items", "minutes")
    graph.add_edge("minutes", "summary")
    graph.add_edge("summary", END)

    return graph.compile()


# === PROCESSING FUNCTIONS ===
def transcribe_audio(file_path: str):
    """Transcribe the audio file into text using OpenAI Whisper."""
    try:
        print("Transcribing audio file...")

        client = openai.OpenAI()
        with open(file_path, "rb") as audio_file:
            transcript = client.audio.transcriptions.create(
                model="whisper-1",
                file=audio_file,
                language="es",
                prompt="This is a meeting in Spanish with multiple participants.",
                response_format="text",
            )

        print(f"Transcription result: {transcript.text}")
        return {"transcription": transcript.text}

    except Exception as e:
        print(f"Error transcribing audio file: {e}")
        return f"Error transcribing audio file: {e}"


def process_meeting_minutes(notes: str, app):
    """Process the meeting minutes using the provided context."""

    initial_state = State(
        notes=notes,
        participants=[],
        topics=[],
        action_items=[],
        minutes="",
        summary="",
        logs=[],
    )

    res = app.invoke(initial_state)
    return res


def display_results(result: State, meeting_num: int) -> None:
    """Display the meeting results in the terminal."""
    border = "=" * 60
    divider = "-" * 60
    print(f"\n{border}\nMEETING {meeting_num} RESULTS\n{border}")

    for title, items in (
        ("PARTICIPANTS", result["participants"]),
        ("TOPICS", result["topics"]),
        ("ACTION ITEMS", result["action_items"]),
        ("LOGS", result["logs"]),
    ):
        print(f"\n{title}\n{divider}")
        print("\n".join(f"  - {item}" for item in items) or "  None")

    for title, content in (
        ("MINUTES", result["minutes"]),
        ("SUMMARY", result["summary"]),
    ):
        print(f"\n{title}\n{divider}")
        print(content or "None")

    print(f"\n{border}")


# === MAIN EXECUTION ===
if __name__ == "__main__":
    app = create_workflow()

    Tk().withdraw()  # Hide the root window for file dialog
    file_path = filedialog.askopenfilename(
        title="Select audio file or transcription",
        filetypes=[
            ("Video/Audio Files", "*.mp3 *.wav *.m4a *.mp4 *.mov *.mkv *.webm"),
            ("Text Files", "*.txt *.md"),
        ],
    )

    if not file_path:
        print("No file selected. Exiting.")
        raise SystemExit("No file selected. Exiting.")

    ext = file_path.split(".")[-1].lower()
    media_exts = {"mp3", "wav", "m4a", "mp4", "mov", "mkv", "webm"}

    if ext in media_exts:
        notes = transcribe_audio(file_path)
    else:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            notes = f.read()

    result = process_meeting_minutes(notes, app)
    display_results(result, meeting_num=1)
