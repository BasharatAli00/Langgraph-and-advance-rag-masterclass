from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END

from langchain_anthropic import ChatAnthropic
from langchain_deepseek import ChatDeepSeek

from fastapi import FastAPI
from pydantic import BaseModel

from dotenv import load_dotenv
import os

load_dotenv()

# -----------------------------
# FASTAPI APP
# -----------------------------
app = FastAPI()


class Input(BaseModel):
    query: str
    user_id: str


# -----------------------------
# LLMs
# -----------------------------
subgraph_llm = ChatAnthropic(
    model="claude-haiku-4-5",
    temperature=0.7
)

parent_llm = ChatDeepSeek(
    model="deepseek-chat",
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    temperature=0
)


# -----------------------------
# CHILD GRAPH (Urdu translation)
# -----------------------------
class SubState(TypedDict):
    input_text: str
    urdu_translation: str


def translation_urdu(state: SubState):
    prompt = f"""
    Translate the following text into Urdu:

    {state['input_text']}
    """.strip()

    result = subgraph_llm.invoke(prompt).content

    return {
        "urdu_translation": result
    }


subgraph = StateGraph(SubState)
subgraph.add_node("translation_urdu", translation_urdu)
subgraph.add_edge(START, "translation_urdu")
subgraph.add_edge("translation_urdu", END)

child_graph = subgraph.compile()


# -----------------------------
# PARENT GRAPH
# -----------------------------
class ParentState(TypedDict, total=False):
    question: str
    answer_eng: str
    answer_urdu: str


def answer_english(state: ParentState):
    prompt = f"""
    Answer the following question in English:

    {state['question']}
    """.strip()

    result = parent_llm.invoke(prompt).content

    return {
        "answer_eng": result
    }


def translate_to_urdu(state: ParentState):
    result = child_graph.invoke({
        "input_text": state["answer_eng"]
    })

    return {
        "answer_urdu": result["urdu_translation"]
    }


main_graph = StateGraph(ParentState)

main_graph.add_node("answer_english", answer_english)
main_graph.add_node("translate_to_urdu", translate_to_urdu)

main_graph.add_edge(START, "answer_english")
main_graph.add_edge("answer_english", "translate_to_urdu")
main_graph.add_edge("translate_to_urdu", END)

sub_chatbot = main_graph.compile()


# -----------------------------
# API ENDPOINT (n8n will call this)
# -----------------------------
@app.post("/run-agent")
async def run_agent(input: Input):
    try:
        result = sub_chatbot.invoke({
            "question": input.query
        })

        return {
            "answer_eng": result.get("answer_eng"),
            "answer_urdu": result.get("answer_urdu")
        }

    except Exception as e:
        return {
            "error": str(e)
        }


# -----------------------------
# HEALTH CHECK
# -----------------------------
@app.get("/")
def health():
    return {"status": "ok"}
sub_chatbot.invoke({"question" : "what is sub graph in langgraph"})