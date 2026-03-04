import json
from typing import List
from datetime import datetime
from dotenv import load_dotenv

from pydantic import BaseModel, Field
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from langchain_core.output_parsers.openai_tools import PydanticToolsParser
from langchain_tavily import TavilySearch
from langgraph.graph import StateGraph, MessagesState, END

load_dotenv()

tavily = TavilySearch()

class Reflector(BaseModel):
    missing: str = Field(description="What is missing")
    superfluous: str = Field(description="What is unnecessary")

class AnswerQuestion(BaseModel):
    answer: str
    search_queries: List[str]
    reflection: Reflector

class RevisedAnswer(BaseModel):
    answer: str
    search_queries: List[str]
    reflection: Reflector
    references: List[str]

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0,
)

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are an AI assistant.
Current time: {time}

1. {instruction}
2. Reflect critically.
3. Provide 1-3 search queries separately.
"""
    ),
    MessagesPlaceholder("messages"),
])

prompt = prompt.partial(time=lambda: datetime.now().isoformat())

draft_chain = (
    prompt.partial(instruction="Provide a detailed 100-word answer.")
    | llm.bind_tools([AnswerQuestion])
    | PydanticToolsParser(tools=[AnswerQuestion])
)

revise_chain = (
    prompt.partial(
        instruction="Revise using critique and tool results. Provide improved 100-word answer with references."
    )
    | llm.bind_tools([RevisedAnswer])
    | PydanticToolsParser(tools=[RevisedAnswer])
)


def draft_node(state: MessagesState):
    response = draft_chain.invoke(state)

    if not response:
        return {}

    tool_obj = response[0]

    return {
        "messages": [
            AIMessage(
                content="",
                tool_calls=[{
                    "name": "AnswerQuestion",
                    "args": tool_obj.model_dump(),
                    "id": "draft_call"
                }]
            )
        ]
    }


def execute_tools(state: MessagesState):
    messages = state["messages"]
    last_message = messages[-1]

    if not hasattr(last_message, "tool_calls") or not last_message.tool_calls:
        return {}

    tool_messages = []

    for tool_call in last_message.tool_calls:
        call_id = tool_call["id"]
        queries = tool_call["args"].get("search_queries", [])

        results = {}
        for q in queries:
            try:
                results[q] = tavily.invoke(q)
            except Exception as e:
                results[q] = {"error": str(e)}

        tool_messages.append(
            ToolMessage(
                content=json.dumps(results),
                tool_call_id=call_id
            )
        )

    return {"messages": tool_messages}


def revise_node(state: MessagesState):
    try:
        response = revise_chain.invoke(state)
        if not response:
            return {}
        tool_obj = response[0]
    except Exception as e:
        print("Revision failed:", e)
        return {}

    return {
        "messages": [
            AIMessage(
                content="",
                tool_calls=[{
                    "name": "RevisedAnswer",
                    "args": tool_obj.model_dump(),
                    "id": "revise_call"
                }]
            )
        ]
    }


def loop_condition(state: MessagesState):
    tool_count = sum(
        isinstance(msg, ToolMessage)
        for msg in state["messages"]
    )

    if tool_count >= 2:
        return END

    return "execute_tools"


graph = StateGraph(MessagesState)

graph.add_node("draft", draft_node)
graph.add_node("execute_tools", execute_tools)
graph.add_node("revise", revise_node)

graph.set_entry_point("draft")

graph.add_edge("draft", "execute_tools")
graph.add_edge("execute_tools", "revise")
graph.add_conditional_edges("revise", loop_condition)

app = graph.compile()


result = app.invoke({
    "messages": [
        HumanMessage(
            content="Write a motivational story for a woman to grow in her career."
        )
    ]
})

final_message = result["messages"][-1]
print("\nFINAL OUTPUT:\n")
print(final_message.tool_calls[0]["args"])