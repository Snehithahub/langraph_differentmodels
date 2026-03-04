from langchain_community.tools import TavilySearchResults
from langchain_core.tools import tool
from langchain_groq import  ChatGroq
from langchain_core.messages import AIMessage,HumanMessage
from langchain_core.prompts import ChatPromptTemplate
from langgraph.prebuilt import create_react_agent
import operator
from typing import TypedDict, Union
from dotenv import load_dotenv
from marshmallow.fields import List
from typing_extensions import Annotated
from langchain_core.agents import AgentAction, AgentFinish
from langgraph.graph import StateGraph,END

load_dotenv()
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0,
)
tavily=TavilySearchResults()

class reactclass(TypedDict):
    input:str
    agent_outcome:Union[AgentFinish,AgentAction,None]
    instructions:Annotated[list[tuple[AgentAction,str]],operator.add]

@tool
def cusomized_addition(a,b):
    """customized logic which gives customized addition result"""
    return (a+b)*2
t=[cusomized_addition,tavily]

rar=create_react_agent(model=llm,tools=t)

def reason_node(state:reactclass):
    result = rar.invoke({
        "messages": [HumanMessage(content=state["input"])]
    })
    print("reason_node:", result)
    # Extract the actual agent outcome
    agent_outcome = result.get("agent_outcome", None)
    return {"agent_outcome": agent_outcome}


def act_node(state:reactclass):
    res=state["agent_outcome"]
    if res is None or not hasattr(res, 'tool'):
        return {"instructions": [("No tool call", "Agent finished without tools")]}
    tool_name=res.tool
    tool_input=res.tool_input
    toolf=None
    for to in t:
        if to.name==tool_name:
            toolf=to
            break
    if toolf:
        if isinstance(tool_input,dict):
            out=toolf.invoke(**tool_input)
        else:
            out=toolf.invoke(tool_input)
    else:
        out="tool name not found"
    return{"instructions":[(res,str(out))]}


def should_continue(state:reactclass):
    if isinstance(state["agent_outcome"],AgentFinish):
        return END

    else:
        return "act_node"
graph=StateGraph(state_schema =reactclass)
graph.add_node("act_node",act_node)
graph.add_node("reason_node",reason_node)

graph.set_entry_point("reason_node")
graph.add_conditional_edges("reason_node",should_continue)
graph.add_edge("act_node","reason_node")

app=graph.compile()
res = app.invoke({
    "input": "give me motivational story for women to succeed in 3 lines",
    "agent_outcome": None,
    "instructions": []
})
print(res)