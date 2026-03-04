from langchain_core.prompts import ChatPromptTemplate,MessagesPlaceholder
from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.messages import BaseMessage,HumanMessage
from typing import List,Sequence
from langgraph.graph import StateGraph,MessagesState,END
from pydantic import Field,BaseModel
load_dotenv()


llm=ChatGroq(
    model="qwen/qwen3-32b",
    temperature=0,
    max_tokens=None,
    reasoning_format="parsed",
    timeout=None,
    max_retries=2,
)
generative_prompt=ChatPromptTemplate([('system',"your task is to generate best small motivation story for the girl struggling ti=o get into productbased comapnes,but is not able to chase her dreams and feels like failure"),MessagesPlaceholder(variable_name="messages")])
reflection_agent=ChatPromptTemplate([('system','you are a strict english teacher checking the story .generate critiques and detailed recommendations that can be used to grab attention and gives motivation'),MessagesPlaceholder(variable_name='messages')])


generation_chain=generative_prompt|llm
reflection_chain=reflection_agent|llm





graph=StateGraph(state_schema=MessagesState)

def generative_node(state):
    res_gen= generation_chain.invoke({"messages":state["messages"]})
    return {"messages":[res_gen]}

def reflect_node(state):
    res= reflection_chain.invoke({"messages":state["messages"]})
    return {"messages":[HumanMessage(content=res.content)]}

graph.add_node("reflector",reflect_node)
graph.add_node("gen",generative_node)
graph.set_entry_point("gen")

def should_continue(state):
    if len(state)>1:
        return END
    else:
        return "reflector"
    

graph.add_conditional_edges("gen",should_continue,{"reflector":"reflector",END:END})
graph.add_edge("reflector","gen")

app=graph.compile()

print(app.get_graph().draw_mermaid())
app.get_graph().draw_ascii()


output=app.invoke({"messages": [HumanMessage(content="Generate story")]})
print(output["messages"][-1].content)