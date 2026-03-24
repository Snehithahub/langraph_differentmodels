from langgraph.graph import StateGraph,START,END
from langgraph.types import interrupt,Command
from typing import TypedDict
from langgraph.checkpoint.memory import MemorySaver
from dotenv import load_dotenv
from langchain_groq import ChatGroq



load_dotenv()

mem=MemorySaver()

class State(TypedDict):
    value:str
def node_a(state:State):
    print("node a")
    return Command(goto="node_b",update={"value":state["value"]+"b"})
def node_b(state:State):
    print("node b")
    hr=interrupt("do u want to go to c or d?")
    if hr=="c":
        return Command(goto="node_c",update={"value":state["value"]+"final"})
    else:
        return Command(goto="node_d",update={"value":state["value"]+"final"})
def node_c(state:State):
    print("node c")
    return Command(goto=END,update={"value":state["value"]+"C"})
def node_d(state:State):
    print("node d")
    return Command(goto=END,update={"value":state["value"]+"D"})
graph=StateGraph(State)
graph.add_node("node_a",node_a)
graph.add_node("node_b",node_b)
graph.add_node("node_c", node_c)
graph.add_node("node_d", node_d)
graph.set_entry_point("node_a")
app=graph.compile(checkpointer=mem)

configurations={"configurable":{"thread_id":"1"}}
result=app.invoke({"value":"0"},configurations,stream_mode="updates")
print(result)
print(app.get_state(configurations).next)
output=app.invoke(Command(resume="d"),config=configurations,stream_mode="updates")
print(output)

