from langchain.agents import create_agent
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_core.messages import HumanMessage
from dotenv import load_dotenv
import os
load_dotenv()

from langchain_groq import ChatGroq
llm = ChatGroq(
    model="qwen/qwen3-32b",
    temperature=0,
    max_tokens=None,
    reasoning_format="parsed",
    timeout=None,
    max_retries=2,
)
tavily=TavilySearchResults()
agents=create_agent(model=llm,tools=[tavily])

result=agents.invoke({"messages":[HumanMessage(content="List every single LangChain agent type that exists, then find more agent types that I haven't listed yet")]})
print(result["messages"][-1].content)