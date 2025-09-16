import os
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain.agents import initialize_agent, AgentType
# from langchain_community.tools import Tav
from langchain_tavily import TavilySearch

load_dotenv()
llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash", location="us-central1", google_api_key=os.environ["GEMINI_API_KEY"]) # Explicitly pass the API key
# result = llm.invoke("Give me the tweets about todays weather in banglore")
# search_tool = TavilySearchResults(search_depth='basic', tavily_api_key=os.environ["TAVELY_API_KEY"])

search_tool = TavilySearch(tavily_api_key=os.environ["TAVELY_API_KEY"])
agent = initialize_agent(
    tools=[search_tool],
    llm=llm,
    agent_type=AgentType.OPENAI_FUNCTIONS,
    verbose=True
)
result =agent.invoke("When was Space'X last launch and how many days ago was that from this instant")
print(result)