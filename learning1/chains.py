import os
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_google_genai import ChatGoogleGenerativeAI

generation_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a twitter techie influencer assistant tasked with writing excellent twitter posts.\
                Generate the best twitter ppost possible for the user's requests.\
                    If the user provides critique, respond with the revised of your previous attempts."
        ),
        MessagesPlaceholder(variable_name="messages"),
    ]
)


reflection_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a viral twitter influencer grading a tweet. Generate critique and recommendation for the user's tweet.\
                Always provide constructive feedback and suggestions for improvement including requests for length, virality, style etc."
        ),
        MessagesPlaceholder(variable_name="messages"),
    ]
)

from dotenv import load_dotenv
load_dotenv()

llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash",  google_api_key=os.environ["GEMINI_API_KEY"])

generation_chain =  generation_prompt | llm
reflection_chain = reflection_prompt | llm