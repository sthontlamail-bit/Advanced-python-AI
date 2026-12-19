""" 
Simple beginner-friendly example for connecting Python to an Ollama LLM
using LangChain.
"""
#Import modules and langchain packages

import os

from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

"""Generate an answer for a user prompt using Ollama and LangChain."""

# define the variables required for llm

DEFAULT_MODEL = "llama3.2:latest"
DEFAULT_BASE_URL = "http://localhost:11434"

model = os.environ.get("OLLAMA_MODEL", DEFAULT_MODEL)
configured_base_url = os.environ.get("OLLAMA_BASE_URL", DEFAULT_BASE_URL)


# Choose the model to use. If no model is passed, use the environment variable
# or fall back to a default local Ollama model.

def get_ollama_model(
    model_name: str | None = None,
    base_url: str | None = None,
) -> ChatOllama:
    selected_model = model_name or model
    selected_base_url = base_url or configured_base_url
    return ChatOllama(model=selected_model, base_url=selected_base_url)

# Create the LLM object that talks to Ollama.
   
llm = get_ollama_model(model_name=model, base_url=configured_base_url)

# Build a simple prompt template so the model gets a 
# clear instruction.

prompt_template = PromptTemplate(
    input_variables=["user_prompt"],
    template="You are a software engineer. "
    "Provide the response in a tabular format.\n"
    "Answer the following question: {user_prompt}",
)

# Connect the prompt, the LLM, and the output parser in a chain.

#llm_chain = LLMChain(
#    llm=llm,
#    prompt=prompt_template,
#    output_parser=StrOutputParser(),
#)

llm_chain = prompt_template | llm | StrOutputParser()  # LCEL

# Send the user's question to the chain and get the answer back.

def main():
    user_prompt = input("Enter your question for the AI: ")
    answer = llm_chain.invoke({"user_prompt": user_prompt})
    print(f"AI Answer: {answer}")



# Ask the user for input and pass it to the AI function.

if __name__ == "__main__":
    main()