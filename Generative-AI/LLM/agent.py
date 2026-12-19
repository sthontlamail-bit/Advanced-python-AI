import os

from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser


def get_answer(user_prompt: str, model: str | None = None) -> str:
    """
    Generate an answer for a user prompt using the Ollama and LangChain.
    """
    # Choose the model to use. If no model is passed, use the environment
    # variable or fall back to a default local Ollama model.
    selected_model = model or os.getenv("OLLAMA_MODEL", "llama3.2:latest")

    # Create the LLM object that talks to Ollama.
    llm = ChatOllama(model=selected_model)

    # Build a prompt template so the model gets a clear instruction.
    prompt_template = PromptTemplate.from_template(
        "You are a helpful assistant.\n"
        "Question: {question}\n"
        "Answer:"
    )

    # Connect the prompt, the LLM, and the output parser in a chain.
    chain = prompt_template | llm | StrOutputParser()
    return chain.invoke({"question": user_prompt})