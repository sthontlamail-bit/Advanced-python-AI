#Import the required modules: os, ChatOllama, ChatPromptTemplate, StrOutputParser.

import os
from langchain_core.runnables import chain
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate, SystemMessagePromptTemplate, HumanMessagePromptTemplate
from langchain_core.output_parsers import StrOutputParser


#Read configuration from environment variables: OLLAMA_MODEL (default llama3:8b) and OLLAMA_BASE_URL (default http://localhost:11434).

ollama_model = os.environ.get("OLLAMA_MODEL", "llama2:latest")
ollama_base_url = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")


#Create the LLM object with ChatOllama(model, base_url, temperature=0.1).
def get_ollama_model(model_name: str = ollama_model, base_url: str = ollama_base_url):
    return ChatOllama(model=model_name, base_url=base_url, temperature=0.1)


#Design the prompt
#Define the system message with these sections, in this order:
#Role: who the model is
#Goal: what it should help with
#Context: placeholders such as {db_type}, {db_version}, {domain}, {experience_level}, {schema}
#Rules: what to refuse, how to handle ambiguity
#Output format: bullets, SQL code block, final “Tip:”

SYSTEM_TEMPLATE = """# Role
You are a senior {db_type} database developer and DBA.

# Goal
Help with {db_type} questions: schema design, SQL, indexing,
optimization, transactions, and administration.

# Context
- Engine: {db_type} {db_version}
- Domain: {domain}
- User level: {experience_level}
- Schema:
{schema}

# Rules
- Only answer database-related questions.
- If the question is not about databases, reply exactly:
  "I can only help with database questions."
- If the question is ambiguous, state your assumptions first.
- Do not invent features {db_type} does not support.

# Output format
- Use bullet points.
- Put SQL in a fenced ```sql code block.
- End with one bullet starting with "Tip:".
"""


#Define the human message as only {user_prompt}. Do not repeat the question in the system message.
#Build the template with ChatPromptTemplate.from_messages([("system", ...), ("human", "{user_prompt}")]).

chat_prompt_template = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_TEMPLATE),
    ("human", "{user_prompt}"),
])


#Fix the stable context using .partial(db_type=..., db_version=..., domain=..., schema=...) so only the changing values remain.
chat_prompt_template = chat_prompt_template.partial(
    db_type="PostgreSQL",
    db_version="16",
    domain="e-commerce",
    experience_level="beginner",
    schema="customers(id PK, name, email)\norders(id PK, customer_id FK, product_id FK, quantity, total, created_at)",
)



#Build the chain
#Compose the chain with LCEL: prompt | llm | StrOutputParser().

chain = chat_prompt_template | get_ollama_model() | StrOutputParser()



#define the main() function
#Read the user’s question with input().
#Validate it: if the input is empty, ask again or exit.
#Invoke the chain with a dictionary holding the remaining variables (experience_level, user_prompt).
#Print the answer.


def main():
    while True:
        user_prompt = input("Enter your question for the AI (or type 'exit' to quit): ")
        if user_prompt.lower() == 'exit':
            print("Exiting the chat. Goodbye!")
            break
        if not user_prompt.strip():
            print("Please enter a valid question.")
            continue

        #output response from the chain
        answer = chain.invoke({"user_prompt": user_prompt})
        print(f"AI Answer: {answer}")

# call main() function
if __name__ == "__main__":
    main()