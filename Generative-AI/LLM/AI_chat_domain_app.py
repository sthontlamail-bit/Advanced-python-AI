import os
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Phase 1: setup
def get_ollama_model(model_name=None, base_url=None):
    return ChatOllama(
        model=model_name or os.environ.get("OLLAMA_MODEL", "llama2:latest"),
        base_url=base_url or os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434"),
        temperature=0.1,
    )

llm = get_ollama_model()

# Phase 2: prompt design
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

chat_prompt_template = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_TEMPLATE),
    ("human", "{user_prompt}"),
])

prompt = chat_prompt_template.partial(
    db_type="PostgreSQL",
    db_version="16",
    domain="e-commerce",
    experience_level="expert",
    schema="customers(id PK, name, email)\norders(id PK, customer_id FK, total, created_at)",
)

# Phase 3: chain
llm_chain = prompt | llm | StrOutputParser()

# Phase 4: run
def main():
    user_prompt = input("Enter your database question: ").strip()
    if not user_prompt:
        print("Please enter a question.")
        return

    answer = llm_chain.invoke({
        "experience_level": "beginner",
        "user_prompt": user_prompt,
    })
    print(f"AI Answer:\n{answer}")

if __name__ == "__main__":
    main()