
# pip install -U neo4j langchain-neo4j langchain-openai chainlit

import os
import chainlit as cl

from langchain_neo4j import GraphCypherQAChain, Neo4jGraph
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

# 1. Environment variables
# Configure these before running the application.
os.environ['OPENAI_API_KEY'] = '<PLACE YOUR UPDATED OPENAI_API_KEY'
NEO4J_URI = "bolt://54.174.212.130:7687"
NEO4J_USER = "neo4j"
NEO4J_PASSWORD = "cloths-wrench"

# 2. Neo4j connection
graph = Neo4jGraph(
    url=NEO4J_URI,
    username=NEO4J_USER,
    password=NEO4J_PASSWORD,
    enhanced_schema=True,
)

# 3. GPT-4o-mini for all LLM operations
llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0
)

# 4. Cypher generation prompt
CYPHER_GENERATION_TEMPLATE = """
Task: Generate a Cypher statement to query a Neo4j database.

Instructions:
- Use only the relationship types and properties in the schema.
- Do not use properties or relationships outside the schema.
- Generate read-only Cypher queries.
- Do not provide explanations or apologies.
- Return only the Cypher query.

Schema:
{schema}

Example:
Question: Total number of bookings per airline?

MATCH (u:User)-[:BOOKED_FLIGHT]->(f:Flight)
RETURN f.airline AS airline, count(*) AS totalbooking

Question:
{question}
"""

CYPHER_GENERATION_PROMPT = PromptTemplate(
    input_variables=["schema", "question"],
    template=CYPHER_GENERATION_TEMPLATE
)

# 5. GraphCypherQAChain
chain = GraphCypherQAChain.from_llm(
    cypher_llm=llm,
    qa_llm=llm,
    graph=graph,
    verbose=True,
    cypher_prompt=CYPHER_GENERATION_PROMPT,
    return_direct=True,
    validate_cypher=True,
    allow_dangerous_requests=True,
)

# 6. Human-readable response prompt
outputprompt = PromptTemplate.from_template("""
You are a response formatter.

Convert Neo4j database results into a clean, natural,
human-readable response.

Rules:
- Never return raw JSON or dictionaries.
- If a result contains a count, write a sentence.
- If multiple items are returned, use a numbered list.
- If the result is empty, say "No results found".
- Do not invent information.
- Only return the formatted answer.

Examples:

Input:
{{'totalAirlines': 8}}

Output:
Total airlines are 8.

Input:
{{'totalUsers': 10}}

Output:
Total users are 10.

Input:
[{{'name': 'Emirates'}}, {{'name': 'Qatar Airways'}}]

Output:
Airlines found:
1. Emirates
2. Qatar Airways

Now format the following database result:

{input}
""")

# 7. Output formatter with GPT-4o-mini
outputchain = outputprompt | llm | StrOutputParser()

# 8. Chainlit handler
@cl.on_message
async def main(message: cl.Message):
    try:
        query = message.content

        # Generate Cypher and retrieve Neo4j results
        result = await cl.make_async(chain.invoke)(
            {"query": query}
        )

        # Format results into a natural response
        finalresult = await outputchain.ainvoke(
            {"input": result["result"]}
        )

        print(finalresult)

        await cl.Message(
            content=finalresult
        ).send()

    except Exception as e:
        await cl.Message(
            content=f"Error: {str(e)}"
        ).send()
