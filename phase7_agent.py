import json
import os
from dotenv import load_dotenv
import chromadb
from langchain_community.embeddings import OllamaEmbeddings
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage

load_dotenv()


# STEP 1 — LOAD VECTOR DATABASE

print("Loading vector database...")

client = chromadb.PersistentClient(path="./vectordb")
collection = client.get_collection("manual")
embeddings_model = OllamaEmbeddings(model="nomic-embed-text")

print("✅ Vector database loaded")


# STEP 2 — DEFINE TOOLS

print("Setting up agent tools...")

@tool
def search_manual(query: str) -> str:
    """Search the forklift maintenance manual for information about
    maintenance, safety, troubleshooting, or operating procedures."""
    query_embedding = embeddings_model.embed_query(query)
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=3
    )
    output = ""
    for i, doc in enumerate(results["documents"][0]):
        page = results["metadatas"][0][i]["page"]
        output += f"[Page {page}]: {doc}\n\n"
    return output if output else "No relevant information found."

@tool
def get_page_content(page_num: str) -> str:
    """Get the complete content of a specific page from the manual.
    Input should be a page number as a string e.g. '35'"""
    try:
        with open("combined_content.json", "r") as f:
            all_content = json.load(f)
        if page_num in all_content:
            return f"Page {page_num}:\n{all_content[page_num]['content']}"
        return f"Page {page_num} not found."
    except Exception as e:
        return f"Error: {e}"

tools = [search_manual, get_page_content]
print("✅ Tools defined")


# STEP 3 — SET UP AGENT WITH LANGGRAPH

print("Setting up agent...")

llm = ChatGroq(
    api_key=os.getenv("GROQ_API_KEY"),
    model="llama-3.3-70b-versatile",
    temperature=0
)

# Bind tools to LLM
llm_with_tools = llm.bind_tools(tools)

print("✅ Agent ready")


# STEP 4 — AGENT FUNCTION


def ask_agent(question: str):
    print(f"\n{'='*40}")
    print(f"❓ QUESTION: {question}")
    print(f"{'='*40}")

    messages = [HumanMessage(content=question)]

    # Agent loop — keeps going until no more tool calls
    max_steps = 5
    step = 0

    while step < max_steps:
        step += 1
        print(f"\n🤔 Step {step}: Thinking...")

        # Get response from LLM
        response = llm_with_tools.invoke(messages)
        messages.append(response)

        # Check if agent wants to use tools
        if not response.tool_calls:
            print(f"\n💬 FINAL ANSWER: {response.content}")
            break

        # Execute each tool call
        for tool_call in response.tool_calls:
            tool_name = tool_call["name"]
            tool_input = tool_call["args"]

            print(f"🔧 Using tool: {tool_name}")
            print(f"   Input: {tool_input}")

            # Run the appropriate tool
            if tool_name == "search_manual":
                result = search_manual.invoke(tool_input)
            elif tool_name == "get_page_content":
                result = get_page_content.invoke(tool_input)
            else:
                result = "Tool not found"

            print(f"   Result preview: {str(result)[:200]}...")

            # Add tool result to messages
            from langchain_core.messages import ToolMessage
            messages.append(
                ToolMessage(
                    content=str(result),
                    tool_call_id=tool_call["id"]
                )
            )


# STEP 5 — TEST

print("\n" + "=" * 40)
print("TESTING AGENT")
print("=" * 40)

ask_agent("What safety equipment must the operator wear?")
ask_agent("What should I check in the hydraulic system during maintenance?")
ask_agent("Compare the brake system and hydraulic system maintenance requirements")

print("\n✅ Phase 7 Complete!")