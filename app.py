import os
import re
import json
import time
import streamlit as st
from datetime import datetime
from fpdf import FPDF

import chromadb
from langchain_groq import ChatGroq
from langchain_community.embeddings import OllamaEmbeddings
from langchain_core.messages import HumanMessage, ToolMessage, SystemMessage
from langchain_core.tools import tool
from dotenv import load_dotenv

load_dotenv()

#  Page config
st.set_page_config(
    page_title="Forklift Manual AI",
    page_icon="🏗️",
    layout="wide",
    initial_sidebar_state="expanded"
)

#Custom CSS
st.markdown("""
<style>
    /* Dark background */
    .stApp { background-color: #0f1117; color: #e0e0e0; }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #1a1d27;
        border-right: 1px solid #2d3142;
    }

    /* Chat messages */
    [data-testid="stChatMessage"] {
        background-color: #1e2130;
        border-radius: 12px;
        margin-bottom: 8px;
        border: 1px solid #2d3142;
        padding: 4px;
    }

    /* Expander */
    .streamlit-expanderHeader {
        background-color: #1e2130 !important;
        border-radius: 8px;
        font-size: 13px;
        color: #7eb8c9 !important;
    }

    /* Metric cards */
    [data-testid="metric-container"] {
        background-color: #1e2130;
        border: 1px solid #2d3142;
        border-radius: 10px;
        padding: 10px;
    }

    /* Buttons */
    .stButton > button {
        background-color: #1e2130;
        color: #7eb8c9;
        border: 1px solid #2d3142;
        border-radius: 8px;
        font-size: 13px;
        width: 100%;
        text-align: left;
        transition: all 0.2s;
    }
    .stButton > button:hover {
        background-color: #0d6e80;
        border-color: #0d6e80;
        color: #ffffff;
    }

    /* Headings */
    h1, h2, h3 { color: #7eb8c9 !important; }

    /* Caption */
    .stCaption { color: #8899aa !important; }

    /* Divider */
    hr { border-color: #2d3142 !important; }

    /* Text input */
    [data-testid="stChatInput"] textarea {
        background-color: #1e2130 !important;
        color: #e0e0e0 !important;
        border: 1px solid #2d3142 !important;
    }

    /* Code blocks */
    pre { background-color: #1e2130 !important; }
</style>
""", unsafe_allow_html=True)

#Constants
VECTORDB_PATH  = "./vectordb"
CONTENT_PATH   = "./combined_content.json"
HISTORY_FILE   = "./chat_history.json"
MAX_HISTORY    = 50

SUGGESTED_QUESTIONS = [
    "What safety equipment must the operator wear?",
    "What are the daily pre-operation checks?",
    "How often should hydraulic oil be changed?",
    "What is the emergency stop procedure?",
    "How do I adjust the brakes?",
    "What does the hydraulic circuit diagram show?",
    "Compare brake and hydraulic maintenance schedules",
    "What should I do if the forklift won't lift?",
    "What are the weekly maintenance tasks?",
    "What warning labels are on the battery?",
]

# Load all resources (cached — runs only once)
@st.cache_resource
def load_resources():
    # ChromaDB
    client = chromadb.PersistentClient(path=VECTORDB_PATH)
    collection = client.get_collection("manual")

    # Embeddings model
    embeddings_model = OllamaEmbeddings(model="nomic-embed-text")

    # LLM
    llm = ChatGroq(
        api_key=os.getenv("GROQ_API_KEY"),
        model="llama-3.3-70b-versatile",
        temperature=0,
        max_retries=2,
    )

    # Combined content JSON
    with open(CONTENT_PATH, "r") as f:
        manual_content = json.load(f)

    return client, collection, embeddings_model, llm, manual_content

client, collection, embeddings_model, llm, manual_content = load_resources()

#Tools 
@tool
def search_manual(query: str) -> str:
    """Search the forklift manual for information about a topic."""
    query_embedding = embeddings_model.embed_query(query)
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=3
    )
    if not results["documents"] or not results["documents"][0]:
        return "No relevant content found in the manual."

    output_parts = []
    for i, doc in enumerate(results["documents"][0]):
        metadata  = results["metadatas"][0][i] if results["metadatas"] else {}
        page      = metadata.get("page", "?")
        distance  = results["distances"][0][i] if results.get("distances") else None
        score_str = f" | Score: {distance:.3f}" if distance is not None else ""
        output_parts.append(f"[Page {page}{score_str}]\n{doc}")

    return "\n\n---\n\n".join(output_parts)


@tool
def get_page_content(page_number: int) -> str:
    """Get the full content of a specific page number from the manual."""
    key = str(page_number)
    if key in manual_content:
        content = manual_content[key].get("content", "No content available.")
        return f"[Page {page_number}]\n{content}"
    return f"Page {page_number} not found in the manual."


tools          = [search_manual, get_page_content]
llm_with_tools = llm.bind_tools(tools)

TOOL_MAP = {
    "search_manual":    search_manual,
    "get_page_content": get_page_content,
}

# System prompt 
SYSTEM_PROMPT = SystemMessage(content=(
    "You are an expert assistant for the Hangcha A-Series forklift operation "
    "and maintenance manual. Answer questions ONLY using information retrieved "
    "from the manual via your tools. Always cite the page number in your answer. "
    "If the information is not in the manual, say so clearly — do not guess. "
    "Keep tool call queries short and specific (under 60 characters)."
))

#Agent function
def ask_agent(query: str):
    """
    Run the ReAct agent loop.
    Returns: (answer: str, sources: list[str], steps: int)
    """
    messages = [SYSTEM_PROMPT, HumanMessage(content=query)]
    sources  = []
    steps    = 0

    while steps < 5:
        try:
            response = llm_with_tools.invoke(messages)
        except Exception as e:
            error_str = str(e)
            # Handle malformed tool calls
            if "tool_use_failed" in error_str or "400" in error_str:
                match = re.search(r'"query"\s*:\s*"([^"]+)"', error_str)
                if match:
                    fallback_q = match.group(1)[:60]
                else:
                    fallback_q = " ".join(query.split()[:4])
                
                try:
                    search_result = search_manual.invoke({"query": fallback_q})
                    pages_found = re.findall(r'\[Page (\d+)', str(search_result))
                    sources.extend(pages_found)
                    
                    from langchain_core.messages import SystemMessage as SM2
                    # Fixed multi-line f-string syntax error here
                    ctx_messages = [
                        SM2(content="You are a forklift manual assistant. Answer the question using ONLY the context below. Cite page numbers."),
                        HumanMessage(content=f"""Context from manual:\n{search_result}\n\nQuestion: {query}""")
                    ]
                    final = llm.invoke(ctx_messages)
                    return final.content, sources, steps + 1
                except Exception:
                    return "Sorry, I could not retrieve information for that query. Please try again.", [], 0
            else:
                return f"Error: {error_str[:300]}", [], 0

        # No tool calls means LLM gave a final answer
        if not response.tool_calls:
            return response.content, sources, steps

        # Execute tool calls
        messages.append(response)

        for tc in response.tool_calls:
            tool_name = tc.get("name", "")
            tool_args = tc.get("args", {})
            tool_id   = tc.get("id", "")

            if tool_name in TOOL_MAP:
                try:
                    result = TOOL_MAP[tool_name].invoke(tool_args)
                    pages_found = re.findall(r'\[Page (\d+)', str(result))
                    sources.extend(pages_found)
                except Exception as tool_err:
                    result = f"Tool error: {str(tool_err)}"
            else:
                result = f"Unknown tool: {tool_name}"

            messages.append(ToolMessage(
                content=str(result),
                tool_call_id=tool_id
            ))

        steps += 1

    return (
        "I searched the manual but could not find a complete answer. "
        "Please try a more specific question.",
        sources,
        steps
    )

#Chat history helpers 
def save_history(messages: list):
    """Persist chat history to local JSON file."""
    try:
        with open(HISTORY_FILE, "w") as f:
            json.dump(messages[-MAX_HISTORY:], f, indent=2)
    except Exception:
        pass


def export_pdf(messages: list) -> bytes:
    """Export chat messages as a PDF and return bytes."""
    pdf = FPDF()
    pdf.add_page()

    # Title
    pdf.set_font("Arial", "B", 18)
    pdf.set_text_color(13, 110, 128)
    pdf.cell(0, 12, "Forklift Manual AI - Chat Export", ln=True)

    pdf.set_font("Arial", size=10)
    pdf.set_text_color(120, 120, 120)
    pdf.cell(0, 8, f"Exported: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", ln=True)
    pdf.ln(4)

    for msg in messages:
        role = msg.get("role", "unknown")

        if role == "user":
            pdf.set_text_color(50, 50, 80)
            pdf.set_font("Arial", "B", 11)
            pdf.cell(0, 8, "YOU:", ln=True)
            pdf.set_font("Arial", size=11)
            pdf.set_text_color(30, 30, 30)
        else:
            pdf.set_text_color(13, 110, 128)
            pdf.set_font("Arial", "B", 11)
            rt    = msg.get("response_time")
            steps = msg.get("steps")
            label = "ASSISTANT"
            if rt:
                label += f"  [{rt:.1f}s"
                if steps is not None:
                    label += f", {steps} step{'s' if steps != 1 else ''}"
                label += "]"
            pdf.cell(0, 8, label + ":", ln=True)
            pdf.set_font("Arial", size=11)
            pdf.set_text_color(30, 30, 30)

        # Write message content safely
        content = msg.get("content", "")
        safe    = content.encode("latin-1", "replace").decode("latin-1")
        pdf.multi_cell(0, 7, safe)

        # Source pages
        srcs = msg.get("sources", [])
        if srcs:
            pdf.set_font("Arial", "I", 9)
            pdf.set_text_color(100, 100, 100)
            pdf.cell(0, 6, f"  Sources: Pages {', '.join(srcs)}", ln=True)

        pdf.ln(3)

    return bytes(pdf.output())


def get_confidence(sources: list, answer: str):
    """Return (level, percentage) based on retrieval quality."""
    if not sources or "not found" in answer.lower() or "could not find" in answer.lower():
        return "low", 30
    if len(set(sources)) >= 2:
        return "high", 92
    return "medium", 74


# ── Session state initialisation ─────────────────────────────────
if "messages"           not in st.session_state:
    st.session_state.messages           = []
if "total_queries"      not in st.session_state:
    st.session_state.total_queries      = 0
if "total_time"         not in st.session_state:
    st.session_state.total_time         = 0.0
if "pending_question"   not in st.session_state:
    st.session_state.pending_question   = None


# SIDEBAR

with st.sidebar:
    st.markdown("## 🏗️ Forklift Manual AI ")
    st.markdown("*Hangcha A-Series · 125 pages indexed*")
    st.divider()

    # Live stats
    st.markdown("### 📊 Session Stats")
    c1, c2 = st.columns(2)
    c1.metric("Queries",  st.session_state.total_queries)
    n   = st.session_state.total_queries
    avg = (st.session_state.total_time / n) if n > 0 else 0.0
    c2.metric("Avg Time", f"{avg:.1f}s")
    st.divider()

    # Suggested questions
    st.markdown("### 💡 Suggested Questions")
    st.caption("Click any question to send it instantly")
    for q in SUGGESTED_QUESTIONS:
        if st.button(q, key=f"sq__{q[:40]}"):
            st.session_state.pending_question = q

    st.divider()

    # Export buttons
    st.markdown("### 💾 Export Chat")

    if st.session_state.messages:
        pdf_bytes = export_pdf(st.session_state.messages)
        st.download_button(
            label="📄 Download as PDF",
            data=pdf_bytes,
            file_name=f"chat_{datetime.now().strftime('%Y%m%d_%H%M')}.pdf",
            mime="application/pdf",
            use_container_width=True
        )
        json_str = json.dumps(st.session_state.messages, indent=2)
        st.download_button(
            label="📋 Download as JSON",
            data=json_str,
            file_name=f"chat_{datetime.now().strftime('%Y%m%d_%H%M')}.json",
            mime="application/json",
            use_container_width=True
        )
    else:
        st.caption("No messages to export yet.")

    st.divider()

    #Clear chat
    if st.button("🗑️ Clear Conversation", use_container_width=True):
        st.session_state.messages         = []
        st.session_state.total_queries    = 0
        st.session_state.total_time       = 0.0
        st.session_state.pending_question = None
        st.rerun()

    st.divider()

    #System status
    st.markdown("### ⚙️ System Status")
    st.caption("🟢 LLM: Groq / Llama 70B Tool-Use")
    st.caption("🟢 Embeddings: nomic-embed-text")
    st.caption("🟢 Vector DB: ChromaDB (500+ chunks)")
    st.caption("🟢 Manual: 124 / 125 pages indexed")


st.title("🏗️ Forklift Manual AI Assistant")
st.caption("Answers grounded in the Hangcha A-Series manual · RAG + ReAct Agent")
st.divider()


for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

        if msg["role"] == "assistant":
            rt    = msg.get("response_time")
            steps = msg.get("steps", 0)
            srcs  = msg.get("sources", [])

            if rt is not None:
                m1, m2, m3 = st.columns([2, 2, 3])
                m1.caption(f"⏱️ {rt:.1f}s")
                m2.caption(f"🔄 {steps} step{'s' if steps != 1 else ''}")
                conf_level, conf_pct = get_confidence(srcs, msg["content"])
                icon = {"high": "🟢", "medium": "🟡", "low": "🔴"}[conf_level]
                m3.caption(f"{icon} Confidence: {conf_level.capitalize()} ({conf_pct}%)")

            if srcs:
                unique_srcs = list(dict.fromkeys(srcs))
                with st.expander(f"📄 Source Pages: {', '.join(unique_srcs)}"):
                    for pg in unique_srcs[:3]:
                        key = str(pg)
                        if key in manual_content:
                            raw          = manual_content[key].get("content", "")
                            content_type = manual_content[key].get("type", "text")
                            icon_map     = {"text": "📝", "table": "📊", "vision": "🖼️"}
                            type_icon    = icon_map.get(content_type, "📄")
                            st.markdown(f"**{type_icon} Page {pg}** · *{content_type}*")
                            preview = raw[:700] + ("…" if len(raw) > 700 else "")
                            st.text(preview)
                            st.divider()

# Determine what prompt to run
prompt = None

if st.session_state.pending_question:
    prompt = st.session_state.pending_question
    st.session_state.pending_question = None

user_input = st.chat_input("Ask anything about the Hangcha forklift manual…")
if user_input:
    prompt = user_input

#Process prompt
if prompt:
    with st.chat_message("user"):
        st.markdown(prompt)
    st.session_state.messages.append({
        "role":    "user",
        "content": prompt,
        "timestamp": datetime.now().isoformat()
    })

    with st.chat_message("assistant"):
        with st.spinner("Searching manual…"):
            t0              = time.time()
            answer, sources, steps = ask_agent(prompt)
            elapsed         = time.time() - t0

        st.markdown(answer)

        m1, m2, m3 = st.columns([2, 2, 3])
        m1.caption(f"⏱️ {elapsed:.1f}s")
        m2.caption(f"🔄 {steps} step{'s' if steps != 1 else ''}")
        conf_level, conf_pct = get_confidence(sources, answer)
        icon = {"high": "🟢", "medium": "🟡", "low": "🔴"}[conf_level]
        m3.caption(f"{icon} Confidence: {conf_level.capitalize()} ({conf_pct}%)")

        if sources:
            unique_srcs = list(dict.fromkeys(sources))
            with st.expander(f"📄 Source Pages: {', '.join(unique_srcs)}"):
                for pg in unique_srcs[:3]:
                    key = str(pg)
                    if key in manual_content:
                        raw          = manual_content[key].get("content", "")
                        content_type = manual_content[key].get("type", "text")
                        icon_map     = {"text": "📝", "table": "📊", "vision": "🖼️"}
                        type_icon    = icon_map.get(content_type, "📄")
                        st.markdown(f"**{type_icon} Page {pg}** · *{content_type}*")
                        preview = raw[:700] + ("…" if len(raw) > 700 else "")
                        st.text(preview)
                        st.divider()

    st.session_state.messages.append({
        "role":          "assistant",
        "content":       answer,
        "sources":       sources,
        "response_time": elapsed,
        "steps":         steps,
        "timestamp":     datetime.now().isoformat()
    })

    st.session_state.total_queries += 1
    st.session_state.total_time    += elapsed

    save_history(st.session_state.messages)