import json
import uuid
import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="TeleNova AI — Retention Copilot",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS: Messenger-style typing dots, clean cards, no dimming overlay
st.markdown(
    """
    <style>
    /* Prevent Streamlit from dimming/fading the screen during reruns */
    .stApp [data-testid="stAppViewContainer"] { opacity: 1 !important; transition: none !important; }
    [data-stale="true"] { opacity: 1 !important; transition: none !important; }

    /* Messenger / WhatsApp typing indicator bubble */
    .typing-bubble {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background: #f1f5f9;
        border: 1px solid #e2e8f0;
        padding: 12px 18px;
        border-radius: 18px;
        margin: 4px 0;
    }
    .typing-dot {
        width: 8px;
        height: 8px;
        background-color: #64748b;
        border-radius: 50%;
        animation: bounceDot 1.3s infinite ease-in-out both;
    }
    .typing-dot:nth-child(1) { animation-delay: -0.32s; }
    .typing-dot:nth-child(2) { animation-delay: -0.16s; }
    @keyframes bounceDot {
        0%, 80%, 100% { transform: scale(0.6); opacity: 0.4; }
        40% { transform: scale(1.1); opacity: 1; }
    }
    .typing-label {
        font-size: 0.85rem;
        color: #475569;
        margin-left: 6px;
        font-weight: 500;
    }

    /* Graph & Inspector card styling */
    .panel-box {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 14px 16px;
        margin-bottom: 14px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.04);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Initialize session state
if "thread_id" not in st.session_state:
    st.session_state.thread_id = f"session_{uuid.uuid4().hex[:8]}"
if "messages" not in st.session_state:
    st.session_state.messages = []
if "last_traces" not in st.session_state:
    st.session_state.last_traces = []
if "last_graph" not in st.session_state:
    st.session_state.last_graph = {"nodes": [], "edges": []}
if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None


def build_prompt_from_sidebar() -> str:
    tenure = st.session_state.p_tenure
    contract = st.session_state.p_contract
    internet = st.session_state.p_internet
    payment = st.session_state.p_payment
    charges = st.session_state.p_charges
    tech = st.session_state.p_tech
    senior = "Senior citizen" if st.session_state.p_senior else "not senior"
    paperless = "Yes" if st.session_state.p_paperless else "No"

    return (
        f"Customer profile: tenure is {tenure} months, {contract} contract, "
        f"{internet} internet, {payment} payment method, ${charges} monthly charges, "
        f"{senior}, TechSupport is {tech}, PaperlessBilling is {paperless}. "
        f"Will this customer churn, and what retention offers and policies apply?"
    )


def stream_from_backend(prompt_text: str):
    traces = []
    final_answer = ""
    graph_data = {"nodes": [], "edges": []}

    try:
        with requests.post(
            f"{API_URL}/chat/stream",
            json={"message": prompt_text, "thread_id": st.session_state.thread_id},
            stream=True,
            timeout=90,
        ) as resp:
            resp.raise_for_status()
            for raw_line in resp.iter_lines(decode_unicode=True):
                if not raw_line or not raw_line.startswith("data: "):
                    continue
                payload = json.loads(raw_line[6:])
                if payload.get("type") == "trace":
                    traces.append(payload["event"])
                elif payload.get("type") == "final":
                    final_answer = payload.get("final_response", "")
                    graph_data = payload.get("graph_data", {"nodes": [], "edges": []})
    except Exception as e:
        final_answer = f"⚠️ Error contacting backend API (`{API_URL}`): {e}"

    return final_answer, traces, graph_data


# ==================== SIDEBAR: CUSTOMER PARAMETERS ====================
with st.sidebar:
    st.markdown("## 🎛️ Customer Parameters")
    st.caption("Adjust customer attributes and run instant churn & offer analysis.")

    st.slider("📅 Tenure (Months)", min_value=0, max_value=72, value=3, key="p_tenure")
    st.selectbox(
        "📝 Contract Type",
        ["Month-to-month", "One year", "Two year"],
        index=0,
        key="p_contract",
    )
    st.selectbox(
        "🌐 Internet Service",
        ["Fiber optic", "DSL", "No"],
        index=0,
        key="p_internet",
    )
    st.selectbox(
        "💳 Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)",
        ],
        index=0,
        key="p_payment",
    )
    st.slider("💵 Monthly Charges ($)", min_value=18, max_value=120, value=95, key="p_charges")
    st.selectbox("🛠️ Tech Support", ["No", "Yes", "No internet service"], index=0, key="p_tech")

    col_c1, col_c2 = st.columns(2)
    with col_c1:
        st.checkbox("👴 Senior", value=False, key="p_senior")
    with col_c2:
        st.checkbox("📄 Paperless", value=True, key="p_paperless")

    if st.button("🚀 Analyze Customer", type="primary", use_container_width=True):
        st.session_state.pending_prompt = build_prompt_from_sidebar()
        st.rerun()

    if st.button("⚖️ Compare vs. 1-Year Contract", use_container_width=True):
        base = build_prompt_from_sidebar()
        st.session_state.pending_prompt = (
            f"{base} Also compare this scenario against switching to a One year contract "
            f"with automatic Bank transfer payment."
        )
        st.rerun()

    st.divider()
    st.markdown("### ⚡ Quick Scenarios")
    if st.button("🧪 Test Missing Data (ask_user)", use_container_width=True):
        st.session_state.pending_prompt = "Will this customer churn?"
        st.rerun()

    if st.button("🔄 Reset Session", use_container_width=True):
        st.session_state.thread_id = f"session_{uuid.uuid4().hex[:8]}"
        st.session_state.messages = []
        st.session_state.last_traces = []
        st.session_state.last_graph = {"nodes": [], "edges": []}
        st.session_state.pending_prompt = None
        st.rerun()


# ==================== MAIN HEADER ====================
st.markdown("## 📡 TeleNova AI — Retention Specialist Copilot")
st.caption("LangGraph Reasoning Loop • ML Churn Scoring • Neo4j Offers Graph • ChromaDB Policy RAG")

col_chat, col_right = st.columns([1.15, 0.85], gap="large")

# ==================== LEFT COLUMN: CONVERSATION ====================
with col_chat:
    st.subheader("💬 Agent Conversation")

    chat_container = st.container(height=540, border=True)
    with chat_container:
        if not st.session_state.messages and not st.session_state.pending_prompt:
            st.info("👈 Set customer parameters on the left and click **Analyze Customer**, or ask any question below.")

        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        # Handle pending prompt with live Messenger-style typing dots
        if st.session_state.pending_prompt:
            prompt_to_run = st.session_state.pending_prompt
            st.session_state.pending_prompt = None
            st.session_state.messages.append({"role": "user", "content": prompt_to_run})

            with st.chat_message("user"):
                st.markdown(prompt_to_run)

            with st.chat_message("assistant"):
                typing_placeholder = st.empty()
                typing_placeholder.markdown(
                    """
                    <div class="typing-bubble">
                        <div class="typing-dot"></div>
                        <div class="typing-dot"></div>
                        <div class="typing-dot"></div>
                        <span class="typing-label">TeleNova Agent is analyzing ML, Neo4j & policies...</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                answer, traces, graph_data = stream_from_backend(prompt_to_run)
                typing_placeholder.markdown(answer)

            st.session_state.messages.append({"role": "assistant", "content": answer})
            st.session_state.last_traces = traces
            st.session_state.last_graph = graph_data
            st.rerun()

    user_input = st.chat_input("Ask follow-up questions or test custom scenarios...")
    if user_input:
        st.session_state.pending_prompt = user_input
        st.rerun()


# ==================== RIGHT COLUMN: LIVE NEO4J GRAPH & TRACE ====================
with col_right:
    st.subheader("🕸️ Live Neo4j Retention Subgraph")
    graph_box = st.container(border=True)
    with graph_box:
        graph = st.session_state.last_graph
        if graph.get("nodes"):
            dot_lines = [
                "digraph G {",
                '  rankdir=LR;',
                '  bgcolor="transparent";',
                '  node [shape=box, style="rounded,filled", fontname="Arial", fontsize=10, fontcolor=white, margin="0.12,0.08"];',
                '  edge [fontname="Arial", fontsize=9, color="#64748b", fontcolor="#334155"];',
            ]
            for n in graph["nodes"]:
                label = n["label"].replace("\n", "\\n")
                dot_lines.append(f'  "{n["id"]}" [label="{label}", fillcolor="{n["color"]}"];')
            for e in graph["edges"]:
                dot_lines.append(f'  "{e["source"]}" -> "{e["target"]}" [label="{e["label"]}"];')
            dot_lines.append("}")
            st.graphviz_chart("\n".join(dot_lines), use_container_width=True)
            st.caption("🟡 Retention Offer  |  🔴 Customer Segment  |  🔵 Eligible Plan")
        else:
            st.info("The Neo4j offer-segment-plan graph will appear and update automatically here after each analysis.")

    st.subheader("🔍 LangGraph Execution Trace")
    trace_box = st.container(height=280, border=True)
    with trace_box:
        if not st.session_state.last_traces:
            st.caption("Tool calls and reasoning steps will appear here.")
        else:
            for ev in st.session_state.last_traces:
                title = f"Step {ev['iteration']} — {ev['action']}"
                if ev.get("tool_name"):
                    title += f" (`{ev['tool_name']}`)"
                with st.expander(title, expanded=False):
                    st.write(f"**Reasoning:** {ev.get('reasoning', '')}")
                    if ev.get("tool_output"):
                        st.json(ev["tool_output"])