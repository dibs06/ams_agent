import os
import json
import time
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from langchain.tools import tool
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

# ── Page config ──────────────────────────────────────────────────
st.set_page_config(
    page_title="AI-OPS AMS Dashboard",
    page_icon="🤖",
    layout="wide"
)

st.markdown("""
<style>
.metric-card {
    background: #1e1e2e;
    border-radius: 10px;
    padding: 20px;
    text-align: center;
    border: 1px solid #333;
}
.resolved { color: #00ff88; font-size: 28px; font-weight: bold; }
.escalated { color: #ff4444; font-size: 28px; font-weight: bold; }
.step-box {
    background: #1a1a2e;
    border-left: 3px solid #7c3aed;
    padding: 8px 12px;
    margin: 4px 0;
    border-radius: 0 6px 6px 0;
    font-family: monospace;
    font-size: 13px;
}
</style>
""", unsafe_allow_html=True)

# ── Session state init ───────────────────────────────────────────
if "log" not in st.session_state:
    st.session_state.log = []
if "total_resolved" not in st.session_state:
    st.session_state.total_resolved = 0
if "total_escalated" not in st.session_state:
    st.session_state.total_escalated = 0
if "mttr_list" not in st.session_state:
    st.session_state.mttr_list = []
if "steps_log" not in st.session_state:
    st.session_state.steps_log = []

# ── Load KAs ────────────────────────────────────────────────────
@st.cache_resource
def load_kas():
    with open("knowledge_articles.json", "r") as f:
        kas = json.load(f)
    if isinstance(kas, list):
        return {k["ka_id"]: k for k in kas}
    return kas

KNOWLEDGE_ARTICLES = load_kas()
KA_CONTEXT = json.dumps(KNOWLEDGE_ARTICLES, indent=2).replace("{", "{{").replace("}", "}}")

# ── Tools ────────────────────────────────────────────────────────
@tool
def DBTool(operation: str) -> str:
    """Executes database operations. Operations: restart_connection_pool,
    kill_long_running_queries, increase_pool_size, monitor_query_performance,
    investigate_db_performance"""
    ops = {
        "restart_connection_pool":    "[DB] Restarting connection pool service... Pool restarted. Active connections: 0. Ready.",
        "kill_long_running_queries":  "[DB] Scanning for long-running queries... Found 3 exceeding threshold. Killed successfully.",
        "increase_pool_size":         "[DB] Increasing connection pool size from 50 to 150... Configuration updated and applied.",
        "monitor_query_performance":  "[DB] Monitoring query performance... Avg query time: 120ms. All within threshold.",
        "investigate_db_performance": "[DB] Investigating DB performance... I/O wait: 12%. No critical issues found.",
    }
    op = operation.lower().replace(" ", "_")
    return ops.get(op, f"[DB] Executing '{operation}'... Completed successfully.")

@tool
def KubernetesTool(operation: str) -> str:
    """Executes Kubernetes operations. Operations: check_pod_status,
    force_restart_pod, increase_memory_limits, review_oom_logs"""
    ops = {
        "check_pod_status":       "[K8s] Checking pod status... auth-service: CrashLoopBackOff. Restarts: 5. Last exit: OOMKilled.",
        "force_restart_pod":      "[K8s] Force restarting auth-service pod... Pod terminated. New pod scheduled. Status: Running.",
        "increase_memory_limits": "[K8s] Updating memory limits... Limit increased from 512Mi to 1Gi. Applied to deployment.",
        "review_oom_logs":        "[K8s] Reviewing OOM kill logs... auth-service exceeded memory limit at 02:34 UTC. Heap exhaustion confirmed.",
    }
    op = operation.lower().replace(" ", "_")
    return ops.get(op, f"[K8s] Executing '{operation}'... Completed successfully.")

@tool
def LinuxTool(operation: str) -> str:
    """Executes Linux server operations. Operations: identify_high_cpu_process,
    kill_runaway_process, analyse_malformed_input, check_system_resources"""
    ops = {
        "identify_high_cpu_process": "[Linux] Running top... PID 4821 consuming 98% CPU. Process: data-processor. Started: 03:12 UTC.",
        "kill_runaway_process":      "[Linux] Killing PID 4821... Process terminated. CPU dropped to 8%. System stable.",
        "analyse_malformed_input":   "[Linux] Analysing input logs... Found malformed JSON payload at 03:11 UTC triggering infinite loop.",
        "check_system_resources":    "[Linux] Checking resources... CPU: 9%, Memory: 44%, Disk: 61%. All normal.",
    }
    op = operation.lower().replace(" ", "_")
    return ops.get(op, f"[Linux] Executing '{operation}'... Completed successfully.")

@tool
def APIGatewayTool(operation: str) -> str:
    """Executes API Gateway operations. Operations: check_upstream_service_health,
    increase_gateway_timeout, check_error_rates, review_gateway_logs"""
    ops = {
        "check_upstream_service_health": "[APIGateway] Checking upstream... payment-service: DEGRADED (avg 8200ms). inventory-service: OK.",
        "increase_gateway_timeout":      "[APIGateway] Increasing timeout from 5s to 30s... Configuration updated. Applied to all routes.",
        "check_error_rates":             "[APIGateway] Checking error rates... 504 rate dropped from 34% to 2% after timeout increase.",
        "review_gateway_logs":           "[APIGateway] Reviewing logs... Upstream timeouts began at 14:22 UTC. Correlated with DB slowness.",
    }
    op = operation.lower().replace(" ", "_")
    return ops.get(op, f"[APIGateway] Executing '{operation}'... Completed successfully.")

@tool
def AppServerTool(operation: str) -> str:
    """Executes application server operations. Operations: take_heap_dump,
    restart_application_server, analyse_heap_dump, apply_patch,
    restart_microservice, add_input_validation"""
    ops = {
        "take_heap_dump":            "[AppServer] Taking heap dump... Saved to /var/logs/heapdump_20260427.hprof. Size: 2.1GB.",
        "restart_application_server":"[AppServer] Restarting JBoss... Server stopped. Server started. Status: Running. Heap: 512MB.",
        "analyse_heap_dump":         "[AppServer] Analysing heap dump... Dominant object: HttpSession (1.4GB). Session not invalidated on logout.",
        "apply_patch":               "[AppServer] Applying patch v2.3.1... Patch applied. Server restarted. Memory stable at 620MB.",
        "restart_microservice":      "[AppServer] Restarting payment-service... Service stopped. Service started. Health check: PASSING.",
        "add_input_validation":      "[AppServer] Adding input validation... Rules deployed. Malformed payloads now rejected at entry.",
    }
    op = operation.lower().replace(" ", "_")
    return ops.get(op, f"[AppServer] Executing '{operation}'... Completed successfully.")

tools = [DBTool, KubernetesTool, LinuxTool, APIGatewayTool, AppServerTool]

# ── Build Agent ──────────────────────────────────────────────────
@st.cache_resource
def build_agent(api_key):
    os.environ["GROQ_API_KEY"] = api_key
    llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0)
    system_prompt = f"""
You are an AI-OPS Remediation Agent for an Automated Managed Services system.

Your job:
1. Read the incident provided
2. Match it to the most relevant Knowledge Article (KA) below
3. Execute ALL remediation steps using the available tools in order
4. Run validation steps after remediation
5. End with RESOLVED or ESCALATED status and which KA was used

Rules:
- Always execute steps in the order defined in the KA
- Never skip any remediation step
- Use the correct tool for each step
- Always end with: STATUS: RESOLVED or STATUS: ESCALATED and KA MATCHED: <ka_id>

Available Knowledge Articles:
{KA_CONTEXT}
"""
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
        MessagesPlaceholder(variable_name="agent_scratchpad")
    ])
    agent = create_tool_calling_agent(llm, tools, prompt)
    return AgentExecutor(agent=agent, tools=tools, verbose=False, max_iterations=20, return_intermediate_steps=True)

# ── UI ───────────────────────────────────────────────────────────
st.title("🤖 AI-OPS AMS — Live Remediation Dashboard")
st.markdown("Paste an incident → Agent matches KA → Executes tools → Dashboard updates")
st.divider()

# Sidebar — API Key
with st.sidebar:
    st.header("⚙️ Configuration")
    api_key = st.text_input("Groq API Key", type="password", placeholder="gsk_...")
    st.divider()
    st.header("📋 Sample Incidents")
    samples = {
        "DB Connection Timeout": "Ticket: TKT-3001\nTitle: Database connection timeout\nDescription: Application unable to connect to Oracle DB. Connection pool exhausted.\nSeverity: P1\nSystem: Oracle DB",
        "Auth Service Down":     "Ticket: TKT-3002\nTitle: Authentication service down\nDescription: Users unable to log in. Auth pod in CrashLoopBackOff. OOMKilled.\nSeverity: P1\nSystem: Kubernetes Auth Service",
        "CPU Spike":             "Ticket: TKT-3003\nTitle: CPU spike on application server\nDescription: CPU at 98%. Runaway process. Malformed input suspected.\nSeverity: P2\nSystem: Linux Application Server",
        "API Gateway 504":       "Ticket: TKT-3004\nTitle: API gateway returning 504\nDescription: End users receiving 504 errors. Payment service degraded. DB slowness suspected.\nSeverity: P1\nSystem: API Gateway",
        "Memory Leak":           "Ticket: TKT-3005\nTitle: Memory leak in application server\nDescription: JVM heap growing continuously. Application unresponsive.\nSeverity: P2\nSystem: JBoss Application Server",
    }
    selected = st.selectbox("Load sample", ["-- select --"] + list(samples.keys()))

# ── Top metrics row ──────────────────────────────────────────────
col1, col2, col3, col4 = st.columns(4)
total = st.session_state.total_resolved + st.session_state.total_escalated
auto_rate = round((st.session_state.total_resolved / total * 100), 1) if total > 0 else 0
avg_mttr = round(sum(st.session_state.mttr_list) / len(st.session_state.mttr_list), 1) if st.session_state.mttr_list else 0
baseline_mttr = 45

col1.metric("Total Incidents Run", total)
col2.metric("Autonomous Resolution Rate", f"{auto_rate}%", delta=f"+{auto_rate}% vs 0% baseline" if auto_rate > 0 else None)
col3.metric("Avg MTTR", f"{avg_mttr} min", delta=f"{avg_mttr - baseline_mttr} min vs {baseline_mttr}min baseline" if avg_mttr > 0 else None)
col4.metric("Repetitive Incidents Reduced", f"{min(auto_rate, 100)}%")

st.divider()

# ── Input + Run ──────────────────────────────────────────────────
col_left, col_right = st.columns([1, 1])

with col_left:
    st.subheader("📥 Incident Input")
    default_text = samples[selected] if selected != "-- select --" else ""
    incident_input = st.text_area("Paste incident here", value=default_text, height=180)
    run_btn = st.button("▶ Run Agent", type="primary", disabled=not api_key or not incident_input)

with col_right:
    st.subheader("🔧 Agent Execution Steps")
    steps_placeholder = st.empty()

# ── Run agent ────────────────────────────────────────────────────
if run_btn:
    with st.spinner("Agent running..."):
        try:
            agent_executor = build_agent(api_key)
            start_time = time.time()

            # Capture intermediate steps
            result = agent_executor.invoke({"input": incident_input})
            elapsed = round((time.time() - start_time) / 60, 1)
            elapsed_mins = max(elapsed, 0.5)

            # Parse output
            output = result.get("output", "")
            steps = result.get("intermediate_steps", [])
            status = "RESOLVED" if "RESOLVED" in output.upper() else "ESCALATED"

            # Extract KA matched
            ka_matched = "Unknown"
            for ka_id in KNOWLEDGE_ARTICLES:
                if ka_id.lower() in output.lower():
                    ka_matched = ka_id
                    break

            # Extract tool calls from intermediate steps
            tool_calls = []
            for action, observation in steps:
                tool_calls.append({
                    "tool": action.tool,
                    "input": action.tool_input,
                    "output": observation
                })

            # Update session state
            if status == "RESOLVED":
                st.session_state.total_resolved += 1
            else:
                st.session_state.total_escalated += 1
            st.session_state.mttr_list.append(elapsed_mins)
            st.session_state.log.append({
                "Ticket": incident_input.split("\n")[0][:40],
                "KA Matched": ka_matched,
                "Tools Used": len(tool_calls),
                "Status": status,
                "MTTR (min)": elapsed_mins,
            })

            # Show steps in right column
            with steps_placeholder.container():
                for i, tc in enumerate(tool_calls, 1):
                    st.markdown(f"""
                    <div class="step-box">
                    <b>Step {i}</b> → <code>{tc['tool']}</code> :: {tc['input'].get('operation','')}<br>
                    <span style="color:#aaa">{tc['output']}</span>
                    </div>
                    """, unsafe_allow_html=True)

            # Status banner
            st.divider()
            if status == "RESOLVED":
                st.success(f"✅ RESOLVED — KA Matched: {ka_matched} — MTTR: {elapsed_mins} min — Tools called: {len(tool_calls)}")
            else:
                st.error(f"🚨 ESCALATED — KA Matched: {ka_matched} — Requires human review")

            st.rerun()

        except Exception as e:
            st.error(f"Error: {str(e)}")

# ── Charts ───────────────────────────────────────────────────────
if st.session_state.log:
    st.divider()
    st.subheader("📊 Outcome Metrics")

    df_log = pd.DataFrame(st.session_state.log)

    c1, c2, c3 = st.columns(3)

    # Pie — resolved vs escalated
    with c1:
        fig_pie = px.pie(
            values=[st.session_state.total_resolved, st.session_state.total_escalated],
            names=["Autonomous", "Escalated"],
            color_discrete_sequence=["#00ff88", "#ff4444"],
            title="Autonomous vs Escalated"
        )
        fig_pie.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="white")
        st.plotly_chart(fig_pie, use_container_width=True)

    # Bar — MTTR per incident
    with c2:
        fig_mttr = px.bar(
            df_log, x=df_log.index, y="MTTR (min)",
            color="Status",
            color_discrete_map={"RESOLVED": "#00ff88", "ESCALATED": "#ff4444"},
            title="MTTR per Incident"
        )
        fig_mttr.add_hline(y=baseline_mttr, line_dash="dash", line_color="orange",
                           annotation_text="Baseline 45min")
        fig_mttr.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="white")
        st.plotly_chart(fig_mttr, use_container_width=True)

    # Bar — tools used per incident
    with c3:
        fig_tools = px.bar(
            df_log, x=df_log.index, y="Tools Used",
            color="KA Matched",
            title="Tools Called per Incident"
        )
        fig_tools.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="white")
        st.plotly_chart(fig_tools, use_container_width=True)

    # Incident log table
    st.subheader("📋 Incident Log")
    st.dataframe(df_log, use_container_width=True)
