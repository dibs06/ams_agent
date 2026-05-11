# AI-OPS AMS — Autonomous Incident Remediation System

An end-to-end **Agentic AI** pipeline for Automated Managed Services (AMS) that clusters historical IT incidents, generates Knowledge Articles, and autonomously remediates live incidents using LangChain tool-calling agents with a real-time Streamlit dashboard.

---

## Architecture Overview

```
incidents.xlsx
      │
      ▼
┌─────────────────────┐
│  service.ipynb      │  TF-IDF + DBSCAN clustering of raw tickets
└─────────────────────┘
      │
      ▼
┌──────────────────────────────────┐
│  priortization_KAgeneration.ipynb│  Cluster scoring + KA generation
└──────────────────────────────────┘
      │
      ├──► full_dbscan_output.csv
      ├──► ranked_clusters.csv
      └──► knowledge_articles.json
                │
                ▼
┌──────────────────────┐
│  EKG_create_show.ipynb│  Enterprise Knowledge Graph (vis.js)
└──────────────────────┘
      │
      └──► ekg.html
                │
                ▼
┌───────────────────┐
│  ams_dashboard.py │  LangChain Agent + Streamlit Live Dashboard
└───────────────────┘
```

---

## Pipeline Steps

### 1. `service.ipynb` — Incident Clustering
- Loads raw incident data from `incidents.xlsx`
- Builds a `combined_text` feature from title, issue type, root cause, remediation steps, and operational metadata
- Applies **TF-IDF vectorization** (500 features) followed by **DBSCAN** (cosine distance)
- Produces 11 clusters + noise class (`-1`) with a silhouette score of **0.82**
- Saves output to `full_dbscan_output.csv`

### 2. `priortization_KAgeneration.ipynb` — Cluster Ranking + KA Generation
- Scores each cluster on a weighted priority formula:
  ```
  priority_score = (volume × 0.4) + (severity × 0.4) + (recurrence × 0.2)
  ```
- Selects the **Top 5 priority clusters** for KA generation
- Generates structured Knowledge Articles (KAs) from the most common root cause and remediation pattern per cluster
- Saves `ranked_clusters.csv` and `knowledge_articles.json`

### 3. `EKG_create_show.ipynb` — Enterprise Knowledge Graph
- Builds a directed graph using **NetworkX** from `knowledge_articles.json`
- Graph structure: `Incident → RootCause → Remediation → Agent → Validation`
- Exports an interactive **PyVis** visualisation to `ekg.html`

### 4. `ams_dashboard.py` — Live Remediation Agent + Dashboard
- LangChain **tool-calling agent** powered by **Groq (llama-3.1-8b-instant)**
- Agent reads an incident, matches it to the best KA, and executes all remediation steps using the correct tools
- Real-time **Streamlit** dashboard showing execution steps, status, and outcome metrics

---

## Knowledge Articles (Top 5 Clusters)

| KA | Issue | Cluster | Tool(s) Used |
|----|-------|---------|--------------|
| KA_3 | API Gateway 504 timeout | 3 | `APIGatewayTool`, `AppServerTool`, `DBTool` |
| KA_6 | CPU spike / runaway process | 6 | `LinuxTool`, `AppServerTool` |
| KA_2 | Auth service OOM / CrashLoopBackOff | 2 | `KubernetesTool` |
| KA_7 | Memory leak / heap exhaustion | 7 | `AppServerTool` |
| KA_9 | DB connection pool exhausted | 9 | `DBTool` |

---

## Remediation Tools

| Tool | System | Key Operations |
|------|--------|----------------|
| `DBTool` | Oracle DB | restart pool, kill long queries, increase pool size |
| `KubernetesTool` | Kubernetes | check pod status, force restart, increase memory limits |
| `LinuxTool` | Linux Server | identify CPU process, kill runaway, analyse input |
| `APIGatewayTool` | API Gateway | check upstream health, increase timeout, review logs |
| `AppServerTool` | JBoss / Microservices | heap dump, restart server, apply patch, add validation |

---

## Dashboard Features

- Paste any incident and click **Run Agent**
- Live step-by-step execution trace showing tool calls and results
- Auto-detection of `RESOLVED` or `ESCALATED` status
- Metrics: Autonomous Resolution Rate, Average MTTR, Tools Called
- Charts: Resolved vs Escalated pie, MTTR per incident bar, Tools used per incident
- Incident log table with KA matched, status, and MTTR

---

## Project Structure

```
service agent/
├── incidents.xlsx                    # Raw incident dataset (200 tickets)
├── service.ipynb                     # Step 1: DBSCAN clustering
├── priortization_KAgeneration.ipynb  # Step 2: Cluster ranking + KA generation
├── EKG_create_show.ipynb             # Step 3: Knowledge graph builder
├── ams_dashboard.py                  # Step 4: Streamlit agent dashboard
├── knowledge_articles.json           # Generated KAs (5 articles)
├── full_dbscan_output.csv            # All tickets with cluster labels
├── ranked_clusters.csv               # Clusters ranked by priority score
├── tickets_dbscan_clustered.csv      # Cleaned clustered ticket dataset
├── ekg.html                          # Interactive knowledge graph
└── lib/                              # vis.js bindings for EKG
```

---

## Setup & Installation

```bash
pip install streamlit langchain langchain-groq langchain-core \
            pandas plotly networkx pyvis scikit-learn openpyxl
```

### Run the Dashboard

```bash
streamlit run ams_dashboard.py
```

Enter your **Groq API key** in the sidebar. Get one free at [console.groq.com](https://console.groq.com).

---

## Sample Incidents to Try

```
Ticket: TKT-3001
Title: Database connection timeout
Description: Application unable to connect to Oracle DB. Connection pool exhausted.
Severity: P1 | System: Oracle DB
```

```
Ticket: TKT-3002
Title: Authentication service down
Description: Users unable to log in. Auth pod in CrashLoopBackOff. OOMKilled.
Severity: P1 | System: Kubernetes Auth Service
```

```
Ticket: TKT-3003
Title: CPU spike on application server
Description: CPU at 98%. Runaway process. Malformed input suspected.
Severity: P2 | System: Linux Application Server
```

---

## Key Design Decisions

- **DBSCAN over K-Means** — handles noise/one-off incidents (printer issues, VPN drops) as outliers (`-1`) without forcing them into a cluster
- **TF-IDF over embeddings** — lightweight, interpretable, no external API needed for clustering
- **Groq (llama-3.1-8b)** in the dashboard — fast inference, free tier available, sufficient for tool-calling
- **SMOTE not applied** — clustering is unsupervised; class imbalance handling is not relevant here
- **KA generation is template-based** — uses most common root cause + remediation per cluster, keeping it deterministic and auditable

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Clustering | scikit-learn (TF-IDF + DBSCAN) |
| KA Generation | Python (pandas + Counter) |
| Knowledge Graph | NetworkX + PyVis |
| Agent Framework | LangChain (tool-calling agent) |
| LLM | Groq — llama-3.1-8b-instant |
| Dashboard | Streamlit + Plotly |
