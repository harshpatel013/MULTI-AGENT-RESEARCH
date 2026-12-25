# Multi-Agent Research

Ask a question, and a team of AI agents searches the web and your own documents, checks the claims against the sources, and looks for patterns. **No report is written until a human approves the findings.**

Built with LangGraph, FastAPI, PostgreSQL and Docker.

![Progress of the five steps: three agents are done and the run is waiting for the user](images/pipeline.png)

*The researcher needed three attempts to satisfy the fact-checker. Now the run is waiting for a person to approve the findings.*

## Why it is built this way

A single AI prompt can state wrong things with confidence. This project splits the work so that mistakes have more chances to be caught:

- **One agent checks another.** The fact-checker compares each finding with the source text. If a claim is not supported, the researcher has to try again, up to 3 attempts in total.
- **Problems stay visible.** If some claims still fail after the last attempt, they are shown to the reviewer, and the writer is told to list them under "Unverified claims".
- **A person decides.** The run pauses for your approval before the report is written.
- **Runs are saved.** Each step is stored in PostgreSQL, so you can restart the server while a run waits for approval and still approve it afterwards.

## How it works

```mermaid
flowchart TD
    Q([Your question]) --> R[Researcher]
    W[(Web search)] --> R
    D[(Your documents)] --> R
    R --> F{Fact-checker}
    F -- "Issues found: try again" --> R
    F -- "Supported, or 3 attempts used" --> A[Analyst]
    A --> H{Human review}
    H -- Approve --> T[Writer]
    H -- Reject --> X([Stop, no report])
    T --> P([Final report])
```

| Step | What it does |
| --- | --- |
| Researcher | Answers using only the sources found, with citations: `[1]` for web pages, `[D1]` for your documents |
| Fact-checker | Checks every finding against the source text and lists the problems |
| Analyst | Adds insights and points out what the sources do not cover |
| Human review | Pauses the run until you approve or reject |
| Writer | Turns the approved findings into a short report |

The web page shows each agent's progress live while it works.

### Example report

The numbers point to the sources, which are listed at the end of each report. This picture shows the first part of a report.

![The first part of a finished report, with a citation for every finding](images/report.png)

## Tech stack

| Part | Tool |
| --- | --- |
| Agent workflow | LangGraph |
| Language model | `openai/gpt-oss-120b` on Groq |
| Web search | Tavily |
| Document search (RAG) | Chroma, with `all-MiniLM-L6-v2` embeddings |
| Backend | FastAPI, with streaming responses |
| Saved runs | PostgreSQL |
| Web page | HTML, CSS and JavaScript, no framework |
| Packaging | Docker Compose |

## Run it yourself

You need [Git](https://git-scm.com/downloads), [Docker Desktop](https://www.docker.com/products/docker-desktop/), and API keys from [Groq](https://console.groq.com/keys) and [Tavily](https://app.tavily.com). Both have a free plan.

**1. Get the code**

```
git clone https://github.com/harshpatel013/MULTI-AGENT-RESEARCH.git
cd MULTI-AGENT-RESEARCH
```

**2. Add your keys**

Create a file named `.env` in the project folder, with your own keys after the `=` signs:

```
GROQ_API_KEY=
TAVILY_API_KEY=
```

**3. Start it**

```
docker compose up --build
```

The first build downloads several large packages, so it takes a while. Then open <http://localhost:8000>.

### Optional: search your own documents

Without this step, the agents use web search only. To add your own files, you also need Python (the project uses 3.13).

1. Create a folder named `docs` in the project folder and put at least one `.pdf`, `.txt` or `.md` file in it.
2. Build the search index. It asks for a test question at the end, so you can see whether it finds the right text.

   ```
   pip install -r requirements.txt
   python rag.py
   ```

3. Run `docker compose up --build` again, so the index is copied into the container.

If you change your files later, delete the `chroma_db` folder before you run `python rag.py` again. Otherwise the old text stays in the index.

The `.env`, `docs` and `chroma_db` entries are in `.gitignore`, so your keys and documents are not uploaded to GitHub. When you run research, matching parts of your documents are sent to Groq as part of the prompt.

## API

| Request | Body | What it does |
| --- | --- | --- |
| `POST /research` | `{"question": "..."}` | Starts a run and pauses at the human review |
| `POST /approve` | `{"thread_id": "...", "approve": true}` | Approves or rejects the findings |

Both send back one JSON event per line while the agents work. The first event from `/research` contains the `thread_id`. Interactive API docs are at <http://localhost:8000/docs>.

## Project files

| File | Purpose |
| --- | --- |
| `graph.py` | The agents and the workflow that connects them |
| `web_researcher.py` | Web search and the researcher's output format |
| `rag.py` | Builds and searches the document index |
| `api.py` | The FastAPI server |
| `index.html` | The web page |
| `list_models.py` | Lists the models your Groq key can use |
| `Dockerfile`, `docker-compose.yml` | Run the app and the database together |

## Limitations

- The fact-checker is also an AI model, so it can miss mistakes. Check important claims against the sources.
- The free plans limit how many requests you can make.
- There is no login, and the database password is a simple default. It is meant to run on your own computer, not on the public internet as it is.
