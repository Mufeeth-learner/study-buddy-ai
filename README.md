# StudyBuddy AI - GenAI Capstone Project

An AI study and career assistant. Upload your notes (PDF/TXT), then chat with an agent that can
search your documents, quiz you, summarize, coach your career, do math, and manage a study planner.

**Live demo:** <paste your Streamlit URL here>
**Demo video:** <paste your video link here>

## Capstone requirements covered
| Requirement | Where it is implemented |
|---|---|
| LLM API integration | Groq Llama 3.3 70B via the `groq` SDK, key kept in env/secrets (`assistant.py`, `app.py`) |
| Prompt engineering | Four role-based system prompts (Tutor, Quiz Master, Career Coach, Summarizer) with tool rules, output format and grounding/citation instructions (`MODES` in `assistant.py`) |
| RAG | PDF/TXT loading, sentence-aware chunking, MiniLM embeddings, ChromaDB vector search (`rag.py`) |
| Tools / function calling | `search_documents`, `calculator`, `get_current_datetime`, and three SQLite study-planner tools (`tools.py`) |
| Agent | Understand -> Decide -> Use Tool -> Process Result -> Respond loop with memory, step limit and a visible "Agent steps" trace (`assistant.py`) |

## Architecture
![Architecture](docs/architecture.png)

```mermaid
flowchart LR
  U["User"] --> UI["Streamlit UI"]
  UI --> A["Agent loop: modes + memory + step limit"]
  A <-->|"prompt, tool calls, answers"| L["Groq LLM API"]
  A --> T["Toolkit"]
  T --> S["search_documents"]
  T --> C["calculator, date/time"]
  T --> D[("SQLite study tasks")]
  S --> V[("ChromaDB vectors")]
  F["PDF / TXT upload"] --> K["Chunking"] --> E["Embeddings"] --> V
```

## How a request flows
1. The user picks a mode and asks something, for example "Quiz me on my notes and add 'revise unit 2' to my tasks."
2. The agent sends the mode's system prompt, the chat history and the tool schemas to the LLM.
3. The LLM decides to call tools, for instance `search_documents`, which retrieves the top-k chunks from ChromaDB.
4. Tool results go back to the LLM, which can chain more tools (`add_study_task`) before answering.
5. The final answer is shown with an expandable list of the tool calls used.

## Safety and design decisions
- Each visitor gets a private in-memory vector DB and task DB, so uploads are never shared between users
- Calculator uses `ast` parsing (no `eval`); only allow-listed tools run; SQL is parameterized
- Step limit (6) and message-history trimming; answers must cite retrieved passages or admit "not found"
- Demo key is capped at 25 messages per session; users can paste their own free Groq key
- Limitations: small embedding model, scanned PDFs without text are not supported, the LLM can still misjudge which tool to use

## Run locally
```bash
pip install -r requirements.txt
export GROQ_API_KEY=your_key        # Windows PowerShell: $env:GROQ_API_KEY="your_key"
streamlit run app.py
python test_studybuddy.py           # offline tests
```
Try `sample_docs/photosynthesis_notes.txt`. The first run downloads a small embedding model (~80 MB).

## Deploy (Streamlit Community Cloud)
Push to GitHub, create the app at https://share.streamlit.io with main file `app.py`, and add
`GROQ_API_KEY = "your_key"` in Advanced settings > Secrets.

## Future work
Streaming responses, saved sessions, more file types, and a re-ranking step to improve retrieval.
