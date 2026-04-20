# Multi-Book Knowledge Base (PDF + TXT)

This project is a Streamlit-based RAG app that lets you:

- Upload `.pdf` and `.txt` files
- Build a local Chroma vector database
- Ask questions over uploaded documents
- Generate answers with Gemini

---

## 1) Prerequisites (new machine)

Install these first:

- Python 3.10+
- `pip`
- Git

Optional but recommended:

- `venv` (usually bundled with Python)

---

## 2) Clone project

```bash
git clone https://github.com/Naikgowtham/unthinkle-project.git
cd unthinkle-project
```

---

## 3) Create and activate virtual environment

### Linux / macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Windows (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

---

## 4) Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 5) Configure environment variables

Create `.env` in the project root:

```env
GOOGLE_API_KEY=your_gemini_api_key_here
```

You can copy from `.env.example` if present.

---

## 6) Run frontend app

From project root:

```bash
streamlit run frontend/streamlit_app.py --server.port 8501 --server.headless true
```

Then open:

- `http://localhost:8501`

---

## 7) Run backend (CLI mode)

From project root:

```bash
python backend/app.py
```

Or from `backend/` directory:

```bash
python app.py
```

Backend runs in interactive CLI mode and writes logs to `backend/logs/backend.log`.

---

## 8) Alternative frontend run (from `frontend/` directory)

```bash
streamlit run streamlit_app.py --server.port 8501 --server.headless true
```

If `streamlit` command is not found:

```bash
../.venv/bin/streamlit run streamlit_app.py --server.port 8501 --server.headless true
```

---

## 9) Stop the app

Press `Ctrl + C` in the terminal running Streamlit (or backend CLI).

If needed, force-stop all Streamlit processes:

```bash
pkill -f streamlit
```

---

## 10) Notes

- Uploaded files are stored in `data/`.
- Vector database is stored in `vector_db/`.
- Logs are written under `backend/logs/` and `logs/`.
- Keep `.env` private. Do not commit API keys.

---

## Demo Video

Embedded demo:

![Demo Video](demo/Screencast-from-2026-04-21-01-12-15.gif)
