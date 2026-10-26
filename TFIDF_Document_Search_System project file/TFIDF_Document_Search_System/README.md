# TF-IDF Document Search System

A complete NLP mini-project based on the supplied abstract. It demonstrates:
- Text cleaning
- Tokenization
- Stop-word removal
- Lightweight stemming
- TF-IDF feature extraction
- Cosine similarity
- Document ranking
- Keyword highlighting
- Document upload and management
- Search history
- Statistics dashboard
- Document preprocessing viewer

## Run in VS Code / PowerShell

```powershell
cd TFIDF_Document_Search_System
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py
```

Then open: http://127.0.0.1:5000

If PowerShell blocks activation, use:
```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

## Project flow

Documents -> Cleaning -> Tokenization -> Stop-word Removal -> Stemming
-> TF-IDF Vectors -> Query Vector -> Cosine Similarity -> Ranking -> Results

## Input
TXT files can be uploaded from the dashboard.

## Suggested demo queries
- machine learning
- natural language processing
- document search
- artificial intelligence
- data analysis

The project is intentionally kept beginner-friendly while providing a polished frontend.
