from flask import Flask, render_template, request, jsonify
from pathlib import Path
from datetime import datetime
import re, json, math
from collections import Counter

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    SKLEARN_OK = True
except Exception:
    SKLEARN_OK = False

app = Flask(__name__)
BASE = Path(__file__).resolve().parent
DOC_DIR = BASE / "data" / "documents"
HISTORY_FILE = BASE / "data" / "history.json"
DOC_DIR.mkdir(parents=True, exist_ok=True)

# Common English stop words. Keeping them locally makes the project work without
# downloading NLTK corpora.
STOP_WORDS = set("""
a an the and or but if while with without for from to of in on at by as is are was were be been being
this that these those it its into about over after before between through during above below up down
out off again further then once here there when where why how all any both each few more most other
some such no nor not only own same so than too very can will just should now i me my we our you your
he him his she her they them their what which who whom am do does did doing have has had having
because until against among under
""".split())

def clean_text(text):
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\d+", " ", text)
    return re.sub(r"\s+", " ", text).strip()

def tokenize(text):
    return re.findall(r"\b[a-z]{2,}\b", text.lower())

def remove_stopwords(tokens):
    return [t for t in tokens if t not in STOP_WORDS]

def stem_word(word):
    # Lightweight suffix stemmer for an educational NLP demo.
    for suffix in ("ingly", "edly", "ment", "ness", "ation", "ions", "ing", "ed", "ly", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[:-len(suffix)]
    return word

def preprocess(text):
    cleaned = clean_text(text)
    tokens = tokenize(cleaned)
    filtered = remove_stopwords(tokens)
    stemmed = [stem_word(t) for t in filtered]
    return cleaned, tokens, filtered, stemmed

def load_documents():
    docs = []
    for p in sorted(DOC_DIR.glob("*.txt")):
        raw = p.read_text(encoding="utf-8", errors="ignore")
        cleaned, tokens, filtered, stemmed = preprocess(raw)
        docs.append({
            "name": p.name, "text": raw, "cleaned": cleaned,
            "tokens": tokens, "filtered": filtered, "stemmed": stemmed,
            "words": len(tokens), "unique": len(set(tokens))
        })
    return docs

def read_history():
    if not HISTORY_FILE.exists():
        return []
    try:
        return json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
    except Exception:
        return []

def save_history(query, count):
    history = read_history()
    history.insert(0, {"query": query, "count": count, "time": datetime.now().strftime("%d %b %Y, %I:%M %p")})
    HISTORY_FILE.write_text(json.dumps(history[:20], indent=2), encoding="utf-8")


def dashboard_summary(docs):
    terms = Counter()
    for d in docs:
        for word in d["stemmed"]:
            if len(word) >= 3 and word not in STOP_WORDS:
                terms[word] += 1
    return {
        "documents": len(docs),
        "total_words": sum(d["words"] for d in docs),
        "vocabulary": len({w for d in docs for w in d["stemmed"] if w}),
        "average_words": round(sum(d["words"] for d in docs) / len(docs), 1) if docs else 0,
        "top_terms": [
            {"term": term, "count": count} for term, count in terms.most_common(8)
        ],
        "search_count": len(read_history())
    }


def fallback_search(docs, query):
    q_clean, _, _, q_stem = preprocess(query)
    qset = Counter(q_stem)
    results = []
    for d in docs:
        dset = Counter(d["stemmed"])
        common = sum(min(qset[k], dset[k]) for k in qset)
        denom = math.sqrt(sum(v*v for v in qset.values()) * sum(v*v for v in dset.values()))
        score = common / denom if denom else 0
        results.append((d, score))
    return sorted(results, key=lambda x: x[1], reverse=True)

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/documents")
def documents():
    docs = load_documents()
    return jsonify({
        "documents": [{"name": d["name"], "words": d["words"], "unique": d["unique"]} for d in docs],
        "count": len(docs),
        "words": sum(d["words"] for d in docs),
        "unique": len(set(w for d in docs for w in d["tokens"]))
    })

@app.route("/api/search", methods=["POST"])
def search():
    payload = request.get_json(silent=True) or {}
    query = str(payload.get("query", "")).strip()
    if not query:
        return jsonify({"error": "Please enter a search query."}), 400

    docs = load_documents()
    if not docs:
        return jsonify({"error": "No documents found. Upload TXT documents first."}), 400

    if SKLEARN_OK:
        corpus = [d["cleaned"] for d in docs]
        vectorizer = TfidfVectorizer(stop_words=list(STOP_WORDS), ngram_range=(1, 2))
        matrix = vectorizer.fit_transform(corpus)
        qvec = vectorizer.transform([clean_text(query)])
        scores = cosine_similarity(qvec, matrix).flatten()
        ranked = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)
    else:
        ranked = fallback_search(docs, query)

    save_history(query, len(docs))
    qwords = [w for w in tokenize(query) if w not in STOP_WORDS]

    output = []
    for d, score in ranked:
        if score <= 0:
            continue
        snippet = d["text"].replace("\n", " ").strip()
        if len(snippet) > 260:
            snippet = snippet[:260].rsplit(" ", 1)[0] + "…"
        for word in qwords:
            snippet = re.sub(rf"(?i)\b({re.escape(word)})\b", r"<mark>\1</mark>", snippet)
        output.append({
            "name": d["name"], "score": round(float(score) * 100, 2),
            "snippet": snippet, "words": d["words"], "unique": d["unique"]
        })

    return jsonify({
        "query": query, "results": output,
        "processed_query": preprocess(query)[3],
        "total": len(output)
    })

@app.route("/api/upload", methods=["POST"])
def upload():
    files = request.files.getlist("files")
    added = []
    for f in files:
        if not f or not f.filename.lower().endswith(".txt"):
            continue
        safe = re.sub(r"[^A-Za-z0-9_.-]", "_", Path(f.filename).name)
        f.save(DOC_DIR / safe)
        added.append(safe)
    return jsonify({"added": added, "count": len(added)})

@app.route("/api/history")
def history():
    return jsonify(read_history())

@app.route("/api/dashboard")
def dashboard():
    docs = load_documents()
    summary = dashboard_summary(docs)
    summary["search_activity"] = read_history()[:5]
    return jsonify(summary)

@app.route("/api/document/<path:name>")
def document(name):
    safe = Path(name).name
    p = DOC_DIR / safe
    if not p.exists():
        return jsonify({"error": "Document not found"}), 404
    raw = p.read_text(encoding="utf-8", errors="ignore")
    cleaned, tokens, filtered, stemmed = preprocess(raw)
    return jsonify({
        "name": safe, "text": raw, "cleaned": cleaned,
        "tokens": tokens[:120], "filtered": filtered[:120],
        "stemmed": stemmed[:120],
        "summary": raw.replace("\n", " ")[:500] + ("…" if len(raw) > 500 else "")
    })

if __name__ == "__main__":
    app.run(debug=False, use_reloader=False)
