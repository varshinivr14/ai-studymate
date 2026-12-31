import json
import os
import random
import time

import chromadb
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
client = genai.Client(api_key=os.getenv("LLM_API_KEY"))

# Model names live in .env so you can change them without editing code
LLM_MODEL = os.getenv("LLM_MODEL", "gemini-3.5-flash-lite")
EMBED_MODEL = os.getenv("EMBED_MODEL", "gemini-embedding-001")

NOT_FOUND_MSG = "Sorry, this is not in the uploaded notes."

# ChromaDB saves everything inside the "chroma_db" folder
chroma = chromadb.PersistentClient(path="chroma_db")
collection = chroma.get_or_create_collection("studymate")


# ====================== Chunking ======================
def split_text(text, size=800, overlap=100):
    """Cut text into pieces of about `size` characters.
    Each piece repeats the last `overlap` characters of the previous one,
    so a sentence cut in half is still seen whole in one of the pieces."""
    text = " ".join(text.split())          # remove extra spaces and new lines
    pieces = []
    start = 0
    while start < len(text):
        end = start + size
        pieces.append(text[start:end])
        if end >= len(text):
            break
        start = end - overlap
    return pieces


def chunk_pages(pages):
    """pages = list of {"file", "page", "text"}.
    Chunks never cross a page, so every chunk has exactly one page number."""
    chunks = []
    for p in pages:
        for n, piece in enumerate(split_text(p["text"])):
            if len(piece) < 30:            # skip nearly empty pieces
                continue
            chunks.append({
                "id": f"{p['file']}-p{p['page']}-c{n}",
                "file": p["file"],
                "page": p["page"],
                "text": piece,
            })
    return chunks


# ====================== Embeddings ======================
def _embed_batch(batch, task_type):
    """Embed one batch. If the free-tier limit (429) is hit, wait and retry."""
    for attempt in range(6):
        try:
            result = client.models.embed_content(
                model=EMBED_MODEL,
                contents=batch,
                config=types.EmbedContentConfig(task_type=task_type),
            )
            return [e.values for e in result.embeddings]
        except Exception as e:
            limit_hit = "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e)
            if limit_hit and attempt < 5:
                time.sleep(20)              # wait 20 seconds, then try again
                continue
            raise


def embed_texts(texts, task_type="RETRIEVAL_DOCUMENT"):
    """Turn a list of texts into a list of vectors (lists of numbers)."""
    vectors = []
    for i in range(0, len(texts), 50):     # send 50 texts at a time
        vectors.extend(_embed_batch(texts[i:i + 50], task_type))
    return vectors


# ====================== Vector DB ======================
def index_chunks(chunks):
    """Embed the chunks and store them with file and page as metadata.
    Chunks already in ChromaDB are skipped, and each batch of 50 is saved
    as soon as it is ready, so a failure never loses the finished batches."""
    if not chunks:
        return 0
    existing = set(collection.get(ids=[c["id"] for c in chunks])["ids"])
    new = [c for c in chunks if c["id"] not in existing]

    for i in range(0, len(new), 50):
        batch = new[i:i + 50]
        vectors = embed_texts([c["text"] for c in batch])
        collection.upsert(                  # upsert = add, or update if the id exists
            ids=[c["id"] for c in batch],
            documents=[c["text"] for c in batch],
            embeddings=vectors,
            metadatas=[{"file": c["file"], "page": c["page"]} for c in batch],
        )
    return len(chunks)


def search(question, n_results=5, file=None):
    """Find the chunks closest in meaning to the question.
    If `file` is given, only chunks from that PDF are searched."""
    q_vec = embed_texts([question], "RETRIEVAL_QUERY")[0]
    kwargs = {"query_embeddings": [q_vec], "n_results": n_results}
    if file:
        kwargs["where"] = {"file": file}
    res = collection.query(**kwargs)
    return [
        {"text": doc, "file": meta["file"], "page": meta["page"]}
        for doc, meta in zip(res["documents"][0], res["metadatas"][0])
    ]


# ====================== Talking to the LLM ======================
def _call_llm(prompt, as_json=False, temperature=0.2):
    """Send a prompt to Gemini and return the reply as text.
    If Gemini is busy (503) or the rate limit is hit (429), wait and try again."""
    config = types.GenerateContentConfig(
        temperature=temperature,
        response_mime_type="application/json" if as_json else "text/plain",
    )
    for attempt in range(4):
        try:
            response = client.models.generate_content(
                model=LLM_MODEL, contents=prompt, config=config
            )
            return response.text or ""
        except Exception as e:
            busy = any(w in str(e) for w in
                       ("503", "429", "UNAVAILABLE", "RESOURCE_EXHAUSTED"))
            if busy and attempt < 3:
                time.sleep(2 * 2 ** attempt)      # wait 2, 4, then 8 seconds
                continue
            raise


def _parse_json(text):
    """Turn the model's reply into Python data (and remove ``` fences if any)."""
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
    return json.loads(text)


def build_context(pages, max_chars=60000):
    """Join page texts with [Page n] labels. For a very long PDF, keep every
    2nd, 3rd... page so the text still fits in one prompt."""
    texts = [
        f"[Page {p['page']}]\n{' '.join(p['text'].split())}"
        for p in pages if p["text"].strip()
    ]
    total = sum(len(t) for t in texts)
    if total > max_chars:
        step = -(-total // max_chars)       # divide and round up
        texts = texts[::step]
    return "\n\n".join(texts)[:max_chars]


# ====================== 1. RAG question answering ======================
QA_PROMPT = """You are a study assistant. Answer the question using ONLY the notes below.
Rules:
- Do not use outside knowledge. Do not guess.
- If the notes do not contain the answer, set "found" to false.
- Explain in simple words.
Return JSON in exactly this form:
{"found": true or false, "answer": "your answer", "sources": [numbers of the sources you used]}

NOTES:
<<NOTES>>

QUESTION: <<QUESTION>>"""


def answer_question(question, file_name):
    """Retrieve the best chunks, ask the LLM, and return the answer + pages."""
    hits = search(question, n_results=5, file=file_name)
    if not hits:
        return {"found": False, "answer": NOT_FOUND_MSG, "sources": []}

    notes = "\n\n".join(
        f"[Source {i}] (file: {h['file']}, page {h['page']})\n{h['text']}"
        for i, h in enumerate(hits, start=1)
    )
    prompt = QA_PROMPT.replace("<<NOTES>>", notes).replace("<<QUESTION>>", question)
    data = _parse_json(_call_llm(prompt, as_json=True, temperature=0))

    if not data.get("found"):
        return {"found": False, "answer": NOT_FOUND_MSG, "sources": []}

    used = [
        hits[n - 1] for n in data.get("sources", [])
        if isinstance(n, int) and 1 <= n <= len(hits)
    ] or hits[:1]

    sources, seen = [], set()
    for h in used:
        key = (h["file"], h["page"])
        if key not in seen:
            seen.add(key)
            sources.append({"file": h["file"], "page": h["page"]})
    sources.sort(key=lambda s: s["page"])
    return {"found": True, "answer": data.get("answer", ""), "sources": sources}


# ====================== 2. Summary ======================
SUMMARY_PROMPT = """You are a study assistant. Summarise the notes below for a student revising for an exam.
Use ONLY the notes. Do not add outside facts.
Write clean Markdown with these parts:
1. A short overview paragraph
2. "Key topics" as bullet points
3. "Key terms" as bullet points (term: simple meaning)
4. "Quick revision points" as 5 short bullets
Mention page numbers like (p. 3) where useful.

NOTES:
<<NOTES>>"""


def generate_summary(pages):
    prompt = SUMMARY_PROMPT.replace("<<NOTES>>", build_context(pages))
    return _call_llm(prompt, temperature=0.2)


# ====================== 3. Quiz ======================
QUIZ_PROMPT = """Create <<N>> multiple-choice questions from the notes below for exam practice.
Rules:
- Use ONLY facts that are in the notes.
- Each question has exactly 4 options and exactly one correct option.
- "answer" must be copied exactly from "options".
- "topic" is a short topic name (2 to 4 words) for that question.
- "page" is the page number where the answer is (see the [Page n] labels).
Return JSON in exactly this form:
{"questions": [{"question": "...", "options": ["...", "...", "...", "..."], "answer": "...", "topic": "...", "page": 1}]}

NOTES:
<<NOTES>>"""


def generate_quiz(pages, n=5):
    prompt = QUIZ_PROMPT.replace("<<N>>", str(n)).replace("<<NOTES>>", build_context(pages))
    data = _parse_json(_call_llm(prompt, as_json=True, temperature=0.7))
    items = data.get("questions", []) if isinstance(data, dict) else data

    quiz = []
    for q in items:
        try:
            options = [str(o) for o in q["options"]]
            answer = str(q["answer"])
            if len(options) >= 2 and answer in options:
                random.shuffle(options)     # so the answer is not always in one place
                quiz.append({
                    "question": q["question"],
                    "options": options,
                    "answer": answer,
                    "topic": str(q.get("topic") or "General"),
                    "page": q.get("page"),
                })
        except (KeyError, TypeError):
            continue

    if not quiz:
        raise ValueError("The model did not return valid questions. Please try again.")
    return quiz