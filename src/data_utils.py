"""Shared data loading and cleaning for RETECO 1a. Everyone imports from here."""
import json
import re
from pathlib import Path
import html


DOC_ID_KEYS = ["id", "doc_id", "docid", "_id"]
DOC_TEXT_KEYS = ["text", "contents", "content", "body"]
QID_KEYS = ["id", "query_id", "qid"]
QTEXT_KEYS = ["query", "question", "text"]


def pick(rec, candidates, what):
    for k in candidates:
        if k in rec:
            return rec[k]
    raise KeyError(f"No {what} key. Keys in record: {list(rec)}. Edit the *_KEYS lists at the top.")


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


URL = re.compile(r"https?://\S+")


TAG = re.compile(r"<[^>]+>")


def clean(text, strip_urls=False, strip_html=False):
    if strip_html:
        text = html.unescape(TAG.sub(" ", text))
    if strip_urls:
        text = URL.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


def load_domain(data_dir, domain, split, strip_urls=False, strip_html=False, title_only=False):
    d = Path(data_dir) / "track1_tempo" / domain
    docs = list(read_jsonl(d / "documents.jsonl"))
    doc_ids = [str(pick(r, DOC_ID_KEYS, "document id")) for r in docs]
    doc_texts = [clean(str(pick(r, DOC_TEXT_KEYS, "document text")), strip_urls, strip_html) for r in docs]
    qs = list(read_jsonl(d / f"examples_{split}.jsonl"))
    q_ids = [str(pick(r, QID_KEYS, "query id")) for r in qs]
    q_texts = []
    for r in qs:
        raw = str(pick(r, QTEXT_KEYS, "query text"))
        if title_only:
            raw = raw.split("\n")[0]  # must happen before clean(), which removes newlines
        q_texts.append(clean(raw, strip_urls, strip_html))
    qrels = {}
    with open(d / f"qrels_{split}.txt", encoding="utf-8") as f:
        for ln in f:
            p = ln.split()
            if len(p) >= 4:
                qrels.setdefault(p[0], {})[p[2]] = int(p[3])
    return doc_ids, doc_texts, q_ids, q_texts, qrels