"""Mars: a session-local, source-grounded document assistant.

Run with ``streamlit run app.py``. Documents, API keys, indexes, and chats stay in
the active Streamlit session; this app does not write them to disk.
"""
from __future__ import annotations

import csv
import hashlib
import html
import io
import json
import os
import re
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from html.parser import HTMLParser
from typing import Any

import streamlit as st


st.set_page_config(page_title="Mars · Document research", page_icon=":material/menu_book:", layout="wide")


@dataclass
class Passage:
    source_id: str
    name: str
    locator: str
    text: str
    terms: list[str] = field(default_factory=list)


class TextHTMLParser(HTMLParser):
    """Small stdlib HTML text extractor that ignores non-content elements."""
    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self.skip = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() in {"script", "style", "noscript", "svg"}:
            self.skip += 1
        elif not self.skip and tag.lower() in {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "section"}:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in {"script", "style", "noscript", "svg"} and self.skip:
            self.skip -= 1
        elif not self.skip:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self.skip:
            self.parts.append(data)


def clean_text(text: str) -> str:
    text = text.replace("\x00", " ").replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t\f\v]+", " ", text)
    text = re.sub(r"\n[ \t]+", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def decode_bytes(data: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def extract_document(name: str, data: bytes) -> list[tuple[str, str]]:
    """Extract document text as (locator, text) pairs using stdlib + optional readers."""
    ext = name.lower().rsplit(".", 1)[-1] if "." in name else ""
    if ext in {"png", "jpg", "jpeg", "webp", "tif", "tiff"}:
        try:
            from PIL import Image
            import pytesseract
        except ImportError as exc:
            raise ValueError("Screenshot OCR requires Pillow and pytesseract. Install them with: python -m pip install pillow pytesseract. The Tesseract OCR application must also be installed and available on PATH.") from exc
        try:
            image = Image.open(io.BytesIO(data))
            text = clean_text(pytesseract.image_to_string(image))
        except pytesseract.TesseractNotFoundError as exc:
            raise ValueError("The Tesseract OCR application is not installed or is not on PATH. Install Tesseract, then restart the app.") from exc
        except Exception as exc:
            raise ValueError(f"Could not read this image: {exc}") from exc
        if not text:
            raise ValueError("OCR found no readable text in this image. Try a sharper screenshot or higher-contrast image.")
        return [("image OCR", text)]
    if ext == "pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise ValueError("Reading PDFs requires pypdf. Install it with: python -m pip install pypdf") from exc
        reader = PdfReader(io.BytesIO(data))
        pages = [(f"page {i + 1}", clean_text(page.extract_text() or "")) for i, page in enumerate(reader.pages)]
        if not any(text for _, text in pages):
            raise ValueError("No selectable text was found. This PDF may be scanned; run OCR first, then index it again.")
        return pages
    if ext == "docx":
        try:
            import docx
        except ImportError as exc:
            raise ValueError("Reading DOCX files requires python-docx. Install it with: python -m pip install python-docx") from exc
        document = docx.Document(io.BytesIO(data))
        content = [p.text for p in document.paragraphs if p.text.strip()]
        for table in document.tables:
            content.extend(" | ".join(cell.text.strip() for cell in row.cells) for row in table.rows)
        return [("document", clean_text("\n".join(content)))]
    raw = decode_bytes(data)
    if ext in {"html", "htm"}:
        parser = TextHTMLParser()
        parser.feed(raw)
        raw = "".join(parser.parts)
    elif ext == "xml":
        try:
            root = ET.fromstring(raw)
            raw = "\n".join(part.strip() for part in root.itertext() if part.strip())
        except ET.ParseError as exc:
            raise ValueError(f"The XML file is malformed: {exc}") from exc
    elif ext in {"csv", "tsv"}:
        delimiter = "\t" if ext == "tsv" else ","
        rows = csv.reader(io.StringIO(raw), delimiter=delimiter)
        raw = "\n".join(" | ".join(cell.strip() for cell in row) for row in rows)
    elif ext == "json":
        try:
            raw = json.dumps(json.loads(raw), ensure_ascii=False, indent=2)
        except json.JSONDecodeError as exc:
            raise ValueError(f"The JSON file is malformed: {exc}") from exc
    return [("document", clean_text(raw))]


def tokenize(text: str) -> list[str]:
    """Normalize terms consistently, including lightweight English stemming."""
    terms = re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text.casefold())
    normalized = []
    for word in terms:
        word = word.replace("'", "")
        if len(word) > 5 and word.endswith("ies"):
            word = word[:-3] + "y"
        elif len(word) > 5 and word.endswith("ing"):
            word = word[:-3]
        elif len(word) > 4 and word.endswith("ed"):
            word = word[:-2]
        elif len(word) > 4 and word.endswith("es"):
            word = word[:-2]
        elif len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
            word = word[:-1]
        normalized.append(word)
    return normalized


def split_passages(source_id: str, name: str, documents: list[tuple[str, str]], size: int, overlap: int) -> list[Passage]:
    result: list[Passage] = []
    for locator, document_text in documents:
        paragraphs = [p.strip() for p in document_text.split("\n") if p.strip()]
        text = " ".join(paragraphs)
        if not text:
            continue
        stride = max(100, size - overlap)
        for start in range(0, len(text), stride):
            part = text[start:start + size].strip()
            if len(part) < 30:
                continue
            terms = tokenize(part)
            if terms:
                result.append(Passage(source_id, name, locator, part, terms))
            if start + size >= len(text):
                break
    return result


def bm25_scores(query: str, passages: list[Passage]) -> list[float]:
    qterms = set(tokenize(query))
    if not qterms or not passages:
        return [0.0] * len(passages)
    n = len(passages)
    avgdl = sum(len(p.terms) for p in passages) / max(n, 1)
    df: dict[str, int] = {}
    for passage in passages:
        for term in set(passage.terms):
            df[term] = df.get(term, 0) + 1
    scores = []
    k1, b = 1.5, 0.75
    for passage in passages:
        counts: dict[str, int] = {}
        for term in passage.terms:
            counts[term] = counts.get(term, 0) + 1
        score = 0.0
        for term in qterms:
            freq = counts.get(term, 0)
            if freq:
                idf = max(0.0, __import__("math").log(1 + (n - df.get(term, 0) + 0.5) / (df.get(term, 0) + 0.5)))
                score += idf * freq * (k1 + 1) / (freq + k1 * (1 - b + b * len(passage.terms) / max(avgdl, 1)))
        scores.append(score)
    return scores


def request_json(url: str, payload: dict[str, Any], headers: dict[str, str], timeout: int = 35) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json", **headers}, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        # Never expose API response bodies, which can include request details.
        raise RuntimeError(f"Provider returned HTTP {exc.code}. Check your provider, model, and API key, then retry.") from None
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError):
        raise RuntimeError("Could not reach the model provider. Check your connection and provider settings, then retry.") from None


def gemini_embed(text: str, model: str, key: str, role: str) -> list[float]:
    if model.strip() == "gemini-embedding-2":
        prefix = "task: search result | query: " if role == "query" else "title: none | text: "
        text = prefix + text
    result = request_json(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model.strip()}:embedContent",
        {"model": f"models/{model.strip()}", "content": {"parts": [{"text": text}]}},
        {"x-goog-api-key": key},
    )
    values = result.get("embedding", {}).get("values")
    if not values:
        raise RuntimeError("The embedding provider returned no vector.")
    return [float(value) for value in values]


def openai_embed(text: str, model: str, key: str, base_url: str) -> list[float]:
    result = request_json(
        base_url.rstrip("/") + "/embeddings",
        {"model": model.strip(), "input": text},
        {"Authorization": f"Bearer {key}"},
    )
    try:
        return [float(value) for value in result["data"][0]["embedding"]]
    except (KeyError, IndexError, TypeError, ValueError):
        raise RuntimeError("The embedding provider returned an invalid vector.") from None


def unit(vector: list[float]) -> list[float]:
    norm = sum(value * value for value in vector) ** 0.5
    return [value / norm for value in vector] if norm else vector


def embed_text(text: str, cfg: dict[str, Any], role: str) -> list[float]:
    if cfg["provider"] == "Gemini":
        return unit(gemini_embed(text, cfg["embedding_model"], cfg["api_key"], role))
    return unit(openai_embed(text, cfg["embedding_model"], cfg["api_key"], cfg["base_url"]))


def semantic_index(passages: list[Passage], cfg: dict[str, Any], progress=None) -> list[list[float]]:
    vectors = []
    for i, passage in enumerate(passages):
        vectors.append(embed_text(passage.text, cfg, "document"))
        if progress:
            progress((i + 1) / len(passages), f"Embedding passage {i + 1} of {len(passages)}")
    return vectors


def diversify(candidates: list[tuple[int, float]], passages: list[Passage], count: int, lam: float = 0.78) -> list[int]:
    selected: list[int] = []
    remaining = list(candidates)
    while remaining and len(selected) < count:
        best = max(remaining, key=lambda pair: pair[1] - (0.18 if any(passages[pair[0]].source_id == passages[i].source_id and passages[pair[0]].locator == passages[i].locator for i in selected) else 0.0))
        selected.append(best[0])
        remaining.remove(best)
    return selected


def retrieve(query: str, count: int, method: str) -> list[tuple[Passage, float]]:
    passages: list[Passage] = st.session_state.passages
    bm_scores = bm25_scores(query, passages)
    ranked_bm = sorted(range(len(passages)), key=lambda i: bm_scores[i], reverse=True)
    has_bm = bool(ranked_bm and bm_scores[ranked_bm[0]] > 0)
    vectors = st.session_state.semantic_vectors
    query_vector = st.session_state.query_vector
    if method == "Hybrid" and vectors and query_vector:
        qvec = unit(query_vector)
        semantic_scores = [sum(a * b for a, b in zip(vec, qvec)) for vec in vectors]
        ranked_sem = sorted(range(len(passages)), key=lambda i: semantic_scores[i], reverse=True)
        candidate_ids = set(ranked_bm[:max(count * 5, 12)]) | set(ranked_sem[:max(count * 5, 12)])
        fused = []
        for idx in candidate_ids:
            rb = ranked_bm.index(idx) + 1 if idx in ranked_bm and has_bm else len(passages) + 1
            rs = ranked_sem.index(idx) + 1
            fused.append((idx, 1 / (60 + rb) + 1 / (60 + rs)))
        fused.sort(key=lambda item: item[1], reverse=True)
        ids = diversify(fused, passages, count)
        if fused and fused[0][1] < 1 / 80:
            return []
        return [(passages[i], float(next(score for idx, score in fused if idx == i))) for i in ids]
    if not has_bm:
        return []
    candidates = [(i, bm_scores[i]) for i in ranked_bm[:max(count * 4, count)] if bm_scores[i] > 0]
    ids = diversify(candidates, passages, count)
    return [(passages[i], bm_scores[i]) for i in ids]


def local_answer(question: str, hits: list[tuple[Passage, float]]) -> str:
    if not hits:
        return "I couldn’t find a relevant passage in the indexed sources, so I can’t answer from this knowledge base. Try rephrasing the question or adding a relevant source."
    parts = ["I’m answering with the most relevant sentences in your sources:"]
    query_terms = set(tokenize(question))
    ranked_sentences = []
    for hit_index, (passage, passage_score) in enumerate(hits):
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", passage.text) if s.strip()]
        if not sentences:
            sentences = [passage.text.strip()]
        for sentence in sentences:
            terms = tokenize(sentence)
            overlap = len(query_terms.intersection(terms))
            ranked_sentences.append((overlap, passage_score, hit_index, passage, sentence))
    ranked_sentences.sort(key=lambda item: (item[0], item[1]), reverse=True)
    used_hits: set[int] = set()
    for _, _, hit_index, passage, sentence in ranked_sentences:
        if hit_index in used_hits:
            continue
        source_number = hit_index + 1
        if len(sentence) > 520:
            sentence = sentence[:517].rsplit(" ", 1)[0] + "…"
        parts.append(f"- {sentence} [S{source_number}]\n  Source: {passage.name} ({passage.locator})")
        used_hits.add(hit_index)
        if len(used_hits) >= min(3, len(hits)):
            break
    return "\n\n".join(parts)


def answer_gemini(question: str, hits: list[tuple[Passage, float]], history: list[dict[str, str]], cfg: dict[str, Any]) -> str:
    context = "\n\n".join(f"[S{i}] {p.name} ({p.locator})\n{p.text}" for i, (p, _) in enumerate(hits, 1))
    contents = []
    memory = cfg["memory"]
    recent_history = history[-2 * memory:] if memory else []
    for msg in recent_history:
        role = "model" if msg["role"] == "assistant" else "user"
        contents.append({"role": role, "parts": [{"text": msg["content"]}]})
    prompt = f"Retrieved source passages (only evidence you may use):\n{context}\n\nUser question: {question}"
    contents.append({"role": "user", "parts": [{"text": prompt}]})
    result = request_json(
        f"https://generativelanguage.googleapis.com/v1beta/models/{cfg['chat_model'].strip()}:generateContent",
        {"systemInstruction": {"parts": [{"text": "You are a careful document research assistant. Answer using only the supplied passages. Cite factual claims with their source markers exactly like [S1]. If the passages do not answer the question, say so plainly. Never invent evidence."}]},
         "contents": contents,
         "generationConfig": {"temperature": cfg["temperature"]}},
        {"x-goog-api-key": cfg["api_key"]},
    )
    try:
        return "".join(part.get("text", "") for part in result["candidates"][0]["content"]["parts"]).strip()
    except (KeyError, IndexError, TypeError):
        raise RuntimeError("The model returned an empty or unsupported response.") from None


def answer_openai(question: str, hits: list[tuple[Passage, float]], history: list[dict[str, str]], cfg: dict[str, Any]) -> str:
    context = "\n\n".join(f"[S{i}] {p.name} ({p.locator})\n{p.text}" for i, (p, _) in enumerate(hits, 1))
    messages = [{"role": "system", "content": "You are a careful document research assistant. Answer using only supplied passages. Cite factual claims exactly like [S1]. If the passages do not answer, say so plainly. Never invent evidence."}]
    memory = cfg["memory"]
    recent_history = history[-2 * memory:] if memory else []
    messages.extend({"role": m["role"], "content": m["content"]} for m in recent_history)
    messages.append({"role": "user", "content": f"Retrieved source passages:\n{context}\n\nQuestion: {question}"})
    result = request_json(cfg["base_url"].rstrip("/") + "/chat/completions", {"model": cfg["chat_model"], "messages": messages, "temperature": cfg["temperature"]}, {"Authorization": f"Bearer {cfg['api_key']}"})
    try:
        return result["choices"][0]["message"]["content"].strip()
    except (KeyError, IndexError, TypeError, AttributeError):
        raise RuntimeError("The model returned an empty or unsupported response.") from None


def resolve_followup(question: str, history: list[dict[str, str]], enabled: bool) -> str:
    if not enabled or not history:
        return question
    if len(question.split()) <= 5 and re.match(r"^(why|how|what about|and|it|they|that|those|which|when|where|who)\b", question.strip(), re.I):
        previous = next((m["content"] for m in reversed(history) if m["role"] == "user"), "")
        if previous:
            return f"Follow-up to: {previous}\n\nFollow-up question: {question}"
    return question


def escaped_markdown(text: str) -> str:
    # Render answer markdown as native Streamlit markdown; source content remains plain text.
    return text


def transcript_markdown(messages: list[dict[str, Any]], name: str) -> str:
    lines = [f"# {name}", "", "Exported from Mars", ""]
    for message in messages:
        lines.extend([f"## {name if message['role'] == 'user' else st.session_state.assistant_name}", "", message["content"], ""])
        if message["role"] == "assistant" and message.get("sources"):
            lines.append("### Retrieved sources")
            for i, source in enumerate(message["sources"], 1):
                lines.append(f"- [S{i}] {source['name']} ({source['locator']})")
            lines.append("")
    return "\n".join(lines)


def build_answer(question: str, history: list[dict[str, Any]]) -> dict[str, Any]:
    """Retrieve evidence and create a grounded remote or local answer."""
    ss = st.session_state
    started = time.time()
    retrieval_method = ss.retrieval_method if ss.retrieval_method == "BM25" or ss.semantic_vectors else "BM25"
    resolved = resolve_followup(question, history, ss.resolve_followups)
    try:
        with st.status("Searching indexed sources", expanded=False) as status:
            if retrieval_method == "Hybrid" and ss.semantic_vectors and ss.api_key and not ss.provider_failed:
                try:
                    cfg = {"provider": ss.provider, "api_key": ss.api_key, "embedding_model": ss.embedding_model, "base_url": ss.base_url}
                    ss.query_vector = embed_text(resolved, cfg, "query")
                except Exception as exc:
                    ss.semantic_failed = True
                    ss.provider_failed = True
                    ss.provider_error = str(exc)
                    retrieval_method = "BM25"
                    ss.query_vector = []
            hits = retrieve(resolved, ss.top_k, retrieval_method)
            status.update(label=f"Retrieved {len(hits)} passages", state="complete")
    except Exception:
        return {
            "role": "assistant",
            "content": "Retrieval encountered an error. Check that your sources are readable, then try again.",
            "sources": [], "mode": "Local fallback · retrieval error", "model": "Local extractive",
            "retrieval": retrieval_method, "passage_count": 0, "elapsed": time.time() - started,
            "question": question,
        }

    if not hits:
        response = "I couldn’t find a relevant passage in the indexed sources, so I can’t answer from this knowledge base. Try rephrasing the question or adding a relevant source."
        mode = "No relevant passages"
        model_name = "—"
    elif ss.api_key and not ss.provider_failed:
        try:
            cfg = {"provider": ss.provider, "api_key": ss.api_key, "base_url": ss.base_url, "chat_model": ss.chat_model, "temperature": ss.temperature, "memory": ss.memory}
            with st.spinner("Writing a source-grounded answer…"):
                response = answer_gemini(resolved, hits, history, cfg) if ss.provider == "Gemini" else answer_openai(resolved, hits, history, cfg)
            model_name = ss.chat_model
            mode = ss.provider
        except Exception as exc:
            ss.provider_failed = True
            ss.provider_error = str(exc)
            response = local_answer(resolved, hits)
            mode = "Local fallback · provider unavailable"
            model_name = "Local extractive"
            st.warning("The model request failed. Your question is saved, and a local answer is shown instead. Use Retry provider connection in the sidebar when ready.")
    else:
        response = local_answer(resolved, hits)
        mode = "Local fallback"
        model_name = "Local extractive"

    sources = [{"name": passage.name, "locator": passage.locator, "text": passage.text} for passage, _ in hits]
    return {
        "role": "assistant", "content": response, "sources": sources, "mode": mode,
        "model": model_name, "retrieval": retrieval_method, "passage_count": len(hits),
        "elapsed": time.time() - started, "question": question,
    }


def render_citation_controls(sources: list[dict[str, str]], key: str) -> None:
    """Show clickable citation chips and a full source passage list."""
    if not sources:
        return
    options = [f"[S{i}] {source['name']} · {source['locator']}" for i, source in enumerate(sources, 1)]
    selected = st.pills("Jump to a cited passage", options, selection_mode="single", key=f"citation_pick_{key}", label_visibility="collapsed")
    if selected in options:
        index = options.index(selected)
        source = sources[index]
        st.markdown(f'<div class="m-source"><small>[S{index + 1}] {html.escape(source["name"])} · {html.escape(source["locator"])}</small><p>{html.escape(source["text"])}</p></div>', unsafe_allow_html=True)
    with st.expander("View source passages", expanded=False):
        for i, source in enumerate(sources, 1):
            st.markdown(f'<div class="m-source"><small>[S{i}] {html.escape(source["name"])} · {html.escape(source["locator"])}</small><p>{html.escape(source["text"])}</p></div>', unsafe_allow_html=True)


def session_defaults() -> None:
    defaults = {
        "sources": {}, "passages": [], "semantic_vectors": [], "query_vector": [], "messages": [],
        "provider": "Gemini", "api_key": "", "base_url": "https://api.openai.com/v1",
        "chat_model": "gemini-3.6-flash", "embedding_model": "gemini-embedding-2",
        "semantic_enabled": False, "semantic_failed": False, "provider_failed": False,
        "provider_error": "", "appearance": "Dark", "user_name": "You", "assistant_name": "Mars",
        "memory": 4, "resolve_followups": True, "retrieval_method": "BM25", "top_k": 5,
        "temperature": 0.2, "chunk_size": 900, "chunk_overlap": 140,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)
    if not st.session_state.api_key:
        try:
            st.session_state.api_key = os.environ.get("GEMINI_API_KEY", "") or st.secrets.get("GEMINI_API_KEY", "")
        except Exception:
            st.session_state.api_key = os.environ.get("GEMINI_API_KEY", "")


def rebuild_passages() -> None:
    passages: list[Passage] = []
    for source_id, source in st.session_state.sources.items():
        passages.extend(split_passages(source_id, source["name"], source["pages"], st.session_state.chunk_size, st.session_state.chunk_overlap))
    st.session_state.passages = passages
    st.session_state.semantic_vectors = []
    st.session_state.query_vector = []
    st.session_state.semantic_failed = False


def index_sources(new_sources: list[dict[str, Any]], cfg: dict[str, Any]) -> None:
    added, duplicates, errors = 0, [], []
    progress = st.progress(0.0, text="Preparing selected sources") if new_sources else None
    for position, source in enumerate(new_sources, 1):
        content_hash = hashlib.sha256(source["data"]).hexdigest()
        if content_hash in st.session_state.sources:
            duplicates.append(source["name"])
            if progress:
                progress.progress(position / len(new_sources), text=f"Checked {position} of {len(new_sources)} sources")
            continue
        try:
            pages = extract_document(source["name"], source["data"])
            if not any(text.strip() for _, text in pages):
                raise ValueError("No readable text was found in this file.")
            st.session_state.sources[content_hash] = {"name": source["name"], "size": len(source["data"]), "pages": pages, "hash": content_hash}
            added += 1
        except Exception as exc:
            errors.append(f"{source['name']}: {exc}")
        if progress:
            progress.progress(position / len(new_sources), text=f"Indexed {position} of {len(new_sources)} sources")
    if progress:
        progress.empty()
    if added:
        rebuild_passages()
    if cfg["semantic"] and st.session_state.passages:
        if not cfg["api_key"]:
            st.session_state.semantic_failed = True
            st.session_state.provider_error = "Add an API key to create semantic embeddings. BM25 remains available."
        else:
            try:
                with st.status("Preparing semantic retrieval", expanded=False) as status:
                    progress = st.progress(0.0, text="Preparing passages")
                    vectors = semantic_index(st.session_state.passages, cfg, lambda value, label: progress.progress(value, text=label))
                    st.session_state.semantic_vectors = vectors
                    status.update(label="Semantic index ready", state="complete")
            except Exception as exc:
                st.session_state.semantic_failed = True
                st.session_state.provider_failed = True
                st.session_state.provider_error = str(exc)
    if errors:
        for error in errors:
            st.error(error)
    if duplicates:
        st.info("Already indexed by content hash: " + ", ".join(duplicates))
    if added:
        st.success(f"Indexed {added} source{'s' if added != 1 else ''}.")


def main() -> None:
    session_defaults()
    ss = st.session_state
    dark = ss.appearance == "Dark"
    bg = "#111216" if dark else "#fff9df"
    panel = "#1a1b20" if dark else "#fffdf5"
    panel2 = "#24252b" if dark else "#f4edc9"
    ink = "#f0eee8" if dark else "#29253b"
    muted = "#b1ada3" if dark else "#625c74"
    border = "#393a40" if dark else "#e2d9ad"
    accent = "#d2b36f" if dark else "#514078"
    st.markdown(f"""<style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=DM+Sans:wght@400;500;600&family=DM+Serif+Display&display=swap');
    :root{{--m-bg:{bg};--m-panel:{panel};--m-panel2:{panel2};--m-ink:{ink};--m-muted:{muted};--m-border:{border};--m-accent:{accent};}}
    .stApp{{background:var(--m-bg);color:var(--m-ink);font-family:'DM Sans',sans-serif;}}
    section[data-testid="stSidebar"]{{background:var(--m-panel);border-right:1px solid var(--m-border);}}
    [data-testid="stSidebar"] *{{font-family:'DM Sans',sans-serif;}}
    section[data-testid="stSidebar"] *{{color:var(--m-ink)!important;}}
    section[data-testid="stSidebar"] input,
    section[data-testid="stSidebar"] textarea,
    section[data-testid="stSidebar"] [data-baseweb="select"]>div{{background:var(--m-panel2)!important;color:var(--m-ink)!important;border-color:var(--m-border)!important;}}
    section[data-testid="stSidebar"] input::placeholder,
    section[data-testid="stSidebar"] textarea::placeholder{{color:var(--m-muted)!important;opacity:1;}}
    .m-brand{{font:1.8rem 'DM Serif Display',Georgia,serif;letter-spacing:-.04em;margin:0;color:var(--m-ink)}}
    .m-sub{{color:var(--m-muted);font-size:.8rem;letter-spacing:.08em;text-transform:uppercase;margin:.1rem 0 1rem}}
    .m-overline{{color:var(--m-accent);font:500 .72rem 'DM Mono',monospace;text-transform:uppercase;letter-spacing:.12em}}
    .m-rule{{height:1px;background:var(--m-border);margin:.75rem 0 1rem}}
    .m-source{{border:1px solid var(--m-border);border-left:2px solid var(--m-accent);border-radius:6px;padding:.7rem .85rem;margin:.5rem 0;background:var(--m-panel);transition:transform .2s ease,border-color .2s ease,box-shadow .2s ease}}
    .m-source:hover{{transform:translateY(-2px);border-color:var(--m-accent);box-shadow:0 0 18px color-mix(in srgb,var(--m-accent) 26%,transparent)}}
    .m-source small{{color:var(--m-muted);font-family:'DM Mono',monospace}}
    .m-source p{{margin:.45rem 0 0;line-height:1.6}}
    .m-meta{{color:var(--m-muted);font:.72rem 'DM Mono',monospace;margin-top:.5rem}}
    .stButton>button[kind="primary"]{{background:var(--m-accent);border-color:var(--m-accent);color:{'#211f19' if dark else '#fff'}}}
    .stButton>button{{border-color:var(--m-border);border-radius:5px;transition:transform .18s ease,box-shadow .18s ease,border-color .18s ease}}
    .stButton>button:hover{{transform:translateY(-1px);border-color:var(--m-accent);box-shadow:0 0 14px color-mix(in srgb,var(--m-accent) 30%,transparent)}}
    [data-testid="stChatMessage"]{{border:1px solid var(--m-border);background:var(--m-panel);border-radius:8px;padding:1rem;margin-bottom:.7rem}}
    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"],
    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p,
    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] li,
    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] strong,
    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] em{{color:var(--m-ink)!important}}
    [data-testid="stChatInput"]{{border-color:var(--m-border)}}
    [data-testid="stChatInput"] textarea{{color:#000!important;-webkit-text-fill-color:#000!important;caret-color:#000!important}}
    .st-key-main_uploads [data-testid="stFileUploaderDropzone"]{{background:var(--m-panel2);border:1px dashed var(--m-border);border-radius:10px;min-height:126px;transition:border-color .2s ease,box-shadow .2s ease,background .2s ease}}
    .st-key-main_uploads [data-testid="stFileUploaderDropzone"]:hover{{border-color:var(--m-accent);box-shadow:0 0 20px color-mix(in srgb,var(--m-accent) 24%,transparent)}}
    .st-key-main_uploads [data-testid="stFileUploaderDropzoneInstructions"]{{color:var(--m-ink)}}
    .m-hero{{font:2.15rem 'DM Serif Display',Georgia,serif;letter-spacing:-.035em;margin:.05rem 0 .15rem;color:var(--m-ink)}}
    .m-lede{{color:var(--m-muted);margin:0 0 1rem;max-width:66ch;line-height:1.55}}
    .m-card-title{{font-size:1.05rem;font-weight:600;margin:0;color:var(--m-ink)}}
    .m-card-copy{{color:var(--m-muted);font-size:.88rem;margin:.15rem 0 .75rem}}
    </style>""", unsafe_allow_html=True)

    cursor_shadow = "0,0,0" if not dark else "255,255,255"
    st.html(f"""<div id="mars-cursor-glow" aria-hidden="true" style="position:fixed;left:50vw;top:50vh;width:300px;height:300px;border-radius:50%;pointer-events:none;z-index:999999;transform:translate(-50%,-50%);opacity:0;transition:opacity .18s ease;background:radial-gradient(circle,rgba({cursor_shadow},.12) 0%,rgba({cursor_shadow},.055) 34%,rgba({cursor_shadow},0) 72%);mix-blend-mode:{'multiply' if not dark else 'screen'}"></div>
    <script>
    (() => {{
      if (window.__marsCursorGlowCleanup) window.__marsCursorGlowCleanup();
      const glow = document.getElementById("mars-cursor-glow");
      if (!glow) return;
      const move = (event) => {{
        glow.style.left = `${{event.clientX}}px`;
        glow.style.top = `${{event.clientY}}px`;
        glow.style.opacity = "1";
      }};
      const leave = () => {{ glow.style.opacity = "0"; }};
      window.addEventListener("pointermove", move, {{passive:true}});
      document.documentElement.addEventListener("pointerleave", leave);
      window.__marsCursorGlowCleanup = () => {{
        window.removeEventListener("pointermove", move);
        document.documentElement.removeEventListener("pointerleave", leave);
      }};
    }})();
    </script>""", unsafe_allow_javascript=True)

    # Keep provider and model configuration stable while navigating the sidebar.
    with st.sidebar:
        st.markdown('<p class="m-brand">Mars</p><p class="m-sub">Research workspace</p>', unsafe_allow_html=True)
        st.markdown('<p class="m-overline">Library</p>', unsafe_allow_html=True)
        if ss.sources:
            st.caption(f"{len(ss.sources)} indexed source{'s' if len(ss.sources) != 1 else ''} · {len(ss.passages)} passages")
            for source_id, source in list(ss.sources.items()):
                a, b = st.columns([5, 1], vertical_alignment="center")
                with a:
                    st.markdown(f"**{source['name']}**  \n<small>{source['size'] / 1024:.1f} KB · {sum(len(split_passages(source_id, source['name'], source['pages'], ss.chunk_size, ss.chunk_overlap)) for _ in [0])} passages</small>", unsafe_allow_html=True)
                with b:
                    if st.button("", icon=":material/close:", help=f"Remove {source['name']}", key=f"remove_{source_id}"):
                        del ss.sources[source_id]
                        rebuild_passages()
                        st.rerun()
            if st.button("Remove knowledge base", width="stretch", key="clear_kb"):
                ss.sources = {}
                ss.passages = []
                ss.semantic_vectors = []
                st.rerun()
        else:
            st.caption("No indexed sources yet. Files and pasted text stay in this session.")

        st.markdown('<div class="m-rule"></div><p class="m-overline">Model</p>', unsafe_allow_html=True)
        st.selectbox("Provider", ["Gemini", "OpenAI-compatible"], key="provider")
        if ss.provider == "Gemini":
            st.text_input("Chat model", key="chat_model")
            st.text_input("Embedding model", key="embedding_model")
        else:
            st.text_input("Base URL", key="base_url")
            st.text_input("Chat model", key="chat_model")
            st.text_input("Embedding model", key="embedding_model")
        st.toggle("Semantic retrieval", key="semantic_enabled", help="Combines BM25 and embeddings using reciprocal rank fusion.")
        if ss.semantic_enabled and ss.sources and not ss.semantic_vectors and not ss.semantic_failed:
            if st.button("Build semantic index", width="stretch", key="build_semantic"):
                if not ss.api_key:
                    ss.semantic_failed = True
                    ss.provider_error = "Add an API key to create semantic embeddings. BM25 remains available."
                else:
                    try:
                        with st.status("Preparing semantic retrieval", expanded=False) as status:
                            progress = st.progress(0.0, text="Preparing passages")
                            cfg = {"provider": ss.provider, "api_key": ss.api_key, "embedding_model": ss.embedding_model, "base_url": ss.base_url}
                            ss.semantic_vectors = semantic_index(ss.passages, cfg, lambda value, label: progress.progress(value, text=label))
                            status.update(label="Semantic index ready", state="complete")
                    except Exception as exc:
                        ss.semantic_failed = True
                        ss.provider_failed = True
                        ss.provider_error = str(exc)
                st.rerun()
        if ss.provider_failed or ss.semantic_failed:
            st.warning("A provider request failed in this session. The app is using BM25 and local answers until you retry.")
            if st.button("Retry provider connection", width="stretch", key="retry_provider"):
                ss.provider_failed = False
                ss.semantic_failed = False
                ss.provider_error = ""
                if ss.semantic_enabled and ss.sources and ss.api_key:
                    try:
                        with st.spinner("Rebuilding semantic index…"):
                            cfg = {"provider": ss.provider, "api_key": ss.api_key, "embedding_model": ss.embedding_model, "base_url": ss.base_url}
                            ss.semantic_vectors = semantic_index(ss.passages, cfg)
                    except Exception as exc:
                        ss.semantic_failed = True
                        ss.provider_failed = True
                        ss.provider_error = str(exc)
                st.rerun()
        if ss.provider_error:
            st.caption(ss.provider_error)

        st.markdown('<div class="m-rule"></div><p class="m-overline">Settings</p>', unsafe_allow_html=True)
        st.radio("Appearance", ["Dark", "Light"], horizontal=True, key="appearance")
        st.text_input("Your name", key="user_name")
        st.text_input("Assistant name", key="assistant_name")
        st.slider("Conversation memory", 0, 10, key="memory", help="Number of recent exchanges sent as context.")
        st.toggle("Resolve short follow-ups", key="resolve_followups")
        st.selectbox("Retrieval method", ["BM25", "Hybrid"], key="retrieval_method", disabled=not ss.semantic_vectors)
        st.slider("Passages per question", 1, 10, key="top_k")
        st.slider("Answer temperature", 0.0, 1.0, key="temperature", step=0.05)
        if st.button("Clear conversation", width="stretch", key="clear_chat"):
            ss.messages = []
            st.rerun()

    st.markdown('<p class="m-overline">A quieter way to work with your sources</p><p class="m-hero">Your research desk</p><p class="m-lede">Bring your reading together, then ask questions grounded in the passages you have collected.</p>', unsafe_allow_html=True)

    upload_col, connect_col = st.columns([1.6, 1], gap="large", vertical_alignment="top")
    with upload_col:
        with st.container(border=True):
            st.markdown('<p class="m-card-title">Add sources to your library</p><p class="m-card-copy">Drop in documents or select files. Your sources stay private to this session.</p>', unsafe_allow_html=True)
            uploaded = st.file_uploader(
                "Choose documents or screenshots",
                type=["txt", "md", "markdown", "csv", "tsv", "json", "html", "htm", "xml", "pdf", "docx", "png", "jpg", "jpeg", "webp", "tif", "tiff"],
                accept_multiple_files=True,
                key="main_uploads",
                help="PDF, DOCX, TXT, Markdown, CSV, TSV, JSON, HTML, XML, or screenshots (OCR setup required).",
            )
            upload_action, upload_note = st.columns([1, 2], vertical_alignment="center")
            with upload_action:
                if st.button("Index selected files", type="primary", icon=":material/library_add:", width="stretch", disabled=not uploaded, key="index_uploads"):
                    sources = [{"name": f.name, "data": f.getvalue()} for f in uploaded]
                    cfg = {"provider": ss.provider, "api_key": ss.api_key, "embedding_model": ss.embedding_model, "base_url": ss.base_url, "semantic": ss.semantic_enabled}
                    index_sources(sources, cfg)
            with upload_note:
                st.caption("PDF · DOCX · TXT · MD · CSV · TSV · JSON · HTML · XML · PNG · JPG")
            with st.expander("Paste text instead", expanded=False):
                pasted_name = st.text_input("Source name", value="Pasted notes", key="paste_name")
                pasted_text = st.text_area("Text to index", height=140, key="paste_text", placeholder="Paste notes, an excerpt, or other text you want to search…")
                if st.button("Add pasted text", icon=":material/post_add:", width="stretch", key="add_pasted"):
                    if not pasted_text.strip():
                        st.warning("Paste some text before adding this source.")
                    else:
                        data = pasted_text.encode("utf-8")
                        cfg = {"provider": ss.provider, "api_key": ss.api_key, "embedding_model": ss.embedding_model, "base_url": ss.base_url, "semantic": ss.semantic_enabled}
                        index_sources([{"name": (pasted_name.strip() or "Pasted notes") + ".txt", "data": data}], cfg)
                        st.rerun()
    with connect_col:
        with st.container(border=True):
            provider_name = "Gemini" if ss.provider == "Gemini" else "OpenAI-compatible provider"
            st.markdown(f'<p class="m-card-title">Connect {provider_name}</p><p class="m-card-copy">Use a key for written answers and optional semantic search.</p>', unsafe_allow_html=True)
            key_hint = "Gemini API key" if ss.provider == "Gemini" else "Provider API key"
            st.text_input(key_hint, type="password", key="api_key", help="Kept in this browser session only. Never printed or saved to disk.")
            if ss.provider == "Gemini":
                st.link_button("Get a Gemini API key", "https://aistudio.google.com/app/apikey", icon=":material/key:", width="stretch")
            if ss.api_key:
                st.caption("Key added · stored in this session")
            else:
                st.caption("No key added · source-grounded local answers remain available")

    top_left, top_right = st.columns([5, 1], vertical_alignment="center")
    with top_left:
        if ss.sources:
            st.caption(f"{len(ss.sources)} source{'s' if len(ss.sources) != 1 else ''} ready · {len(ss.passages)} searchable passages")
        else:
            st.caption("No sources indexed yet. Add files above or paste text to begin.")
    with top_right:
        if ss.messages:
            st.download_button("Download transcript", transcript_markdown(ss.messages, ss.user_name), file_name="marginalia-transcript.md", mime="text/markdown", icon=":material/download:")

    if not ss.sources:
        st.info("After indexing, ask a question below. Mars will show the passages behind each answer.", icon=":material/library_books:")

    pending_regenerate = ss.pop("pending_regenerate", None)
    if isinstance(pending_regenerate, int) and 0 <= pending_regenerate < len(ss.messages):
        old_answer = ss.messages[pending_regenerate]
        previous_user = next((i for i in range(pending_regenerate - 1, -1, -1) if ss.messages[i]["role"] == "user"), None)
        if old_answer.get("role") == "assistant" and previous_user is not None:
            original_question = old_answer.get("question", ss.messages[previous_user]["content"])
            with st.spinner("Regenerating from your sources…"):
                replacement = build_answer(original_question, ss.messages[:previous_user])
            ss.messages[pending_regenerate] = replacement
            st.rerun()

    latest_assistant = max((i for i, item in enumerate(ss.messages) if item["role"] == "assistant"), default=-1)
    for message_index, message in enumerate(ss.messages):
        speaker = ss.user_name if message["role"] == "user" else ss.assistant_name
        with st.chat_message(message["role"], avatar=":material/person:" if message["role"] == "user" else ":material/menu_book:"):
            st.markdown(f"**{speaker}**")
            st.markdown(escaped_markdown(message["content"]))
            if message["role"] == "assistant":
                sources = message.get("sources", [])
                retrieval = message.get("retrieval", "BM25")
                mode = message.get("mode", "Local fallback")
                model_name = message.get("model", "Local extractive")
                metadata = f"{model_name} · {retrieval} search · {message.get('passage_count', 0)} passages · {message.get('elapsed', 0):.1f}s · {mode}"
                st.markdown(f'<p class="m-meta">{html.escape(metadata)}</p>', unsafe_allow_html=True)
                render_citation_controls(sources, str(message_index))
                action_copy, action_regenerate = st.columns([1, 1], gap="small")
                with action_copy:
                    with st.popover("Copy answer", icon=":material/content_copy:"):
                        st.caption("Use the copy button in the text block to copy this answer.")
                        st.code(message["content"], language=None, wrap_lines=True)
                with action_regenerate:
                    if message_index == latest_assistant and st.button("Regenerate", icon=":material/refresh:", key=f"regenerate_{message_index}"):
                        ss.pending_regenerate = message_index
                        st.rerun()

    prompt = st.chat_input("Ask a question about your indexed sources?")
    if prompt:
        ss.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user", avatar=":material/person:"):
            st.markdown(f"**{ss.user_name}**")
            st.write(prompt)
        with st.chat_message("assistant", avatar=":material/menu_book:"):
            ss.messages.append(build_answer(prompt, ss.messages[:-1]))
        st.rerun()


if __name__ == "__main__":
    main()
