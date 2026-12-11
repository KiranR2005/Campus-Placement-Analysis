"""
Wikipedia corpus collection and validation module for Project 2: Mini Search Engine.

Collects at least 100 genuine English Wikipedia articles across Computer Science,
Algorithms & DSA, Artificial Intelligence, Databases, Systems, and Software
Engineering via the public MediaWiki Action API, respecting rate limits and
preserving full attribution and source URLs. Never fabricates article content.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests


PROJECT2_ROOT = Path(__file__).resolve().parents[1]
RAW_DOCUMENTS_PATH = PROJECT2_ROOT / "data" / "raw" / "documents.json"
DATASET_REPORT_PATH = PROJECT2_ROOT / "reports" / "dataset_report.md"

WIKIPEDIA_API_URL = "https://en.wikipedia.org/w/api.php"
USER_AGENT = "CampusMiniSearchEngine/1.0 (educational-student-project; Python requests)"
SOURCE_NAME = "Wikipedia (en.wikipedia.org)"
LICENSE_NAME = "CC BY-SA 4.0"
ATTRIBUTION_TEXT = "Wikipedia contributors — retrieved via MediaWiki Action API"

# Curated collection of 125 distinct technology, CS, AI, DSA, and engineering topics
TOPIC_COLLECTION: list[tuple[str, str]] = [
    # Algorithms & Data Structures (25)
    ("Algorithm", "Algorithms & Data Structures"),
    ("Data structure", "Algorithms & Data Structures"),
    ("Hash table", "Algorithms & Data Structures"),
    ("Binary search", "Algorithms & Data Structures"),
    ("Binary search tree", "Algorithms & Data Structures"),
    ("AVL tree", "Algorithms & Data Structures"),
    ("Red–black tree", "Algorithms & Data Structures"),
    ("B-tree", "Algorithms & Data Structures"),
    ("Trie", "Algorithms & Data Structures"),
    ("Heap (data structure)", "Algorithms & Data Structures"),
    ("Priority queue", "Algorithms & Data Structures"),
    ("Linked list", "Algorithms & Data Structures"),
    ("Stack (abstract data type)", "Algorithms & Data Structures"),
    ("Queue (abstract data type)", "Algorithms & Data Structures"),
    ("Graph (abstract data type)", "Algorithms & Data Structures"),
    ("Depth-first search", "Algorithms & Data Structures"),
    ("Breadth-first search", "Algorithms & Data Structures"),
    ("Dijkstra's algorithm", "Algorithms & Data Structures"),
    ("A* search algorithm", "Algorithms & Data Structures"),
    ("Merge sort", "Algorithms & Data Structures"),
    ("Quicksort", "Algorithms & Data Structures"),
    ("Dynamic programming", "Algorithms & Data Structures"),
    ("Greedy algorithm", "Algorithms & Data Structures"),
    ("Time complexity", "Algorithms & Data Structures"),
    ("Big O notation", "Algorithms & Data Structures"),
    # Search, Information Retrieval & NLP (18)
    ("Search engine", "Information Retrieval & NLP"),
    ("Information retrieval", "Information Retrieval & NLP"),
    ("Inverted index", "Information Retrieval & NLP"),
    ("tf–idf", "Information Retrieval & NLP"),
    ("Vector space model", "Information Retrieval & NLP"),
    ("Cosine similarity", "Information Retrieval & NLP"),
    ("Okapi BM25", "Information Retrieval & NLP"),
    ("PageRank", "Information Retrieval & NLP"),
    ("Web crawler", "Information Retrieval & NLP"),
    ("Natural language processing", "Information Retrieval & NLP"),
    ("Lexical analysis", "Information Retrieval & NLP"),
    ("Stop word", "Information Retrieval & NLP"),
    ("Stemming", "Information Retrieval & NLP"),
    ("Lemmatization", "Information Retrieval & NLP"),
    ("Bag-of-words model", "Information Retrieval & NLP"),
    ("Word embedding", "Information Retrieval & NLP"),
    ("Large language model", "Information Retrieval & NLP"),
    ("Transformer (deep learning architecture)", "Information Retrieval & NLP"),
    # Artificial Intelligence & Machine Learning (22)
    ("Artificial intelligence", "Artificial Intelligence & ML"),
    ("Machine learning", "Artificial Intelligence & ML"),
    ("Supervised learning", "Artificial Intelligence & ML"),
    ("Unsupervised learning", "Artificial Intelligence & ML"),
    ("Reinforcement learning", "Artificial Intelligence & ML"),
    ("Deep learning", "Artificial Intelligence & ML"),
    ("Artificial neural network", "Artificial Intelligence & ML"),
    ("Convolutional neural network", "Artificial Intelligence & ML"),
    ("Recurrent neural network", "Artificial Intelligence & ML"),
    ("Logistic regression", "Artificial Intelligence & ML"),
    ("Linear regression", "Artificial Intelligence & ML"),
    ("Decision tree learning", "Artificial Intelligence & ML"),
    ("Random forest", "Artificial Intelligence & ML"),
    ("Support vector machine", "Artificial Intelligence & ML"),
    ("k-nearest neighbors algorithm", "Artificial Intelligence & ML"),
    ("k-means clustering", "Artificial Intelligence & ML"),
    ("Principal component analysis", "Artificial Intelligence & ML"),
    ("Gradient descent", "Artificial Intelligence & ML"),
    ("Backpropagation", "Artificial Intelligence & ML"),
    ("Cross-validation (statistics)", "Artificial Intelligence & ML"),
    ("Overfitting", "Artificial Intelligence & ML"),
    ("Confusion matrix", "Artificial Intelligence & ML"),
    # Computer Science & Theory (18)
    ("Computer science", "Computer Science & Theory"),
    ("Theory of computation", "Computer Science & Theory"),
    ("Turing machine", "Computer Science & Theory"),
    ("Automata theory", "Computer Science & Theory"),
    ("Computational complexity theory", "Computer Science & Theory"),
    ("P versus NP problem", "Computer Science & Theory"),
    ("Compiler", "Computer Science & Theory"),
    ("Interpreter (computing)", "Computer Science & Theory"),
    ("Programming language", "Computer Science & Theory"),
    ("Python (programming language)", "Computer Science & Theory"),
    ("C (programming language)", "Computer Science & Theory"),
    ("Java (programming language)", "Computer Science & Theory"),
    ("Object-oriented programming", "Computer Science & Theory"),
    ("Functional programming", "Computer Science & Theory"),
    ("Recursion (computer science)", "Computer Science & Theory"),
    ("Lambda calculus", "Computer Science & Theory"),
    ("Boolean algebra", "Computer Science & Theory"),
    ("Discrete mathematics", "Computer Science & Theory"),
    # Databases & Data Engineering (16)
    ("Database", "Databases & Data Engineering"),
    ("Relational database", "Databases & Data Engineering"),
    ("SQL", "Databases & Data Engineering"),
    ("MySQL", "Databases & Data Engineering"),
    ("PostgreSQL", "Databases & Data Engineering"),
    ("NoSQL", "Databases & Data Engineering"),
    ("Database normalization", "Databases & Data Engineering"),
    ("Database index", "Databases & Data Engineering"),
    ("ACID", "Databases & Data Engineering"),
    ("Database transaction", "Databases & Data Engineering"),
    ("Data warehouse", "Databases & Data Engineering"),
    ("Data mining", "Databases & Data Engineering"),
    ("Exploratory data analysis", "Databases & Data Engineering"),
    ("Data science", "Databases & Data Engineering"),
    ("Big data", "Databases & Data Engineering"),
    ("Extract, transform, load", "Databases & Data Engineering"),
    # Systems, Operating Systems & Networking (14)
    ("Operating system", "Systems & Networking"),
    ("Linux", "Systems & Networking"),
    ("Process (computing)", "Systems & Networking"),
    ("Thread (computing)", "Systems & Networking"),
    ("Virtual memory", "Systems & Networking"),
    ("CPU cache", "Systems & Networking"),
    ("Computer network", "Systems & Networking"),
    ("Internet protocol suite", "Systems & Networking"),
    ("HTTP", "Systems & Networking"),
    ("HTTPS", "Systems & Networking"),
    ("Domain Name System", "Systems & Networking"),
    ("Cryptography", "Systems & Networking"),
    ("Public-key cryptography", "Systems & Networking"),
    ("Cloud computing", "Systems & Networking"),
    # Software Engineering & Modern Computing (12)
    ("Software engineering", "Software Engineering & Web"),
    ("Version control", "Software Engineering & Web"),
    ("Git", "Software Engineering & Web"),
    ("Unit testing", "Software Engineering & Web"),
    ("Continuous integration", "Software Engineering & Web"),
    ("Application programming interface", "Software Engineering & Web"),
    ("REST", "Software Engineering & Web"),
    ("JSON", "Software Engineering & Web"),
    ("Docker (software)", "Software Engineering & Web"),
    ("Kubernetes", "Software Engineering & Web"),
    ("Microservices", "Software Engineering & Web"),
    ("Distributed computing", "Software Engineering & Web"),
]


class CorpusValidationError(ValueError):
    """Raised when the collected document corpus fails validation rules."""


@dataclass(frozen=True)
class CollectionResult:
    """Summary returned after collecting and saving the Wikipedia corpus."""

    output_path: Path
    report_path: Path
    total_attempted: int
    total_collected: int
    skipped_missing_or_disambig: int
    duplicates_skipped: int
    validation_summary: dict[str, Any]


def compute_content_sha256(text: str) -> str:
    """Compute a normalized SHA-256 digest of document text for duplicate checks."""
    normalized = " ".join(text.split()).strip().lower()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def is_valid_http_url(url: str) -> bool:
    """Verify that a string is a valid HTTP/HTTPS URL with network location."""
    if not isinstance(url, str) or not url.strip():
        return False
    parsed = urlparse(url.strip())
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


def fetch_wikipedia_article(
    session: requests.Session,
    title: str,
    timeout: float = 15.0,
    max_retries: int = 3,
) -> dict[str, Any] | None:
    """
    Fetch a single English Wikipedia article's plain-text extract and canonical URL.

    Respects MediaWiki Action API errors and HTTP 429 rate-limit headers.
    Returns None if the page is missing or a disambiguation page.
    """
    params = {
        "action": "query",
        "titles": title,
        "prop": "extracts|info|pageprops",
        "explaintext": 1,
        "inprop": "url",
        "redirects": 1,
        "format": "json",
    }

    for attempt in range(max_retries):
        try:
            response = session.get(WIKIPEDIA_API_URL, params=params, timeout=timeout)
        except requests.RequestException:
            if attempt == max_retries - 1:
                raise
            time.sleep(1.0 * (attempt + 1))
            continue

        if response.status_code in {429, 500, 502, 503, 504}:
            retry_after = float(response.headers.get("Retry-After", 1.5 * (attempt + 1)))
            time.sleep(min(retry_after, 10.0))
            continue

        response.raise_for_status()
        payload = response.json()
        pages = payload.get("query", {}).get("pages", {})
        if not pages:
            return None

        page = next(iter(pages.values()))
        if "missing" in page or int(page.get("pageid", -1)) <= 0:
            return None
        if "disambiguation" in page.get("pageprops", {}):
            return None

        extract = str(page.get("extract", "")).strip()
        canonical_title = str(page.get("title", "")).strip()
        fullurl = str(page.get("fullurl", "")).strip()

        if not canonical_title or not extract or not is_valid_http_url(fullurl):
            return None

        return {
            "wikipedia_page_id": int(page["pageid"]),
            "title": canonical_title,
            "source_url": fullurl,
            "content": extract,
        }

    return None


def collect_wikipedia_corpus(
    topics: list[tuple[str, str]] = TOPIC_COLLECTION,
    target_count: int = 115,
    min_words: int = 100,
    request_delay_sec: float = 0.12,
    output_path: Path = RAW_DOCUMENTS_PATH,
    report_path: Path = DATASET_REPORT_PATH,
) -> CollectionResult:
    """
    Collect distinct Wikipedia articles into documents.json and generate dataset_report.md.
    """
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    documents: list[dict[str, Any]] = []
    seen_urls: set[str] = set()
    seen_page_ids: set[int] = set()
    seen_hashes: set[str] = set()

    total_attempted = 0
    skipped_missing_or_disambig = 0
    duplicates_skipped = 0

    try:
        for title, category in topics:
            if len(documents) >= target_count:
                break

            total_attempted += 1
            article = fetch_wikipedia_article(session, title)
            time.sleep(request_delay_sec)

            if article is None:
                skipped_missing_or_disambig += 1
                continue

            words = article["content"].split()
            if len(words) < min_words:
                skipped_missing_or_disambig += 1
                continue

            content_hash = compute_content_sha256(article["content"])
            if (
                article["wikipedia_page_id"] in seen_page_ids
                or article["source_url"] in seen_urls
                or content_hash in seen_hashes
            ):
                duplicates_skipped += 1
                continue

            seen_page_ids.add(article["wikipedia_page_id"])
            seen_urls.add(article["source_url"])
            seen_hashes.add(content_hash)

            doc_id = f"DOC_{len(documents) + 1:04d}"
            documents.append(
                {
                    "doc_id": doc_id,
                    "wikipedia_page_id": article["wikipedia_page_id"],
                    "title": article["title"],
                    "topic_category": category,
                    "source": SOURCE_NAME,
                    "source_url": article["source_url"],
                    "license": LICENSE_NAME,
                    "attribution": ATTRIBUTION_TEXT,
                    "content": article["content"],
                    "word_count": len(words),
                    "content_sha256": content_hash,
                    "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
                }
            )
    finally:
        session.close()

    dataset = {
        "metadata": {
            "collection_method": "Wikipedia MediaWiki Action API (en.wikipedia.org/w/api.php)",
            "source": SOURCE_NAME,
            "license": LICENSE_NAME,
            "attribution": ATTRIBUTION_TEXT,
            "collected_at_utc": datetime.now(timezone.utc).isoformat(),
            "total_attempted": total_attempted,
            "total_documents": len(documents),
        },
        "documents": documents,
    }

    validation_summary = validate_corpus_dataset(dataset, min_documents=100)
    if not validation_summary["passed"]:
        raise CorpusValidationError(
            "Collected corpus failed validation:\n  - "
            + "\n  - ".join(validation_summary["errors"])
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(dataset, indent=2, ensure_ascii=False), encoding="utf-8")

    generate_dataset_report(dataset, validation_summary, report_path=report_path)

    return CollectionResult(
        output_path=output_path,
        report_path=report_path,
        total_attempted=total_attempted,
        total_collected=len(documents),
        skipped_missing_or_disambig=skipped_missing_or_disambig,
        duplicates_skipped=duplicates_skipped,
        validation_summary=validation_summary,
    )


def load_raw_documents(path: Path = RAW_DOCUMENTS_PATH) -> dict[str, Any]:
    """Load the collected raw documents JSON file."""
    if not path.exists():
        raise FileNotFoundError(f"Collected documents file not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        return {"metadata": {}, "documents": payload}
    if isinstance(payload, dict) and isinstance(payload.get("documents"), list):
        return payload
    raise ValueError(f"Invalid documents.json structure in {path}")


def validate_corpus_dataset(
    dataset: dict[str, Any] | list[dict[str, Any]],
    min_documents: int = 100,
) -> dict[str, Any]:
    """
    Validate corpus completeness, IDs, URLs, titles, content, and duplicates.
    """
    docs = dataset if isinstance(dataset, list) else dataset.get("documents", [])
    errors: list[str] = []

    if not isinstance(docs, list):
        return {"passed": False, "errors": ["'documents' must be a list."]}

    total_docs = len(docs)
    if total_docs < min_documents:
        errors.append(
            f"Corpus contains {total_docs} documents, fewer than required minimum {min_documents}."
        )

    seen_ids: set[str] = set()
    seen_urls: set[str] = set()
    seen_hashes: set[str] = set()
    duplicate_ids = 0
    duplicate_urls = 0
    duplicate_contents = 0
    empty_titles = 0
    empty_contents = 0
    invalid_urls = 0

    word_counts: list[int] = []
    source_counter: Counter[str] = Counter()
    category_counter: Counter[str] = Counter()

    for idx, doc in enumerate(docs):
        if not isinstance(doc, dict):
            errors.append(f"Document at index {idx} is not a JSON object.")
            continue

        doc_id = str(doc.get("doc_id", "")).strip()
        title = str(doc.get("title", "")).strip()
        url = str(doc.get("source_url", "")).strip()
        content = str(doc.get("content", "")).strip()
        source = str(doc.get("source", "Unknown")).strip()
        category = str(doc.get("topic_category", "Uncategorized")).strip()

        if not doc_id:
            errors.append(f"Document at index {idx} is missing doc_id.")
        elif doc_id in seen_ids:
            duplicate_ids += 1
        else:
            seen_ids.add(doc_id)

        if not title:
            empty_titles += 1

        if not is_valid_http_url(url):
            invalid_urls += 1
        elif url in seen_urls:
            duplicate_urls += 1
        else:
            seen_urls.add(url)

        if not content:
            empty_contents += 1
        else:
            content_hash = compute_content_sha256(content)
            if content_hash in seen_hashes:
                duplicate_contents += 1
            else:
                seen_hashes.add(content_hash)
            word_counts.append(len(content.split()))

        source_counter[source] += 1
        category_counter[category] += 1

    if duplicate_ids > 0:
        errors.append(f"Found {duplicate_ids} duplicate doc_id value(s).")
    if duplicate_urls > 0:
        errors.append(f"Found {duplicate_urls} duplicate source_url value(s).")
    if duplicate_contents > 0:
        errors.append(f"Found {duplicate_contents} duplicate document content(s).")
    if empty_titles > 0:
        errors.append(f"Found {empty_titles} empty document title(s).")
    if empty_contents > 0:
        errors.append(f"Found {empty_contents} empty document content(s).")
    if invalid_urls > 0:
        errors.append(f"Found {invalid_urls} invalid source_url value(s).")

    total_words = sum(word_counts)
    avg_words = round(total_words / len(word_counts), 2) if word_counts else 0.0

    return {
        "total_documents": total_docs,
        "unique_document_count": len(seen_hashes),
        "unique_id_count": len(seen_ids),
        "unique_url_count": len(seen_urls),
        "total_words": total_words,
        "average_words_per_document": avg_words,
        "min_words": min(word_counts) if word_counts else 0,
        "max_words": max(word_counts) if word_counts else 0,
        "source_distribution": dict(source_counter),
        "category_distribution": dict(category_counter),
        "duplicate_ids": duplicate_ids,
        "duplicate_urls": duplicate_urls,
        "duplicate_contents": duplicate_contents,
        "empty_titles": empty_titles,
        "empty_contents": empty_contents,
        "invalid_urls": invalid_urls,
        "passed": len(errors) == 0,
        "errors": errors,
    }


def generate_dataset_report(
    dataset: dict[str, Any],
    summary: dict[str, Any],
    report_path: Path = DATASET_REPORT_PATH,
) -> Path:
    """Write mini_search_engine/reports/dataset_report.md from actual corpus metrics."""
    meta = dataset.get("metadata", {})
    total_docs = summary["total_documents"]
    dup_total = (
        summary["duplicate_ids"]
        + summary["duplicate_urls"]
        + summary["duplicate_contents"]
    )
    status_label = (
        "PASSED (Validated real Wikipedia corpus >= 100 unique documents)"
        if summary["passed"]
        else "FAILED"
    )

    lines = [
        "# Mini Search Engine — Dataset Report",
        "",
        "**Corpus File:** `mini_search_engine/data/raw/documents.json`  ",
        f"**Collection Method:** {meta.get('collection_method', 'MediaWiki Action API')}  ",
        f"**License & Attribution:** {meta.get('license', LICENSE_NAME)} — {meta.get('attribution', ATTRIBUTION_TEXT)}  ",
        f"**Collected At (UTC):** `{meta.get('collected_at_utc', 'N/A')}`  ",
        f"**Collection Status:** **{status_label}**",
        "",
        "---",
        "",
        "## 1. Corpus Summary Statistics",
        "",
        "| Metric | Measured Value |",
        "|---|---:|",
        f"| Total Documents | {total_docs} |",
        f"| Unique Document Count (Content SHA-256) | {summary['unique_document_count']} |",
        f"| Unique Document IDs | {summary['unique_id_count']} |",
        f"| Unique Source URLs | {summary['unique_url_count']} |",
        f"| Total Words | {summary['total_words']:,} |",
        f"| Average Words per Document | {summary['average_words_per_document']:,.2f} |",
        f"| Minimum Words in a Document | {summary['min_words']:,} |",
        f"| Maximum Words in a Document | {summary['max_words']:,} |",
        f"| Duplicate Count (ID + URL + Content) | {dup_total} |",
        "",
        "---",
        "",
        "## 2. Source Distribution",
        "",
        "| Source | Document Count | Share (%) |",
        "|---|---:|---:|",
    ]

    for src, cnt in sorted(summary["source_distribution"].items()):
        pct = (cnt / total_docs * 100.0) if total_docs > 0 else 0.0
        lines.append(f"| {src} | {cnt} | {pct:.2f}% |")

    lines.extend(
        [
            "",
            "---",
            "",
            "## 3. Topic Category Distribution",
            "",
            "| Topic Category | Document Count | Share (%) |",
            "|---|---:|---:|",
        ]
    )

    for cat, cnt in sorted(
        summary["category_distribution"].items(),
        key=lambda kv: (-kv[1], kv[0]),
    ):
        pct = (cnt / total_docs * 100.0) if total_docs > 0 else 0.0
        lines.append(f"| {cat} | {cnt} | {pct:.2f}% |")

    lines.extend(
        [
            "",
            "---",
            "",
            "## 4. Validation Checks",
            "",
            f"- At least 100 documents (`>= 100`): **{'PASS' if total_docs >= 100 else 'FAIL'}** (`{total_docs}`)",
            f"- Unique document IDs: **{'PASS' if summary['duplicate_ids'] == 0 else 'FAIL'}** (`{summary['duplicate_ids']}` duplicates)",
            f"- Unique article URLs: **{'PASS' if summary['duplicate_urls'] == 0 else 'FAIL'}** (`{summary['duplicate_urls']}` duplicates)",
            f"- Valid HTTP/HTTPS source URLs: **{'PASS' if summary['invalid_urls'] == 0 else 'FAIL'}** (`{summary['invalid_urls']}` invalid)",
            f"- Non-empty titles: **{'PASS' if summary['empty_titles'] == 0 else 'FAIL'}** (`{summary['empty_titles']}` empty)",
            f"- Non-empty content: **{'PASS' if summary['empty_contents'] == 0 else 'FAIL'}** (`{summary['empty_contents']}` empty)",
            f"- Duplicate content detection (SHA-256): **{'PASS' if summary['duplicate_contents'] == 0 else 'FAIL'}** (`{summary['duplicate_contents']}` duplicates)",
        ]
    )

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path


def main() -> None:
    """CLI entry point to collect the Wikipedia corpus and generate the dataset report."""
    result = collect_wikipedia_corpus()
    s = result.validation_summary
    print("=" * 72)
    print("MINI SEARCH ENGINE — WIKIPEDIA CORPUS COLLECTION")
    print("=" * 72)
    print(f"Topics attempted: {result.total_attempted}")
    print(f"Articles collected: {result.total_collected}")
    print(f"Skipped (missing/disambig/short): {result.skipped_missing_or_disambig}")
    print(f"Duplicates skipped: {result.duplicates_skipped}")
    print(f"Total words: {s['total_words']:,}")
    print(f"Average words/document: {s['average_words_per_document']:,.2f}")
    print(f"Validation passed: {s['passed']}")
    print(f"Saved corpus: {result.output_path}")
    print(f"Saved report: {result.report_path}")


if __name__ == "__main__":
    main()
