"""
Text preprocessing pipeline for Project 2: Mini Search Engine.

Provides a unified, deterministic preprocessing pipeline applied consistently
to both corpus documents and search queries:
1. Unicode normalization (NFKC) and lowercase conversion.
2. Punctuation and non-letter normalization.
3. Alphabetic tokenization.
4. Stop-word removal using an O(1) hash-set lookup.
5. Optional Porter stemming (disabled by default for readable tokens).
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from nltk.stem import PorterStemmer

from mini_search_engine.src.data_collection import RAW_DOCUMENTS_PATH, load_raw_documents


PROJECT2_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DOCUMENTS_PATH = PROJECT2_ROOT / "data" / "processed" / "processed_documents.json"

TOKEN_PATTERN = re.compile(r"[a-z]+")

# Self-contained English stop-word set (avoids external NLTK data downloads)
ENGLISH_STOP_WORDS: frozenset[str] = frozenset(
    {
        "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
        "any", "are", "aren", "as", "at", "be", "because", "been", "before", "being",
        "below", "between", "both", "but", "by", "can", "cannot", "could", "couldn",
        "did", "didn", "do", "does", "doesn", "doing", "don", "down", "during", "each",
        "few", "for", "from", "further", "had", "hadn", "has", "hasn", "have", "haven",
        "having", "he", "her", "here", "hers", "herself", "him", "himself", "his",
        "how", "i", "if", "in", "into", "is", "isn", "it", "its", "itself", "just",
        "ll", "me", "might", "more", "most", "must", "mustn", "my", "myself", "needn",
        "no", "nor", "not", "now", "of", "off", "on", "once", "only", "or", "other",
        "our", "ours", "ourselves", "out", "over", "own", "re", "same", "shan", "she",
        "should", "shouldn", "so", "some", "such", "t", "than", "that", "the", "their",
        "theirs", "them", "themselves", "then", "there", "these", "they", "this",
        "those", "through", "to", "too", "under", "until", "up", "ve", "very", "was",
        "wasn", "we", "were", "weren", "what", "when", "where", "which", "while",
        "who", "whom", "why", "will", "with", "won", "would", "wouldn", "you", "your",
        "yours", "yourself", "yourselves", "also", "used", "using", "use", "may",
        "often", "one", "two", "many", "such", "well", "however", "within", "among",
    }
)

_STEMMER = PorterStemmer()


@dataclass(frozen=True)
class PreprocessorConfig:
    """Configuration controlling text preprocessing stages."""

    lowercase: bool = True
    remove_punctuation: bool = True
    remove_stopwords: bool = True
    use_stemming: bool = False
    min_token_length: int = 2


DEFAULT_CONFIG = PreprocessorConfig()


def normalize_text(
    text: Any,
    lowercase: bool = True,
    remove_punctuation: bool = True,
) -> str:
    """
    Normalize raw text safely.

    Returns an empty string for None, non-string, or whitespace-only inputs.
    Applies NFKC normalization, optional lowercasing, and replaces punctuation
    or non-letter characters with spaces.
    """
    if not isinstance(text, str):
        return ""
    cleaned = unicodedata.normalize("NFKC", text).strip()
    if not cleaned:
        return ""
    if lowercase:
        cleaned = cleaned.lower()
    if remove_punctuation:
        cleaned = re.sub(r"[^a-zA-Z\s]+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def tokenize(normalized_text: str, min_token_length: int = 2) -> list[str]:
    """Extract alphabetic word tokens meeting the minimum token length."""
    if not normalized_text:
        return []
    tokens = TOKEN_PATTERN.findall(normalized_text.lower())
    if min_token_length > 1:
        return [tok for tok in tokens if len(tok) >= min_token_length]
    return tokens


def remove_stopwords(
    tokens: list[str],
    stopwords: frozenset[str] = ENGLISH_STOP_WORDS,
) -> list[str]:
    """Filter out stop words using O(1) hash-set membership checks."""
    return [tok for tok in tokens if tok not in stopwords]


def stem_tokens(tokens: list[str]) -> list[str]:
    """Apply Porter stemming to a token list."""
    return [_STEMMER.stem(tok) for tok in tokens]


def preprocess_text(
    text: Any,
    config: PreprocessorConfig = DEFAULT_CONFIG,
) -> list[str]:
    """
    Run the complete preprocessing pipeline on any text string (document or query).

    Guarantees identical normalization, tokenization, stop-word filtering, and
    optional stemming for both indexed documents and user search queries.
    """
    normalized = normalize_text(
        text,
        lowercase=config.lowercase,
        remove_punctuation=config.remove_punctuation,
    )
    if not normalized:
        return []

    tokens = tokenize(normalized, min_token_length=config.min_token_length)
    if config.remove_stopwords:
        tokens = remove_stopwords(tokens)
    if config.use_stemming:
        tokens = stem_tokens(tokens)
    return tokens


def preprocess_document(
    doc: dict[str, Any],
    config: PreprocessorConfig = DEFAULT_CONFIG,
) -> dict[str, Any] | None:
    """
    Preprocess a single raw document dictionary while preserving ID and metadata.

    Combines title and content so title terms are indexed alongside body terms.
    Returns None if doc_id is missing or content produces zero valid tokens.
    """
    if not isinstance(doc, dict):
        return None

    doc_id = str(doc.get("doc_id", "")).strip()
    title = str(doc.get("title", "")).strip()
    content = str(doc.get("content", "")).strip()

    if not doc_id or not title or not content:
        return None

    combined_text = f"{title}. {content}"
    tokens = preprocess_text(combined_text, config=config)
    if not tokens:
        return None

    return {
        "doc_id": doc_id,
        "title": title,
        "topic_category": str(doc.get("topic_category", "")).strip(),
        "source": str(doc.get("source", "")).strip(),
        "source_url": str(doc.get("source_url", "")).strip(),
        "raw_word_count": len(content.split()),
        "processed_token_count": len(tokens),
        "unique_token_count": len(set(tokens)),
        "tokens": tokens,
    }


def preprocess_corpus(
    raw_path: Path = RAW_DOCUMENTS_PATH,
    output_path: Path = PROCESSED_DOCUMENTS_PATH,
    config: PreprocessorConfig = DEFAULT_CONFIG,
) -> dict[str, Any]:
    """
    Load raw documents from documents.json, preprocess all valid documents, and
    save the result to mini_search_engine/data/processed/processed_documents.json.
    """
    raw_payload = load_raw_documents(raw_path)
    raw_docs = raw_payload.get("documents", [])

    processed_docs: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    skipped_invalid = 0

    for doc in raw_docs:
        processed = preprocess_document(doc, config=config)
        if processed is None:
            skipped_invalid += 1
            continue
        if processed["doc_id"] in seen_ids:
            raise ValueError(f"Duplicate doc_id encountered during preprocessing: {processed['doc_id']}")
        seen_ids.add(processed["doc_id"])
        processed_docs.append(processed)

    output_payload = {
        "metadata": {
            "source_raw_file": str(raw_path.name),
            "preprocessed_at_utc": datetime.now(timezone.utc).isoformat(),
            "config": asdict(config),
            "stopword_count": len(ENGLISH_STOP_WORDS),
            "total_input_documents": len(raw_docs),
            "total_processed_documents": len(processed_docs),
            "skipped_invalid_documents": skipped_invalid,
        },
        "documents": processed_docs,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(output_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return output_payload


def load_processed_documents(path: Path = PROCESSED_DOCUMENTS_PATH) -> dict[str, Any]:
    """Load preprocessed documents JSON from disk."""
    if not path.exists():
        raise FileNotFoundError(f"Processed documents file not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("documents"), list):
        raise ValueError(f"Invalid processed_documents.json structure in {path}")
    return payload


def main() -> None:
    """CLI entry point to preprocess the raw Wikipedia corpus."""
    payload = preprocess_corpus()
    meta = payload["metadata"]
    total_tokens = sum(d["processed_token_count"] for d in payload["documents"])
    print("=" * 72)
    print("MINI SEARCH ENGINE — TEXT PREPROCESSING COMPLETE")
    print("=" * 72)
    print(f"Input documents: {meta['total_input_documents']}")
    print(f"Processed documents: {meta['total_processed_documents']}")
    print(f"Skipped invalid: {meta['skipped_invalid_documents']}")
    print(f"Total processed tokens: {total_tokens:,}")
    print(f"Saved to: {PROCESSED_DOCUMENTS_PATH}")


if __name__ == "__main__":
    main()
