# Mini Search Engine (Project 2)

An independent Python search engine module built inside the `Campus_Placement_Analytics` workspace to demonstrate core **Information Retrieval** and **Data Structures & Algorithms (DSA I & II)** concepts across a corpus of **100+ genuine Wikipedia articles**.

---

## 1. Project Objectives

1. Collect and validate a real-world corpus of **100+ distinct Wikipedia articles** across Computer Science, Algorithms & Data Structures, Artificial Intelligence, Databases, Systems, and Software Engineering.
2. Implement text preprocessing (cleaning, tokenization, lowercase normalization, and stop-word removal).
3. Build a custom **Inverted Index** from scratch using Python dictionaries (**Hash Maps**), storing Document ID, term frequency, and token positions.
4. Implement custom **TF-IDF ranking** (`TF` and `IDF = log(N / DF)`) directly in Python without external search engine APIs.
5. Support ranked query retrieval with document titles, relevant snippets, and relevance scores.
6. Measure query-time and indexing performance across query types and document counts, and document DSA I & II time/space complexity.
7. Provide an independent Streamlit search interface integrated cleanly with the main workspace.

---

## 2. Folder Structure

```text
mini_search_engine/
├── data/
│   ├── raw/documents.json          # Collected Wikipedia corpus (100+ articles + metadata)
│   └── processed/                  # Preprocessed corpus & index artifacts (Phase 2+)
├── corpus/                         # Optional local text corpus directory
├── src/
│   ├── __init__.py
│   ├── data_collection.py          # Phase 1: Wikipedia API collector & corpus validator
│   ├── preprocessing.py            # Phase 2: Tokenization, normalization & stop-words
│   ├── indexing.py                 # Phase 2/3: Custom Hash Map inverted index
│   ├── ranking.py                  # Phase 3: Custom TF-IDF scoring & ranking
│   ├── search.py                   # Phase 3: Query processing & snippet extraction
│   └── evaluation.py               # Phase 4: Query-time & index-time benchmarking
├── dashboard/
│   ├── app.py                      # Mini Search Engine Streamlit UI (Phase 5)
│   └── components/                 # Reusable search UI components
├── notebooks/                      # Prototyping & analysis notebooks
├── models/                         # Saved index/vocabulary artifacts (if persisted)
├── reports/
│   ├── dataset_report.md           # Phase 1: Generated corpus statistics & validation
│   ├── algorithm_analysis.md       # DSA I & II time/space complexity analysis
│   └── performance_report.md       # Query-time performance benchmarks
├── tests/
│   └── test_data_collection.py     # Phase 1: Corpus & validation unit tests
├── requirements.txt                # Project 2 Python dependencies
└── README.md                       # Project 2 documentation
```

---

## 3. Dataset Source, Structure & Collection Method

### Source & Attribution
- **Source:** English Wikipedia (`https://en.wikipedia.org`)
- **Collection Method:** Sequential HTTP requests to the official public **MediaWiki Action API** (`https://en.wikipedia.org/w/api.php`) using a descriptive `User-Agent` header, rate-limit delays, automatic retry/backoff on `429`/`5xx`, and `redirects=1`.
- **License & Attribution:** Content licensed under **CC BY-SA 4.0** by Wikipedia contributors; every document retains its canonical `source_url`, `wikipedia_page_id`, and attribution metadata.

### Dataset Structure (`data/raw/documents.json`)

```json
{
  "metadata": {
    "collection_method": "Wikipedia MediaWiki Action API (en.wikipedia.org/w/api.php)",
    "source": "Wikipedia (en.wikipedia.org)",
    "license": "CC BY-SA 4.0",
    "attribution": "Wikipedia contributors — retrieved via MediaWiki Action API",
    "collected_at_utc": "...",
    "total_attempted": 115,
    "total_documents": 115
  },
  "documents": [
    {
      "doc_id": "DOC_0001",
      "wikipedia_page_id": 775,
      "title": "Algorithm",
      "topic_category": "Algorithms & Data Structures",
      "source": "Wikipedia (en.wikipedia.org)",
      "source_url": "https://en.wikipedia.org/wiki/Algorithm",
      "license": "CC BY-SA 4.0",
      "attribution": "Wikipedia contributors (CC BY-SA 4.0)",
      "content": "...",
      "word_count": 3200,
      "content_sha256": "...",
      "retrieved_at_utc": "..."
    }
  ]
}
```

*(Note: Actual collected counts and word statistics are recorded in `reports/dataset_report.md` after running collection.)*

---

## 4. DSA Concepts & Planned Search Algorithm

### DSA I & DSA II Concepts
- **Hash Maps (`dict`):** $O(1)$ average-time vocabulary term lookup mapping each normalized token to its postings structure.
- **Inverted Index Data Structure:** `{term: {doc_id: {"tf": int, "positions": list[int]}}}` for fast boolean/ranked retrieval without scanning all $N$ documents sequentially.
- **Sorting & Top-$K$ Selection:** Ranking matching documents by cumulative TF-IDF score ($O(M \log M)$ sort or $O(M \log K)$ heap selection over $M$ matched documents).
- **String Tokenization & Hashing:** $O(L)$ linear pass over document text of length $L$ and SHA-256 content deduplication.

### Planned Search & Ranking Algorithm
1. **Preprocessing:** Lowercase normalization, punctuation cleaning, tokenization, and English stop-word removal.
2. **Indexing:** Build the Hash Map inverted index across all corpus documents, recording term frequencies ($TF$) and token positions (for snippet localization).
3. **TF-IDF Scoring:**
   - $\text{TF}(t, d)$ = Term Frequency of term $t$ in document $d$
   - $\text{IDF}(t) = \log\left(\frac{N}{\text{DF}(t)}\right)$, where $N$ is total documents and $\text{DF}(t)$ is number of documents containing $t$
   - Document relevance score = $\sum_{t \in Q} \text{TF}(t, d) \times \text{IDF}(t)$
4. **Result Retrieval:** Sort matched documents by descending relevance score and extract contextual snippets around matched query positions.

---

## 5. How to Run Corpus Collection & Validation

From the workspace root (`Campus_Placement_Analytics/`):

```powershell
# Collect 100+ Wikipedia articles into mini_search_engine/data/raw/documents.json
# and generate mini_search_engine/reports/dataset_report.md
python mini_search_engine/src/data_collection.py

# Run Project 2 corpus validation tests
python -m pytest mini_search_engine/tests/test_data_collection.py -v
```
