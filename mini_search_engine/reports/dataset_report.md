# Mini Search Engine — Dataset Report

**Corpus File:** `mini_search_engine/data/raw/documents.json`  
**Collection Method:** Wikipedia MediaWiki Action API (en.wikipedia.org/w/api.php)  
**License & Attribution:** CC BY-SA 4.0 — Wikipedia contributors — retrieved via MediaWiki Action API  
**Collected At (UTC):** `2026-12-11T05:02:04.855207+00:00`  
**Collection Status:** **PASSED (Validated real Wikipedia corpus >= 100 unique documents)**

---

## 1. Corpus Summary Statistics

| Metric | Measured Value |
|---|---:|
| Total Documents | 107 |
| Unique Document Count (Content SHA-256) | 107 |
| Unique Document IDs | 107 |
| Unique Source URLs | 107 |
| Total Words | 465,885 |
| Average Words per Document | 4,354.07 |
| Minimum Words in a Document | 564 |
| Maximum Words in a Document | 13,326 |
| Duplicate Count (ID + URL + Content) | 0 |

---

## 2. Source Distribution

| Source | Document Count | Share (%) |
|---|---:|---:|
| Wikipedia (en.wikipedia.org) | 107 | 100.00% |

---

## 3. Topic Category Distribution

| Topic Category | Document Count | Share (%) |
|---|---:|---:|
| Algorithms & Data Structures | 22 | 20.56% |
| Artificial Intelligence & ML | 18 | 16.82% |
| Information Retrieval & NLP | 16 | 14.95% |
| Computer Science & Theory | 14 | 13.08% |
| Databases & Data Engineering | 14 | 13.08% |
| Systems & Networking | 12 | 11.21% |
| Software Engineering & Web | 11 | 10.28% |

---

## 4. Validation Checks

- At least 100 documents (`>= 100`): **PASS** (`107`)
- Unique document IDs: **PASS** (`0` duplicates)
- Unique article URLs: **PASS** (`0` duplicates)
- Valid HTTP/HTTPS source URLs: **PASS** (`0` invalid)
- Non-empty titles: **PASS** (`0` empty)
- Non-empty content: **PASS** (`0` empty)
- Duplicate content detection (SHA-256): **PASS** (`0` duplicates)
