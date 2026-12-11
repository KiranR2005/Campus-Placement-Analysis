# Mini Search Engine — Inverted Index Report

**Index File:** `mini_search_engine/data/processed/inverted_index.json`  
**Source Corpus:** `mini_search_engine/data/processed/processed_documents.json`  
**Validation Status:** **PASSED**

---

## 1. Index Statistics

| Metric | Measured Value |
|---|---:|
| Total Documents Indexed | 107 |
| Total Unique Terms (Vocabulary Size) | 17,908 |
| Total Token Occurrences | 263,592 |
| Average Document Length (tokens) | 2,463.48 |
| Maximum Document Length (tokens) | 7,793 |
| Minimum Document Length (tokens) | 305 |
| Average Posting-List Length (docs/term) | 5.64 |
| Maximum Posting-List Length (docs/term) | 106 |
| Index Construction Time | 0.201260 s |
| Index Storage Size | 3,419,415 bytes (3,339.27 KB / 3.26 MB) |

---

## 2. Top 20 Most Frequent Terms

| Rank | Term | Total Corpus Frequency | Document Frequency (DF) |
|---:|---|---:|---:|
| 1 | `data` | 2,910 | 100 |
| 2 | `model` | 1,093 | 83 |
| 3 | `time` | 1,066 | 98 |
| 4 | `search` | 965 | 67 |
| 5 | `function` | 921 | 73 |
| 6 | `system` | 916 | 79 |
| 7 | `example` | 856 | 102 |
| 8 | `language` | 848 | 73 |
| 9 | `learning` | 842 | 37 |
| 10 | `algorithm` | 821 | 66 |
| 11 | `first` | 816 | 94 |
| 12 | `node` | 812 | 39 |
| 13 | `number` | 765 | 97 |
| 14 | `memory` | 753 | 68 |
| 15 | `systems` | 740 | 85 |
| 16 | `machine` | 740 | 73 |
| 17 | `tree` | 721 | 46 |
| 18 | `set` | 708 | 95 |
| 19 | `software` | 687 | 74 |
| 20 | `computer` | 682 | 88 |

---

## 3. Structural Validation Summary

- Verified Documents: `107`
- Verified Vocabulary Terms: `17,908`
- Verified Indexed Positions: `263,592`
- Validation Errors: `0`
