# Mini Search Engine — Query-Time Performance Report

**Wikipedia Corpus:** `107` documents | `17,908` unique terms | Index rebuild: `0.340831 s` | Index JSON: `3,419,415` bytes  
**Wikipedia Relevance (7 Labeled Benchmark Queries):** Mean Precision@5 = `0.4000` | Mean Recall@5 = `1.0000` | MRR = `1.0000`  
**Student-Profile Index:** `9,000` profiles | `89` unique terms | Build time: `0.187866 s`

---

## 1. Wikipedia Corpus Query-Time & Accuracy Benchmarks

| Query | Type | Candidates | Returned | Retrieval (ms) | Scoring (ms) | Total (ms) | P@5 | R@5 | MRR | Top Hit |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `inverted` | Single-Term (Rare) | 8 | 5 | 0.1501 | 0.0413 | 4.2057 | 0.20 | 1.00 | 1.00 | Inverted index |
| `algorithm` | Single-Term (Common) | 66 | 5 | 0.0355 | 0.0928 | 5.6888 | 0.20 | 1.00 | 1.00 | Algorithm |
| `inverted index` | Multi-Term (Domain) | 44 | 5 | 0.0337 | 0.0615 | 6.6980 | 0.40 | 1.00 | 1.00 | Inverted index |
| `machine learning gradient descent` | Multi-Term (4 words) | 76 | 5 | 0.0546 | 0.1263 | 8.2077 | 0.60 | 1.00 | 1.00 | Gradient descent |
| `hash table time complexity` | Multi-Term (DSA) | 102 | 5 | 0.0561 | 0.1674 | 4.6883 | 0.40 | 1.00 | 1.00 | Hash table |
| `mysql database acid transaction` | Multi-Term (DBMS) | 48 | 5 | 0.0391 | 0.0738 | 5.1164 | 0.60 | 1.00 | 1.00 | MySQL |
| `ARTIFICIAL INTELLIGENCE & NEURAL NETWORK!` | Uppercase + Punctuation | 70 | 5 | 0.0499 | 0.1308 | 11.2846 | 0.40 | 1.00 | 1.00 | Neural network (machine learning) |
| `xyzzy_nonexistent_token_999` | Unknown / Zero-Hit | 16 | 5 | 0.0312 | 0.0300 | 11.3923 | N/A | N/A | N/A | Lexical analysis |

---

## 2. Student-Profile Search: TF-IDF (DSA II) vs Simple Keyword Match (DSA I)

| Query | Hits | TF-IDF Time (ms) | Keyword Match Time (ms) |
|---|---:|---:|---:|
| `python machine learning` | 5098 | 22.1378 | 55.9816 |
| `software engineer dsa java` | 4548 | 20.5590 | 10.9941 |
| `aws docker cloud kubernetes` | 1137 | 5.9124 | 1.7995 |
| `sql power bi business analyst` | 5567 | 27.7055 | 9.6167 |
