# Mini Search Engine — End-to-End Algorithm & Complexity Analysis (DSA I & II)

Consolidates time and space complexities across preprocessing, Hash-Map inverted indexing, TF-IDF scoring, cosine similarity, query processing, and ranked retrieval.

## 1. End-to-End Complexity Summary

| Stage | DSA Concept | Time Complexity | Space Complexity | Measured Basis |
|---|---|---|---|---|
| Document Tokenisation | Linear scan & regex | $\Theta(L)$ per doc | $O(L + T_d)$ | `107` docs (`465,885` raw words) |
| Stop-Word Filtering | Hash Set (`frozenset`) | $O(T_d)$ avg | $O(|S| + T_d')$ | `191` stop words → `263,592` tokens |
| Hash-Map Lookup / Insert | Open-addressing `dict` | $O(1)$ amortized | $O(V)$ | `17,908` terms (Wiki) |
| Inverted Index Build | Nested `dict` + position `list` | $O(T_{\text{total}})$ avg | $O(V + T_{\text{total}})$ | `0.20s` (Wiki) |
| TF-IDF & Norm Precomputation | Sparse vector traversal | $O(V + \sum \text{DF}(t))$ | $O(V + N)$ | `107` Wiki norms / `9,000` student norms |
| Query Processing & Scoring | Posting union over $|Q|$ terms | $O(\sum_{t \in Q} \text{DF}(t))$ | $O(C)$ candidates | `< 0.5 ms` retrieval + scoring |
| Result Ranking | Timsort over $C$ candidates | $O(C \log C)$ | $O(C)$ | Deterministic `(-score, -matches, doc_id)` |
| Snippet Extraction | Regex window search on top-$K$ | $O(K \cdot L_{\text{match}})$ | $O(K \cdot W)$ | Top-5 snippets (~`8–15 ms`) |
