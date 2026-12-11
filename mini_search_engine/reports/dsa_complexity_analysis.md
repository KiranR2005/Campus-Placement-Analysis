# Mini Search Engine — DSA Complexity Analysis (Phase 2)

**Modules Covered:**
- `mini_search_engine/src/preprocessing.py`
- `mini_search_engine/src/indexing.py`

**Measured Corpus Basis (`107` Wikipedia Articles):**
- Total Documents ($N$): **`107`**
- Raw Words: **`465,885`**
- Processed Token Occurrences ($T_{\text{total}}$): **`263,592`** (avg $\bar{T} = 2,463.48$, min $305$, max $7,793$)
- Unique Vocabulary Terms ($V$): **`17,908`**
- Average Posting-List Length ($\overline{\text{DF}}$): **`5.64`** documents per term (max $\text{DF} = 106$)
- Measured Index Construction Time: **`0.201260` seconds**
- Serialized Index Storage Size (`inverted_index.json`): **`3,419,415` bytes (`3.26 MB`)**

---

## 1. Tokenisation Time & Space Complexity

Let $L$ be the character length of a document (and $L_{\text{total}} = \sum_{d=1}^{N} L_d$ across the corpus).

- **Time Complexity:**
  - Unicode normalization (`unicodedata.normalize`), lowercasing, punctuation replacement, and regex scanning (`re.findall(r"[a-z]+", ...)`) each perform a single linear pass over the characters of the string: **$O(L)$** per document, or **$O(L_{\text{total}})$** across all `107` documents.
  - **Best / Average / Worst Case:** Because every character in a document must be examined to identify token boundaries, tokenisation is strictly **$\Theta(L)$** in best, average, and worst cases.
- **Space Complexity:**
  - Holding the normalized string and resulting token list of $T_d$ tokens requires **$O(L + T_d)$** auxiliary memory per document.
- **Corpus Example:** On `DOC_0001` (*Algorithm*) and the remaining `106` articles, tokenisation reduces `465,885` raw whitespace-delimited words (plus punctuation/formatting) into lowercase alphabetic tokens in linear time.

---

## 2. Stop-Word Removal Complexity

Let $T_d$ be the number of tokens in document $d$ before stop-word removal, and $|S| = 191$ be the size of `ENGLISH_STOP_WORDS` stored as a Python `frozenset` (Hash Set, DSA I).

- **Time Complexity (Hash Set vs Alternatives):**
  - **Hash Set (`frozenset`):** Each membership test `tok not in stopwords` hashes the token string and probes a bucket in **$O(1)$ average time** (and **$O(k)$** in character length $k$ of the short token). Filtering $T_d$ tokens takes **$O(T_d)$ average time** (or **$O(T_{\text{total}})$** across the corpus).
  - **Contrast with Linear Search / Sorted List:** Storing stop words in an unsorted `list` would cost $O(T_d \cdot |S|)$ (~191 comparisons per token); binary search in a sorted array would cost $O(T_d \log |S|)$. Using a Hash Set achieves optimal $O(1)$ expected lookup per token.
  - **Worst Case:** Under pathological hash collisions, a single hash lookup degrades to $O(|S|)$, giving $O(T_d \cdot |S|)$; Python's randomized string hashing makes collisions negligible in practice.
- **Space Complexity:**
  - Storing the static stop-word `frozenset` is **$O(|S|)$** constant overhead relative to corpus growth, plus **$O(T_d')$** for the filtered output list ($T_{\text{total}}' = 263,592$ kept tokens across all `107` documents, down from `465,885` raw words).

---

## 3. Hash-Map Insertion & Lookup Complexity

Python's built-in `dict` (`self.index` and `self.doc_freq`) is implemented as a compact **open-addressing hash table** (DSA I):

- **Average-Case Lookup (`self.index.get(term)`):** **$O(1)$** (specifically $O(k)$ to hash a term of length $k$, independent of vocabulary size $V = 17,908$).
- **Best-Case Lookup / Insertion:** **$O(1)$** when the computed slot hits directly on the first probe without probing collisions.
- **Average-Case Insertion (`self.index[term] = {doc_id: [pos]}`):** **Amortized $O(1)$**. Occasionally, when the hash table load factor exceeds ~2/3, Python resizes the underlying table ($O(V)$ for that single resize), which amortizes to $O(1)$ across $V$ insertions.
- **Worst-Case Lookup / Insertion:** **$O(V)$** if all $V$ keys collide onto the same probe chain (mitigated by SipHash randomization and dynamic resizing).
- **Corpus Advantage:** Looking up `"algorithm"` (`DF = 66`) or `"learning"` (`DF = 37`) checks one hash bucket in `self.index` in $O(1)$ time instead of scanning all `107` documents ($O(N \cdot \bar{T})$) or binary-searching a sorted vocabulary ($O(\log V)$).

---

## 4. Inverted Index Construction Complexity

In `InvertedIndex.build_from_documents`, we iterate once over each document $d \in \{1, \dots, N\}$ and once over each processed token position $(p, t)$ in document $d$:

- **Time Complexity:**
  - For each of the $T_{\text{total}} = 263,592$ token occurrences:
    1. Outer hash-map lookup/insert on `self.index[term]`: **$O(1)$ expected**.
    2. Inner hash-map lookup/insert on `postings[doc_id]`: **$O(1)$ expected**.
    3. Appending integer position `position` to Python `list`: **Amortized $O(1)$**.
    4. Updating `self.doc_freq[term]`: **$O(1)$ expected**.
  - Total index construction time across the corpus:
    $$\Theta\left(N + T_{\text{total}}\right) = O(T_{\text{total}})$$
    in the average case (and **$O(N \cdot \bar{T})$**).
  - **Measured Corpus Timing:** Building the complete positional index over `107` documents and `263,592` tokens took **`0.201260` seconds** on disk-loaded data.

---

## 5. Posting-List Storage Complexity

Our two-level Hash-Map structure stores:
1. **Vocabulary Hash Map (`self.index` + `self.doc_freq`):** $V = 17,908$ unique term keys.
2. **Document Posting Entries (`postings[doc_id]`):** One entry per unique `(term, doc_id)` pair, totaling:
   $$P = \sum_{t=1}^{V} \text{DF}(t) \approx 17,908 \times 5.64 \approx 101,001 \text{ document postings}$$
3. **Position Lists (`[pos_0, pos_1, ...]`):** Exactly one integer per processed token occurrence across the entire corpus, totaling $T_{\text{total}} = 263,592$ integer entries.
4. **Document Metadata & Lengths (`doc_lengths`, `doc_metadata`):** $O(N)$ ($N = 107$).

- **Total Space Complexity:**
  $$O\left(V + \sum_{t=1}^{V} \text{DF}(t) + T_{\text{total}} + N\right) = O\left(V + T_{\text{total}}\right)$$
  Notice that $\sum_{t=1}^{V} \text{DF}(t) \le T_{\text{total}}$ always holds because a term can appear in at most as many documents as its total occurrences.
- **Measured Storage Footprint:** Serialized `inverted_index.json` occupies **`3,419,415` bytes (`3.26 MB`)** on disk.

---

## 6. Document Frequency (`DF`) Calculation Complexity

In `InvertedIndex.add_document`, `self.doc_freq[term]` is incremented **only when `doc_id` is seen for the first time** in `postings = self.index[term]`:

- **During Index Construction:** **$O(1)$** amortized per token occurrence (incremental update alongside posting insertion — no second pass over the corpus required).
- **At Query / TF-IDF Time:**
  - `get_document_frequency(term)` performs a single dictionary lookup `self.doc_freq.get(term, 0)` (or `len(self.index[term])`) in **$O(1)$ expected time**.
  - **Comparison:** Without precomputed `doc_freq` / inverted postings, computing $\text{DF}(t)$ at query time would require scanning up to $N = 107$ documents ($O(T_{\text{total}})$ worst case). Precomputing `DF` makes Phase 3 IDF calculation $\log(N / \text{DF}(t))$ an **$O(1)$** operation per query term.

---

## Summary Table (DSA I & DSA II Connection)

| Operation | Underlying DSA Structure | Average Time Complexity | Worst-Case Time | Space Complexity | Measured on 107-Doc Corpus |
|---|---|---|---|---|---|
| Text Tokenisation | Linear scan + regex | $\Theta(L)$ per doc | $\Theta(L)$ | $O(L + T_d)$ | `465,885` raw words → `263,592` tokens |
| Stop-Word Removal | Hash Set (`frozenset`) | $O(T_d)$ | $O(T_d \cdot |S|)$ | $O(|S| + T_d')$ | $|S| = 191$ stop words |
| Term Lookup | Hash Map (`dict`) | $O(1)$ | $O(V)$ | $O(V)$ | $V = 17,908$ terms |
| Index Construction | Nested Hash Maps + Dynamic Arrays | $O(T_{\text{total}})$ | $O(T_{\text{total}} \cdot V)$ | $O(V + T_{\text{total}})$ | `0.201260 s` |
| Posting-List Storage | Hash Map → Dynamic `list[int]` | — | — | $O(V + \sum \text{DF}(t) + T_{\text{total}})$ | Avg posting len `5.64`; `3.26 MB` JSON |
| Document Frequency | Counter Hash Map (`dict[str, int]`) | $O(1)$ lookup & update | $O(V)$ | $O(V)$ | Exact match for all `17,908` terms |
