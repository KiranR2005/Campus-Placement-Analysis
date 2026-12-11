# Mini Search Engine — TF-IDF Ranking & Search Report

**Modules Covered:**
- `mini_search_engine/src/ranking.py`
- `mini_search_engine/src/search.py`

**Indexed Corpus Basis:** `107` Wikipedia articles (`17,908` unique terms, `263,592` processed tokens)

---

## 1. Custom TF-IDF & Cosine Similarity Formulas

All weighting and similarity logic is implemented from scratch in `src/ranking.py` without external search engines or `TfidfVectorizer`:

1. **Normalized Term Frequency ($\text{TF}$):**
   $$\text{TF}(t, d) = \frac{\text{freq}(t, d)}{|d|}$$
   where $\text{freq}(t, d)$ is the number of occurrences of term $t$ in document $d$ (`len(index[t][d])`), and $|d|$ is total processed tokens in $d$ (`doc_lengths[d]`). Dividing by $|d|$ prevents long documents from dominating solely due to word count.

2. **Smoothed Inverse Document Frequency ($\text{IDF}$):**
   $$\text{IDF}(t) = \ln\left(\frac{N + 1}{\text{DF}(t) + 1}\right) + 1$$
   where $N = 107$ is the total number of indexed documents and $\text{DF}(t)$ is the document frequency (`doc_freq[t]`). Adding $+1$ prevents division by zero and guarantees positive weights ($\text{IDF}(t) \ge 1.0$) even if a term appears in every document.

3. **TF-IDF Weight:**
   $$\text{TF-IDF}(t, d) = \text{TF}(t, d) \times \text{IDF}(t)$$
   Applied symmetrically to active query terms $t \in Q$ using $\text{TF}(t, q) = \text{freq}(t, q) / |Q_{\text{known}}|$.

4. **Cosine Similarity:**
   $$\text{cosine\_similarity}(\mathbf{v}_q, \mathbf{v}_d) = \frac{\sum_{t \in Q \cap d} v_{q,t} \cdot v_{d,t}}{\|\mathbf{v}_q\|_2 \cdot \|\mathbf{v}_d\|_2}$$
   where document norms $\|\mathbf{v}_d\|_2$ are precomputed once across all vocabulary terms, and query scoring touches only candidate documents retrieved from the Hash-Map inverted index. Unknown query terms are safely ignored, and zero-norm inputs return `0.0`.

---

## 2. Worked Example Using Actual Corpus Values

**Query:** `"inverted index"` ($N = 107$)

- **IDF Calculations:**
  - `'inverted'`: $\text{DF} = 8 \implies \text{IDF} = \ln\left(\frac{108}{9}\right) + 1 = 3.484907$
  - `'index'`: $\text{DF} = 42 \implies \text{IDF} = \ln\left(\frac{108}{43}\right) + 1 = 1.920931$
- **Query Vector ($\mathbf{v}_q$):**
  - $\text{TF} = 1/2 = 0.5$ for each term:
    - $v_{q,\text{inverted}} = 0.5 \times 3.484907 = 1.742453$
    - $v_{q,\text{index}} = 0.5 \times 1.920931 = 0.960466$
  - $\|\mathbf{v}_q\|_2 = \sqrt{1.742453^2 + 0.960466^2} = 1.989633$
- **Top Matching Document (`DOC_0025` — *Inverted index*):**
  - Document length $|d| = 393$ tokens; precomputed $\|\mathbf{v}_d\|_2 = 0.317287$
  - `'inverted'` occurs `26` times: $\text{TF} = 26 / 393 = 0.066158$, $\text{TF-IDF} = 0.230554$
  - `'index'` occurs `26` times: $\text{TF} = 26 / 393 = 0.066158$, $\text{TF-IDF} = 0.127085$
  - Dot product $= (1.742453 \times 0.230554) + (0.960466 \times 0.127085) = 0.523791$
  - **Cosine Similarity:** $\frac{0.523791}{1.989633 \times 0.317287} = \mathbf{0.829721}$

---

## 3. Ranking Process & Deterministic Tie-Breaking

1. Preprocess query with the exact same `preprocess_text()` pipeline used during indexing.
2. Retrieve postings via $O(1)$ Hash-Map lookups in `InvertedIndex.lookup(term)`.
3. Score candidate documents using precomputed `doc_norms` and sparse query weights.
4. Sort candidates deterministically by `(-cosine_similarity, -matched_term_count, doc_id)` and return top-$k$ results with contextual snippets highlighted from raw article text (`**term**`).

---

## 4. Measured Search Performance on the 107-Document Corpus

| Query | Known Terms | Candidates | Returned | Preproc (ms) | Retrieval (ms) | Scoring (ms) | Ranking + Snippets (ms) | Total (ms) | Top Hit (Score) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `"inverted index"` | 2 | 44 | 5 | 0.1705 | 0.1446 | 0.1156 | 9.8770 | 10.3119 | `DOC_0025` *Inverted index* (`0.829721`) |
| `"machine learning gradient descent"` | 4 | 76 | 5 | 0.0265 | 0.0629 | 0.1605 | 12.8075 | 13.0607 | `DOC_0052` *Gradient descent* (`0.705592`) |
| `"hash table time complexity"` | 4 | 102 | 5 | 0.0388 | 0.1207 | 0.3728 | 8.0025 | 8.5371 | `DOC_0003` *Hash table* (`0.623427`) |
| `"mysql database acid transaction"` | 4 | 48 | 5 | 0.0166 | 0.0421 | 0.0763 | 10.3995 | 10.5360 | `DOC_0074` *MySQL* (`0.562234`) |
| `"artificial intelligence neural network"` | 4 | 70 | 5 | 0.0300 | 0.0668 | 0.1588 | 14.9037 | 15.1613 | `DOC_0043` *Neural network (machine learning)* (`0.383245`) |

*(Note: Most of the ~8–15 ms total latency is spent scanning raw article text to generate highlighted snippets for the top-$k$ results; candidate retrieval and TF-IDF scoring themselves complete in `< 0.5 ms`.)*

---

## 5. Limitations

1. **Exact Lexical Matching:** Without stemming enabled or synonym expansion, morphological variants (e.g., `"indexing"` vs `"index"`) are treated as distinct vocabulary terms.
2. **Bag-of-Words Scoring:** TF-IDF cosine similarity treats terms independently; phrase proximity or word order is not weighted in the relevance score (though positions are stored in the inverted index).
3. **Title Weighting:** Title tokens are combined with body content equally rather than given an explicit title boost factor.
4. **Corpus Scope:** Search coverage is limited to the `107` collected CS/AI/Engineering Wikipedia articles.
