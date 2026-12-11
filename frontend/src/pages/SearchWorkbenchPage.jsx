import React, { useEffect, useState } from "react";
import { BookOpen, Clock, ExternalLink, Search, Users } from "lucide-react";
import { api, extractApiError } from "../api/client";
import { Badge, Button, Card, DataTable, EmptyState } from "../components/ui/Common";
import { useToast } from "../components/ui/ToastProvider";

const STUDENT_SUGGESTIONS = [
  "Python Machine Learning SQL",
  "React Node JavaScript Web",
  "Java System Design DSA",
  "Docker Kubernetes AWS Cloud",
];

const WIKI_SUGGESTIONS = [
  "artificial intelligence machine learning",
  "hash table algorithm data structure",
  "relational database sql indexing",
  "cloud computing distributed systems",
];

export function SearchWorkbenchPage() {
  const { addToast } = useToast();
  const [collection, setCollection] = useState("students");
  const [query, setQuery] = useState("Python Machine Learning SQL");
  const [filterStopwords, setFilterStopwords] = useState(true);
  const [branch, setBranch] = useState("All");
  const [collegeTier, setCollegeTier] = useState("All");
  const [topK, setTopK] = useState(8);

  const [studentRes, setStudentRes] = useState(null);
  const [wikiRes, setWikiRes] = useState(null);
  const [loading, setLoading] = useState(false);

  const runSearch = async (overrideQuery, overrideCollection) => {
    const activeCol = overrideCollection || collection;
    const activeQ = overrideQuery !== undefined ? overrideQuery : query;
    setLoading(true);
    try {
      if (activeCol === "students") {
        const res = await api.post("/api/search/students", {
          query: activeQ,
          top_k: Number(topK),
          branch,
          college_tier: collegeTier,
          filter_stopwords: filterStopwords,
        });
        setStudentRes(res.data);
      } else {
        const res = await api.post("/api/search/wikipedia", {
          query: activeQ,
          top_k: Number(topK),
          filter_stopwords: filterStopwords,
        });
        setWikiRes(res.data);
      }
    } catch (err) {
      addToast(`Search failed: ${extractApiError(err)}`, "error");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    runSearch("Python Machine Learning SQL", "students");
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const switchCollection = (nextCol) => {
    setCollection(nextCol);
    const defaultQ = nextCol === "students" ? STUDENT_SUGGESTIONS[0] : WIKI_SUGGESTIONS[0];
    setQuery(defaultQ);
    runSearch(defaultQ, nextCol);
  };

  const suggestions = collection === "students" ? STUDENT_SUGGESTIONS : WIKI_SUGGESTIONS;

  return (
    <div>
      <div className="page-header">
        <div>
          <h2 className="page-title">Mini Search Engine Workbench (DSA &amp; IR)</h2>
          <p className="page-desc">
            Custom Hash-Map Inverted Index &amp; TF-IDF Cosine Ranking built in Python — zero external search engines.
          </p>
        </div>
        <div style={{ display: "flex", gap: 8 }}>
          <Button
            variant={collection === "students" ? "primary" : "secondary"}
            size="sm"
            onClick={() => switchCollection("students")}
          >
            <Users size={14} /> Student Profiles (9,000)
          </Button>
          <Button
            variant={collection === "wikipedia" ? "primary" : "secondary"}
            size="sm"
            onClick={() => switchCollection("wikipedia")}
          >
            <BookOpen size={14} /> Wikipedia Articles (107)
          </Button>
        </div>
      </div>

      {/* Query Control Card */}
      <Card style={{ marginBottom: 18 }}>
        <form
          onSubmit={(e) => {
            e.preventDefault();
            runSearch();
          }}
          style={{ display: "flex", flexDirection: "column", gap: 12 }}
        >
          <div style={{ display: "flex", gap: 10, flexWrap: "wrap", alignItems: "flex-end" }}>
            <div className="field-group" style={{ flex: 1, minWidth: 260 }}>
              <label className="field-label" htmlFor="search-query-input">Search Query</label>
              <input
                id="search-query-input"
                type="text"
                className="text-input"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Enter skills, role, branch, or CS topic keywords..."
              />
            </div>

            {collection === "students" && (
              <>
                <div className="field-group">
                  <label className="field-label">Branch</label>
                  <select className="select-input" value={branch} onChange={(e) => setBranch(e.target.value)}>
                    {["All", "CSE", "IT", "ECE", "EEE", "MECH", "CIVIL"].map((b) => (
                      <option key={b} value={b}>{b}</option>
                    ))}
                  </select>
                </div>
                <div className="field-group">
                  <label className="field-label">College Tier</label>
                  <select className="select-input" value={collegeTier} onChange={(e) => setCollegeTier(e.target.value)}>
                    {["All", "Tier 1", "Tier 2", "Tier 3"].map((t) => (
                      <option key={t} value={t}>{t}</option>
                    ))}
                  </select>
                </div>
              </>
            )}

            <div className="field-group">
              <label className="field-label">Top K</label>
              <select className="select-input" value={topK} onChange={(e) => setTopK(Number(e.target.value))}>
                {[5, 8, 12, 20].map((k) => (
                  <option key={k} value={k}>{k}</option>
                ))}
              </select>
            </div>

            <Button type="submit" disabled={loading}>
              <Search size={15} />
              <span>{loading ? "Searching..." : "Search"}</span>
            </Button>
          </div>

          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", flexWrap: "wrap", gap: 10 }}>
            <div className="pill-list" style={{ alignItems: "center" }}>
              <span style={{ fontSize: 12, color: "var(--text-muted)", marginRight: 4 }}>Suggestions:</span>
              {suggestions.map((s) => (
                <button
                  key={s}
                  type="button"
                  className="chip-btn"
                  onClick={() => {
                    setQuery(s);
                    runSearch(s);
                  }}
                >
                  {s}
                </button>
              ))}
            </div>

            <label style={{ display: "inline-flex", alignItems: "center", gap: 6, fontSize: 13 }}>
              <input
                type="checkbox"
                checked={filterStopwords}
                onChange={(e) => setFilterStopwords(e.target.checked)}
              />
              Filter Stopwords
            </label>
          </div>
        </form>
      </Card>

      {/* STUDENT SEARCH: Side-by-side DSA II TF-IDF vs DSA I Keyword Match */}
      {collection === "students" && studentRes && (
        <div className="grid-2">
          <Card
            title="TF-IDF Ranking (DSA II)"
            subtitle={`Indexed: ${studentRes.indexed_documents.toLocaleString()} profiles | Terms: ${studentRes.unique_terms.toLocaleString()}`}
            action={
              <div style={{ display: "flex", gap: 6 }}>
                <Badge tone="indigo">{studentRes.tfidf.total_hits} hits</Badge>
                <Badge tone="green"><Clock size={12} /> {studentRes.tfidf.execution_time_ms} ms</Badge>
              </div>
            }
          >
            <DataTable
              columns={[
                { key: "rank", label: "#" },
                { key: "student_id", label: "Student ID" },
                { key: "branch", label: "Branch" },
                { key: "target_role", label: "Role" },
                { key: "relevance_score", label: "Cosine Score" },
                {
                  key: "matching_terms",
                  label: "Matched",
                  render: (arr) => (arr || []).join(", "),
                },
              ]}
              rows={studentRes.tfidf.results}
            />
          </Card>

          <Card
            title="Simple Keyword Match (DSA I)"
            subtitle="Ordered by distinct matched terms and raw positional frequency"
            action={
              <div style={{ display: "flex", gap: 6 }}>
                <Badge tone="blue">{studentRes.keyword_match.total_hits} hits</Badge>
                <Badge tone="green"><Clock size={12} /> {studentRes.keyword_match.execution_time_ms} ms</Badge>
              </div>
            }
          >
            <DataTable
              columns={[
                { key: "rank", label: "#" },
                { key: "student_id", label: "Student ID" },
                { key: "branch", label: "Branch" },
                { key: "matched_term_count", label: "Terms" },
                { key: "raw_occurrences", label: "Freq" },
                {
                  key: "matching_terms",
                  label: "Matched",
                  render: (arr) => (arr || []).join(", "),
                },
              ]}
              rows={studentRes.keyword_match.results}
            />
          </Card>
        </div>
      )}

      {/* WIKIPEDIA SEARCH */}
      {collection === "wikipedia" && wikiRes && (
        <Card
          title="Wikipedia Corpus Ranked Results (TF-IDF Cosine Similarity)"
          subtitle={`Corpus: ${wikiRes.indexed_documents} articles | Unique Terms: ${wikiRes.unique_terms.toLocaleString()} | Processed Query Terms: [${wikiRes.processed_terms.join(", ")}]`}
          action={
            <div style={{ display: "flex", gap: 6 }}>
              <Badge tone="indigo">{wikiRes.metrics?.candidate_document_count ?? 0} candidates</Badge>
              <Badge tone="green"><Clock size={12} /> {wikiRes.metrics?.total_execution_time_ms ?? 0} ms</Badge>
            </div>
          }
        >
          {wikiRes.results?.length === 0 ? (
            <EmptyState title="No matching Wikipedia articles found." />
          ) : (
            <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
              {wikiRes.results.map((doc) => (
                <div
                  key={doc.doc_id}
                  style={{
                    border: "1px solid var(--border-color)",
                    borderRadius: "var(--radius-md)",
                    padding: 14,
                    background: "var(--bg-surface-subtle)",
                  }}
                >
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
                    <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                      <Badge tone="indigo">#{doc.rank}</Badge>
                      <strong style={{ fontSize: 15 }}>{doc.title}</strong>
                      <span style={{ fontSize: 12, color: "var(--text-muted)" }}>({doc.doc_id})</span>
                    </div>
                    <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                      <Badge tone="green">Score: {doc.score}</Badge>
                      {doc.source_url && (
                        <a
                          href={doc.source_url}
                          target="_blank"
                          rel="noreferrer"
                          className="btn btn-secondary btn-sm"
                        >
                          Source <ExternalLink size={12} />
                        </a>
                      )}
                    </div>
                  </div>
                  <p style={{ margin: "8px 0 6px", fontSize: 13, color: "var(--text-secondary)" }}>
                    {doc.snippet}
                  </p>
                  <div style={{ fontSize: 12, color: "var(--text-muted)" }}>
                    Matched terms: <strong>{(doc.matched_terms || []).join(", ")}</strong>
                  </div>
                </div>
              ))}
            </div>
          )}
        </Card>
      )}
    </div>
  );
}
