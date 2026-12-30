import { FormEvent, useCallback, useEffect, useRef, useState } from "react";
import { Globe, Loader2, RefreshCw, ShieldCheck, Upload } from "lucide-react";
import { fetchKBStats, ingestFile, ingestUrl } from "../api/client";
import type { Actor, KBStatsResponse, UserRole } from "../types/rag";

const DEFAULT_URL = "https://modelcontextprotocol.io/docs/2026-07-28/getting-started/intro";
const ACCEPTED_FILE_TYPES = ".doc,.docx,.txt,.md,.pdf";

interface KnowledgeBasePanelProps {
  actor: Actor;
}

export function KnowledgeBasePanel({ actor }: KnowledgeBasePanelProps) {
  const [stats, setStats] = useState<KBStatsResponse | null>(null);
  const [statsLoading, setStatsLoading] = useState(false);
  const [statsError, setStatsError] = useState<string | null>(null);

  const [url, setUrl] = useState(DEFAULT_URL);
  const [urlNamespace, setUrlNamespace] = useState("");
  const [urlAccessLevel, setUrlAccessLevel] = useState<UserRole>("employee");
  const [urlLoading, setUrlLoading] = useState(false);

  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [title, setTitle] = useState("");
  const [source, setSource] = useState("");
  const [textNamespace, setTextNamespace] = useState("");
  const [textAccessLevel, setTextAccessLevel] = useState<UserRole>("employee");
  const [textLoading, setTextLoading] = useState(false);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const ingestLevels: UserRole[] =
    actor.role === "admin" ? ["employee", "manager", "admin"] : ["employee", "manager"];

  useEffect(() => {
    if (!ingestLevels.includes(urlAccessLevel)) {
      setUrlAccessLevel("employee");
    }
    if (!ingestLevels.includes(textAccessLevel)) {
      setTextAccessLevel("employee");
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [actor.role]);

  const [feedback, setFeedback] = useState<{
    kind: "success" | "error";
    text: string;
  } | null>(null);

  const loadStats = useCallback(async () => {
    setStatsLoading(true);
    setStatsError(null);
    try {
      const data = await fetchKBStats(actor);
      setStats(data);
    } catch (err) {
      setStatsError(err instanceof Error ? err.message : "Failed to load KB stats");
    } finally {
      setStatsLoading(false);
    }
  }, [actor]);

  useEffect(() => {
    void loadStats();
  }, [loadStats]);

  const handleIngestUrl = async (e: FormEvent) => {
    e.preventDefault();
    if (!url.trim() || urlLoading) return;
    setUrlLoading(true);
    setFeedback(null);
    try {
      const res = await ingestUrl(url.trim(), urlNamespace, urlAccessLevel, actor);
      setFeedback({
        kind: "success",
        text: `Indexed ${res.chunks_indexed} chunks from ${res.source} into namespace '${res.namespace}' at '${res.access_level}' access level.`,
      });
      await loadStats();
    } catch (err) {
      setFeedback({
        kind: "error",
        text: err instanceof Error ? err.message : "URL ingestion failed",
      });
    } finally {
      setUrlLoading(false);
    }
  };

  const handleIngestFile = async (e: FormEvent) => {
    e.preventDefault();
    if (!selectedFile || textLoading) return;
    setTextLoading(true);
    setFeedback(null);
    try {
      const res = await ingestFile(
        selectedFile,
        {
          title: title.trim() || undefined,
          source: source.trim() || undefined,
          namespace: textNamespace,
          access_level: textAccessLevel,
        },
        actor,
      );
      setFeedback({
        kind: "success",
        text: `Indexed ${res.chunks_indexed} chunks from '${res.filename || res.source}' into namespace '${res.namespace}' at '${res.access_level}' access level.`,
      });
      setTitle("");
      setSource("");
      setSelectedFile(null);
      if (fileInputRef.current) fileInputRef.current.value = "";
      await loadStats();
    } catch (err) {
      setFeedback({
        kind: "error",
        text: err instanceof Error ? err.message : "File upload failed",
      });
    } finally {
      setTextLoading(false);
    }
  };

  return (
    <>
      <div className="status-banner role-banner">
        <ShieldCheck size={14} />
        {actor.role === "admin"
          ? "Admin: can read and ingest every access level in any namespace."
          : "Manager: can read employee + manager documents and ingest up to manager level in allowed namespaces."}
      </div>

      <div className="panel-card">
        <div className="panel-title">
          <span>Pinecone Index Stats</span>
          <button
            type="button"
            className="btn btn-sm"
            onClick={() => void loadStats()}
            disabled={statsLoading}
          >
            <RefreshCw size={12} />
            Refresh
          </button>
        </div>

        {statsError ? (
          <div className="status-banner error">{statsError}</div>
        ) : stats ? (
          <>
            <div className="stats-row">
              <div className="stat-box">
                <div className="stat-label">Total Vectors</div>
                <div className="stat-value">{stats.total_vector_count}</div>
              </div>
              <div className="stat-box">
                <div className="stat-label">Dimension</div>
                <div className="stat-value">{stats.dimension}</div>
              </div>
            </div>
            <div style={{ fontSize: 12, color: "var(--text-muted)" }}>
              <strong>Namespaces:</strong>{" "}
              {Object.keys(stats.namespaces).length === 0
                ? "None yet"
                : Object.entries(stats.namespaces)
                    .map(([ns, info]) => `${ns} (${info.vector_count})`)
                    .join(", ")}
            </div>
          </>
        ) : (
          <div style={{ fontSize: 12, color: "var(--text-muted)" }}>Loading stats…</div>
        )}
      </div>

      {feedback && <div className={`status-banner ${feedback.kind}`}>{feedback.text}</div>}

      <div className="panel-card">
        <div className="panel-title">
          <span style={{ display: "inline-flex", gap: 6, alignItems: "center" }}>
            <Globe size={14} />
            Ingest Web URL
          </span>
        </div>
        <form className="form-stack" onSubmit={handleIngestUrl}>
          <div>
            <label className="field-label" htmlFor="ingest-url">
              Document URL
            </label>
            <input
              id="ingest-url"
              type="url"
              required
              className="input"
              style={{ width: "100%" }}
              value={url}
              onChange={(e) => setUrl(e.target.value)}
              placeholder="https://..."
            />
          </div>
          <div>
            <label className="field-label" htmlFor="ingest-url-ns">
              Namespace (optional)
            </label>
            <input
              id="ingest-url-ns"
              type="text"
              className="input"
              style={{ width: "100%" }}
              value={urlNamespace}
              onChange={(e) => setUrlNamespace(e.target.value)}
              placeholder={stats?.default_namespace ?? "langgraph-agentic-rag"}
            />
          </div>
          <div>
            <label className="field-label" htmlFor="ingest-url-level">
              Document access level
            </label>
            <select
              id="ingest-url-level"
              className="input"
              style={{ width: "100%" }}
              value={urlAccessLevel}
              onChange={(e) => setUrlAccessLevel(e.target.value as UserRole)}
            >
              {ingestLevels.map((level) => (
                <option key={level} value={level}>
                  {level.charAt(0).toUpperCase() + level.slice(1)}
                </option>
              ))}
            </select>
          </div>
          <button type="submit" className="btn btn-primary" disabled={urlLoading}>
            {urlLoading && <Loader2 size={14} />}
            {urlLoading ? "Indexing URL…" : "Ingest URL into KB"}
          </button>
        </form>
      </div>

      <div className="panel-card">
        <div className="panel-title">
          <span style={{ display: "inline-flex", gap: 6, alignItems: "center" }}>
            <Upload size={14} />
            Upload Document
          </span>
        </div>
        <form className="form-stack" onSubmit={handleIngestFile}>
          <div>
            <label className="field-label" htmlFor="ingest-file">
              Document file (.doc, .docx, .txt, .md, .pdf)
            </label>
            <input
              ref={fileInputRef}
              id="ingest-file"
              type="file"
              required
              accept={ACCEPTED_FILE_TYPES}
              className="input file-input"
              style={{ width: "100%" }}
              onChange={(e) => setSelectedFile(e.target.files?.[0] ?? null)}
            />
            {selectedFile && (
              <div style={{ fontSize: 11, color: "var(--text-muted)", marginTop: 4 }}>
                {selectedFile.name} · {(selectedFile.size / 1024).toFixed(1)} KB
              </div>
            )}
          </div>
          <div>
            <label className="field-label" htmlFor="ingest-title">
              Title (optional)
            </label>
            <input
              id="ingest-title"
              type="text"
              className="input"
              style={{ width: "100%" }}
              value={title}
              onChange={(e) => setTitle(e.target.value)}
              placeholder="Defaults to file name"
            />
          </div>
          <div>
            <label className="field-label" htmlFor="ingest-source">
              Source label (optional)
            </label>
            <input
              id="ingest-source"
              type="text"
              className="input"
              style={{ width: "100%" }}
              value={source}
              onChange={(e) => setSource(e.target.value)}
              placeholder="Defaults to file name"
            />
          </div>
          <div>
            <label className="field-label" htmlFor="ingest-text-ns">
              Namespace (optional)
            </label>
            <input
              id="ingest-text-ns"
              type="text"
              className="input"
              style={{ width: "100%" }}
              value={textNamespace}
              onChange={(e) => setTextNamespace(e.target.value)}
              placeholder={stats?.default_namespace ?? "langgraph-agentic-rag"}
            />
          </div>
          <div>
            <label className="field-label" htmlFor="ingest-text-level">
              Document access level
            </label>
            <select
              id="ingest-text-level"
              className="input"
              style={{ width: "100%" }}
              value={textAccessLevel}
              onChange={(e) => setTextAccessLevel(e.target.value as UserRole)}
            >
              {ingestLevels.map((level) => (
                <option key={level} value={level}>
                  {level.charAt(0).toUpperCase() + level.slice(1)}
                </option>
              ))}
            </select>
          </div>
          <div style={{ fontSize: 11, color: "var(--text-muted)" }}>
            Supported formats: .doc, .docx, .txt, .md, .pdf · max 10 MB. Text is extracted automatically and indexed into Pinecone.
          </div>
          <button type="submit" className="btn btn-primary" disabled={textLoading || !selectedFile}>
            {textLoading && <Loader2 size={14} />}
            {textLoading ? "Uploading File…" : "Upload File into KB"}
          </button>
        </form>
      </div>
    </>
  );
}
