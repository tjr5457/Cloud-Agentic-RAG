import { useEffect, useMemo, useState } from "react";
import { Database, GitBranch } from "lucide-react";
import { fetchAuthMe, fetchGraphTopology, fetchHealth, isDemoAuthMode } from "./api/client";
import { ChatPanel } from "./components/ChatPanel";
import { ExecutionTrace } from "./components/ExecutionTrace";
import { Header } from "./components/Header";
import { KnowledgeBasePanel } from "./components/KnowledgeBasePanel";
import { useAgentChat } from "./hooks/useAgentChat";
import type { Actor, GraphTopologyResponse, HealthResponse, UserRole } from "./types/rag";

type SidebarTab = "trace" | "kb";

export function App() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);
  const [topology, setTopology] = useState<GraphTopologyResponse | null>(null);
  const [activeTab, setActiveTab] = useState<SidebarTab>("trace");
  const demoMode = isDemoAuthMode();
  const [role, setRole] = useState<UserRole>("employee");
  const [roleLoaded, setRoleLoaded] = useState(demoMode);
  const actor = useMemo<Actor>(
    () => ({ role, userId: `demo-${role}` }),
    [role],
  );
  const canManageKb = roleLoaded && (role === "manager" || role === "admin");

  const {
    messages,
    activeTrace,
    activeNode,
    isStreaming,
    sendQuestion,
    clearMessages,
    selectTrace,
  } = useAgentChat(actor);

  useEffect(() => {
    fetchHealth()
      .then((data) => {
        setHealth(data);
        setHealthError(null);
      })
      .catch((err) => {
        setHealthError(err instanceof Error ? err.message : "Health check failed");
      });

    fetchGraphTopology()
      .then(setTopology)
      .catch(() => {
        // Fallback silently if topology endpoint isn't available yet
      });
  }, []);

  useEffect(() => {
    if (demoMode) return;
    fetchAuthMe()
      .then((me) => {
        setRole(me.role);
        setRoleLoaded(true);
      })
      .catch(() => {
        // Fail closed to the least-privileged view; API errors will surface
        // if the request is not authenticated by the trusted proxy.
        setRole("employee");
        setRoleLoaded(true);
      });
  }, [demoMode]);

  useEffect(() => {
    if (!canManageKb && activeTab === "kb") {
      setActiveTab("trace");
    }
  }, [activeTab, canManageKb]);

  return (
    <div className="app-shell">
      <Header
        health={health}
        healthError={healthError}
        role={role}
        onRoleChange={setRole}
        showRoleSwitcher={demoMode}
      />

      <main className="workspace-grid">
        <ChatPanel
          messages={messages}
          isStreaming={isStreaming}
          defaultNamespace={health?.pinecone_namespace ?? "langgraph-agentic-rag"}
          role={role}
          onSend={(question, ns) => {
            setActiveTab("trace");
            void sendQuestion(question, ns);
          }}
          onClear={clearMessages}
          onInspectTrace={(trace) => {
            selectTrace(trace);
            setActiveTab("trace");
          }}
        />

        <aside className="sidebar">
          <div className={`sidebar-tabs ${canManageKb ? "" : "single"}`}>
            <button
              type="button"
              className={`tab-btn ${activeTab === "trace" ? "active" : ""}`}
              onClick={() => setActiveTab("trace")}
            >
              <GitBranch size={15} />
              Agent Trace
            </button>
            {canManageKb && (
              <button
                type="button"
                className={`tab-btn ${activeTab === "kb" ? "active" : ""}`}
                onClick={() => setActiveTab("kb")}
              >
                <Database size={15} />
                Knowledge Base
              </button>
            )}
          </div>

          <div className="sidebar-content">
            {activeTab === "trace" ? (
              <ExecutionTrace
                topology={topology}
                trace={activeTrace}
                activeNode={activeNode}
                isStreaming={isStreaming}
              />
            ) : (
              <KnowledgeBasePanel actor={actor} />
            )}
          </div>
        </aside>
      </main>
    </div>
  );
}

export default App;
