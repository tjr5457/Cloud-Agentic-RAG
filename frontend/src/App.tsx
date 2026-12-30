import { useEffect, useMemo, useState } from "react";
import { Database, GitBranch } from "lucide-react";
import {
  fetchAuthMe,
  fetchGraphTopology,
  fetchHealth,
  isDemoAuthMode,
  logout,
} from "./api/client";
import { ChatPanel } from "./components/ChatPanel";
import { ExecutionTrace } from "./components/ExecutionTrace";
import { Header } from "./components/Header";
import { KnowledgeBasePanel } from "./components/KnowledgeBasePanel";
import { LoginPanel } from "./components/LoginPanel";
import { useAgentChat } from "./hooks/useAgentChat";
import type {
  Actor,
  AuthMeResponse,
  GraphTopologyResponse,
  HealthResponse,
  UserRole,
} from "./types/rag";

type SidebarTab = "trace" | "kb";

interface WorkspaceProps {
  identity: AuthMeResponse | null;
  role: UserRole;
  onRoleChange: (role: UserRole) => void;
  onLogout?: () => void;
}

function Workspace({ identity, role, onRoleChange, onLogout }: WorkspaceProps) {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);
  const [topology, setTopology] = useState<GraphTopologyResponse | null>(null);
  const [activeTab, setActiveTab] = useState<SidebarTab>("trace");

  const actor = useMemo<Actor>(
    () =>
      identity
        ? {
            role: identity.role,
            userId: identity.user_id,
            namespaces: identity.namespaces ?? undefined,
          }
        : { role, userId: `demo-${role}` },
    [identity, role],
  );
  const canManageKb = role === "manager" || role === "admin";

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
        onRoleChange={onRoleChange}
        showRoleSwitcher={!identity}
        identity={identity}
        onLogout={onLogout}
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

export function App() {
  const demoMode = isDemoAuthMode();
  const [demoRole, setDemoRole] = useState<UserRole>("employee");
  const [identity, setIdentity] = useState<AuthMeResponse | null>(null);
  const [authChecked, setAuthChecked] = useState(demoMode);

  useEffect(() => {
    if (demoMode) return;
    let cancelled = false;
    fetchAuthMe()
      .then((me) => {
        if (!cancelled) {
          setIdentity(me);
          setAuthChecked(true);
        }
      })
      .catch(() => {
        if (!cancelled) {
          // Unauthenticated, expired session, or backend unreachable: show login.
          setIdentity(null);
          setAuthChecked(true);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [demoMode]);

  if (!authChecked) {
    return (
      <div className="login-screen">
        <div className="login-card login-checking">Checking your session…</div>
      </div>
    );
  }

  if (!demoMode && !identity) {
    return <LoginPanel onLogin={setIdentity} />;
  }

  const role: UserRole = demoMode ? demoRole : (identity?.role ?? "employee");

  async function handleLogout() {
    try {
      await logout();
    } catch {
      // The cookie may already be gone; clear the UI state regardless.
    }
    setIdentity(null);
  }

  return (
    <Workspace
      key={demoMode ? `demo-${demoRole}` : (identity?.user_id ?? "anonymous")}
      identity={demoMode ? null : identity}
      role={role}
      onRoleChange={setDemoRole}
      onLogout={demoMode ? undefined : handleLogout}
    />
  );
}

export default App;
