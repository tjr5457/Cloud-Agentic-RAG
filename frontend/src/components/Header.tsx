import { Activity, Cpu, Database, LogOut, ShieldCheck, Sparkles, User } from "lucide-react";
import type { AuthMeResponse, HealthResponse, UserRole } from "../types/rag";

interface HeaderProps {
  health: HealthResponse | null;
  healthError: string | null;
  role: UserRole;
  onRoleChange: (role: UserRole) => void;
  showRoleSwitcher?: boolean;
  identity?: AuthMeResponse | null;
  onLogout?: () => void;
}

const ROLE_LABELS: Record<UserRole, string> = {
  employee: "Employee",
  manager: "Manager",
  admin: "Admin",
};

const ROLE_ACCESS: Record<UserRole, string> = {
  employee: "employee docs",
  manager: "employee + manager docs",
  admin: "all docs + all namespaces",
};

export function Header({
  health,
  healthError,
  role,
  onRoleChange,
  showRoleSwitcher = true,
  identity = null,
  onLogout,
}: HeaderProps) {
  const isHealthy = health?.status === "ok";

  return (
    <header className="app-header">
      <div className="brand">
        <div className="brand-icon">
          <Sparkles size={18} />
        </div>
        <div>
          <h1 className="brand-title">{health?.app_name ?? "Agentic RAG Studio"}</h1>
          <p className="brand-subtitle">
            LangGraph Router · Role-Filtered KB · Trust-Screened Web Fallback
          </p>
        </div>
      </div>

      <div className="header-pills">
        {showRoleSwitcher && (
          <label className="role-switcher" title="Demo identity headers for local development">
            <ShieldCheck size={13} />
            <span>Role</span>
            <select
              className="role-select"
              value={role}
              onChange={(e) => onRoleChange(e.target.value as UserRole)}
              aria-label="Current user role"
            >
              <option value="employee">Employee</option>
              <option value="manager">Manager</option>
              <option value="admin">Admin</option>
            </select>
          </label>
        )}
        {identity && (
          <span className="pill pill-user" title="Signed in account">
            <User size={13} />
            {identity.user_id}
          </span>
        )}
        <span className="pill pill-role">
          <ShieldCheck size={13} />
          {ROLE_LABELS[role]}: {ROLE_ACCESS[role]}
        </span>
        {onLogout && (
          <button type="button" className="logout-btn" onClick={onLogout}>
            <LogOut size={13} />
            Sign out
          </button>
        )}

        {healthError ? (
          <span className="pill pill-warn">
            <Activity size={13} />
            Backend unreachable
          </span>
        ) : health ? (
          <>
            <span className={`pill ${isHealthy ? "pill-ok" : "pill-warn"}`}>
              <Activity size={13} />
              {isHealthy ? "All services ready" : `Missing: ${health.missing_keys.join(", ")}`}
            </span>
            <span className="pill">
              <Cpu size={13} />
              {health.llm_model}
            </span>
            <span className="pill">
              <Database size={13} />
              {health.pinecone_index} ({health.pinecone_namespace})
            </span>
          </>
        ) : (
          <span className="pill">Connecting…</span>
        )}
      </div>
    </header>
  );
}
