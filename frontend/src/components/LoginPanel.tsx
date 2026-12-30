import { FormEvent, useState } from "react";
import { LockKeyhole, LogIn, Sparkles } from "lucide-react";
import { login } from "../api/client";
import type { AuthMeResponse } from "../types/rag";

interface LoginPanelProps {
  onLogin: (me: AuthMeResponse) => void;
}

export function LoginPanel({ onLogin }: LoginPanelProps) {
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [isSubmitting, setIsSubmitting] = useState(false);

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!username.trim() || !password || isSubmitting) return;

    setIsSubmitting(true);
    setError(null);
    try {
      const me = await login(username.trim(), password);
      onLogin(me);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Login failed. Please try again.");
      setPassword("");
    } finally {
      setIsSubmitting(false);
    }
  }

  return (
    <div className="login-screen">
      <form className="login-card" onSubmit={handleSubmit}>
        <div className="login-brand">
          <div className="brand-icon">
            <Sparkles size={18} />
          </div>
          <div>
            <h1 className="brand-title">Agentic RAG Studio</h1>
            <p className="brand-subtitle">Sign in with your workspace account</p>
          </div>
        </div>

        <label className="login-field">
          <span>Username</span>
          <input
            type="text"
            value={username}
            onChange={(e) => setUsername(e.target.value)}
            autoComplete="username"
            autoFocus
            required
            disabled={isSubmitting}
          />
        </label>

        <label className="login-field">
          <span>Password</span>
          <input
            type="password"
            value={password}
            onChange={(e) => setPassword(e.target.value)}
            autoComplete="current-password"
            required
            disabled={isSubmitting}
          />
        </label>

        {error && (
          <div className="status-banner error" role="alert">
            {error}
          </div>
        )}

        <button
          type="submit"
          className="login-submit"
          disabled={isSubmitting || !username.trim() || !password}
        >
          <LogIn size={15} />
          {isSubmitting ? "Signing in…" : "Sign in"}
        </button>

        <p className="login-note">
          <LockKeyhole size={13} />
          Your role and document access are assigned by your administrator.
        </p>
      </form>
    </div>
  );
}
