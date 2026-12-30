import type {
  Actor,
  AuthMeResponse,
  ChatResponse,
  GraphTopologyResponse,
  HealthResponse,
  IngestResponse,
  KBStatsResponse,
  TraceStep,
  UserRole,
} from "../types/rag";

const API_BASE = "/api/v1";

/** Demo role headers are only allowed by the local Vite development server. */
const DEMO_AUTH_MODE = import.meta.env.DEV;

export class ApiError extends Error {
  status: number;
  code?: string;

  constructor(message: string, status: number, code?: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
  }
}

async function errorFromResponse(
  response: Response,
  fallback: string,
): Promise<ApiError> {
  let message = `${fallback} (${response.status})`;
  let code: string | undefined;
  try {
    const errBody = (await response.json()) as { detail?: string; code?: string };
    if (errBody.detail) message = errBody.detail;
    code = errBody.code;
  } catch {
    // Fallback to generic HTTP error message
  }
  return new ApiError(message, response.status, code);
}

export function isDemoAuthMode(): boolean {
  return DEMO_AUTH_MODE;
}

function actorHeaders(actor?: Actor): Record<string, string> {
  // Production identity is injected by the trusted auth proxy, never by the browser.
  if (!DEMO_AUTH_MODE || !actor) return {};
  const headers: Record<string, string> = {
    "X-User-Role": actor.role,
  };
  if (actor.userId) {
    headers["X-User-Id"] = actor.userId;
  }
  if (actor.namespaces && actor.namespaces.length > 0) {
    headers["X-User-Namespaces"] = actor.namespaces.join(",");
  }
  return headers;
}

async function requestJson<T>(
  path: string,
  init?: RequestInit,
  actor?: Actor,
): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, {
    credentials: "include",
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...actorHeaders(actor),
      ...(init?.headers ?? {}),
    },
  });

  if (!response.ok) {
    throw await errorFromResponse(response, "Request failed");
  }

  return (await response.json()) as T;
}

export function login(username: string, password: string): Promise<AuthMeResponse> {
  return requestJson<AuthMeResponse>("/auth/login", {
    method: "POST",
    body: JSON.stringify({ username, password }),
  });
}

export async function logout(): Promise<void> {
  await requestJson<{ status: string }>("/auth/logout", { method: "POST" });
}

export function fetchHealth(): Promise<HealthResponse> {
  return requestJson<HealthResponse>("/health");
}

export function fetchGraphTopology(): Promise<GraphTopologyResponse> {
  return requestJson<GraphTopologyResponse>("/graph");
}

export function fetchAuthMe(actor?: Actor): Promise<AuthMeResponse> {
  return requestJson<AuthMeResponse>("/auth/me", undefined, actor);
}

export function fetchKBStats(actor: Actor): Promise<KBStatsResponse> {
  return requestJson<KBStatsResponse>("/kb/stats", undefined, actor);
}

export function ingestUrl(
  url: string,
  namespace: string | undefined,
  accessLevel: UserRole,
  actor: Actor,
): Promise<IngestResponse> {
  return requestJson<IngestResponse>(
    "/ingest/url",
    {
      method: "POST",
      body: JSON.stringify({
        url,
        namespace: namespace?.trim() ? namespace.trim() : undefined,
        access_level: accessLevel,
      }),
    },
    actor,
  );
}

export function ingestText(
  payload: {
    title: string;
    content: string;
    source: string;
    namespace?: string;
    access_level: UserRole;
  },
  actor: Actor,
): Promise<IngestResponse> {
  return requestJson<IngestResponse>(
    "/ingest/text",
    {
      method: "POST",
      body: JSON.stringify({
        ...payload,
        namespace: payload.namespace?.trim() ? payload.namespace.trim() : undefined,
      }),
    },
    actor,
  );
}

export async function ingestFile(
  file: File,
  options: {
    title?: string;
    source?: string;
    namespace?: string;
    access_level: UserRole;
  },
  actor: Actor,
): Promise<IngestResponse> {
  const formData = new FormData();
  formData.append("file", file);
  if (options.title?.trim()) formData.append("title", options.title.trim());
  if (options.source?.trim()) formData.append("source", options.source.trim());
  if (options.namespace?.trim()) formData.append("namespace", options.namespace.trim());
  formData.append("access_level", options.access_level);

  const response = await fetch(`${API_BASE}/ingest/file`, {
    method: "POST",
    credentials: "include",
    headers: actorHeaders(actor),
    body: formData,
  });

  if (!response.ok) {
    throw await errorFromResponse(response, "Upload failed");
  }

  return (await response.json()) as IngestResponse;
}

export interface StreamHandlers {
  onNodeUpdate: (node: string, steps: TraceStep[]) => void;
  onFinal: (response: ChatResponse) => void;
}

export async function streamChatQuestion(
  question: string,
  namespace: string | undefined,
  handlers: StreamHandlers,
  actor: Actor,
  signal?: AbortSignal,
): Promise<void> {
  const response = await fetch(`${API_BASE}/chat/stream`, {
    method: "POST",
    credentials: "include",
    headers: {
      "Content-Type": "application/json",
      ...actorHeaders(actor),
    },
    body: JSON.stringify({
      question,
      namespace: namespace?.trim() ? namespace.trim() : undefined,
    }),
    signal,
  });

  if (!response.ok || !response.body) {
    throw await errorFromResponse(response, "Stream request failed");
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  const processBlock = (block: string) => {
    const lines = block.split("\n");
    let eventName = "message";
    const dataLines: string[] = [];

    for (const line of lines) {
      if (line.startsWith("event:")) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith("data:")) {
        dataLines.push(line.slice(5).trim());
      }
    }

    if (dataLines.length === 0) return;
    const rawData = dataLines.join("\n");
    const parsed = JSON.parse(rawData) as Record<string, unknown>;

    if (eventName === "node_update") {
      handlers.onNodeUpdate(
        String(parsed.node ?? ""),
        (parsed.trace_steps as TraceStep[]) ?? [],
      );
    } else if (eventName === "final") {
      handlers.onFinal(parsed as unknown as ChatResponse);
    } else if (eventName === "error") {
      throw new Error(String(parsed.detail ?? "Agent streaming error"));
    }
  };

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;

    buffer += decoder.decode(value, { stream: true });
    const parts = buffer.split("\n\n");
    buffer = parts.pop() ?? "";

    for (const part of parts) {
      if (part.trim()) {
        processBlock(part);
      }
    }
  }

  if (buffer.trim()) {
    processBlock(buffer);
  }
}
