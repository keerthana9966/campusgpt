import type {
  AskResponse,
  ChatTurn,
  Citation,
  DeleteDocumentResponse,
  DocumentInfo,
  HealthStatus,
  IngestResponse,
} from "../types";

export const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL ?? "http://localhost:8000";

export async function fetchHealth(): Promise<HealthStatus> {
  const res = await fetch(`${API_BASE_URL}/health`);
  if (!res.ok) {
    throw new Error(`Health check failed (${res.status})`);
  }
  return res.json() as Promise<HealthStatus>;
}

export async function fetchDocuments(): Promise<DocumentInfo[]> {
  const res = await fetch(`${API_BASE_URL}/documents`);
  if (!res.ok) {
    throw new Error(`Failed to fetch documents (${res.status})`);
  }
  const data = (await res.json()) as
    | DocumentInfo[]
    | { documents: DocumentInfo[] };
  return Array.isArray(data) ? data : data.documents;
}

export async function deleteDocument(
  documentId: string
): Promise<DeleteDocumentResponse> {
  const res = await fetch(
    `${API_BASE_URL}/documents/${encodeURIComponent(documentId)}`,
    { method: "DELETE" }
  );
  if (!res.ok) {
    const detail = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(detail.detail ?? `Delete failed (${res.status})`);
  }
  return res.json() as Promise<DeleteDocumentResponse>;
}

export async function resetConversation(conversationId: string): Promise<void> {
  const res = await fetch(
    `${API_BASE_URL}/conversations/${encodeURIComponent(conversationId)}/reset`,
    { method: "POST" }
  );
  if (!res.ok) {
    throw new Error(`Conversation reset failed (${res.status})`);
  }
}

export async function uploadDocuments(
  files: File[],
  force = false
): Promise<IngestResponse> {
  const formData = new FormData();
  for (const file of files) {
    formData.append("files", file);
  }
  const res = await fetch(
    `${API_BASE_URL}/ingest?force=${force ? "true" : "false"}`,
    {
      method: "POST",
      body: formData,
    }
  );
  if (!res.ok) {
    const detail = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(detail.detail ?? `Upload failed (${res.status})`);
  }
  return res.json() as Promise<IngestResponse>;
}

export interface StreamHandlers {
  onMeta?: (payload: {
    rewritten_query?: string | null;
    candidates: Citation[];
    confidence: number;
  }) => void;
  onToken?: (text: string) => void;
  onDone?: (payload: AskResponse) => void;
  onError?: (detail: string) => void;
}

export async function streamQuestion(
  params: {
    question: string;
    history: ChatTurn[];
    sessionId: string;
    fileFilter?: string;
    topK?: number;
  },
  handlers: StreamHandlers,
  signal?: AbortSignal
): Promise<void> {
  const res = await fetch(`${API_BASE_URL}/ask/stream`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    signal,
    body: JSON.stringify({
      question: params.question,
      history: params.history,
      session_id: params.sessionId,
      top_k: params.topK ?? 5,
      filters: params.fileFilter ? { file: params.fileFilter } : null,
      mode: "hybrid_rerank",
    }),
  });

  if (!res.ok) {
    if (res.status === 429 || res.status >= 500) {
      throw new Error("The AI service is busy. Please try again in a moment.");
    }
    const errBody = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(errBody.detail ?? `Request failed (${res.status})`);
  }
  if (!res.body) {
    throw new Error("Streaming response body unavailable.");
  }

  const reader = res.body.getReader();
  const onAbort = () => {
    reader.cancel().catch(() => {});
  };
  signal?.addEventListener("abort", onAbort, { once: true });

  const decoder = new TextDecoder();
  let buffer = "";
  let receivedDone = false;

  try {
    while (true) {
      if (signal?.aborted) return;
      const { done, value } = await reader.read();
      if (signal?.aborted) return;
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      const frames = buffer.split("\n\n");
      buffer = frames.pop() ?? "";

      for (const frame of frames) {
        if (signal?.aborted) return;
        if (!frame.trim()) continue;
        let eventType = "message";
        const dataLines: string[] = [];

        for (const line of frame.split("\n")) {
          if (line.startsWith("event:")) {
            eventType = line.slice("event:".length).trim();
          } else if (line.startsWith("data:")) {
            dataLines.push(line.slice("data:".length).trim());
          }
        }

        if (!dataLines.length) continue;
        const parsed = JSON.parse(dataLines.join("\n"));
        if (eventType === "meta") {
          handlers.onMeta?.(parsed);
        } else if (eventType === "token") {
          handlers.onToken?.(String(parsed.text ?? ""));
        } else if (eventType === "done") {
          receivedDone = true;
          handlers.onDone?.(parsed as AskResponse);
        } else if (eventType === "error") {
          receivedDone = true;
          handlers.onError?.(String(parsed.detail ?? "Streaming failed."));
        }
      }
    }

    if (!receivedDone && !signal?.aborted) {
      handlers.onError?.(
        "The AI service is busy. Please try again in a moment."
      );
    }
  } finally {
    signal?.removeEventListener("abort", onAbort);
  }
}
