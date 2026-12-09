import { useEffect, useMemo, useRef, useState } from "react";
import {
  GraduationCap,
  Menu,
  Plus,
  Send,
  ShieldCheck,
  Sparkles,
} from "lucide-react";
import {
  fetchDocuments,
  fetchHealth,
  streamQuestion,
  uploadDocuments,
} from "./api/client";
import { CitationModal } from "./components/CitationModal";
import { MessageBubble } from "./components/MessageBubble";
import { Sidebar } from "./components/Sidebar";
import type {
  ChatMessage,
  ChatTurn,
  Citation,
  DocumentInfo,
  HealthStatus,
} from "./types";

const STARTER_QUESTIONS = [
  "What is the minimum attendance required to appear in exams?",
  "What are the Dream and Super-Dream placement tiers?",
  "How many books can an Honours student borrow from the library?",
  "What is the hostel curfew time on weekends?",
];

export default function App() {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState("");
  const [isLoading, setIsLoading] = useState(false);
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [documents, setDocuments] = useState<DocumentInfo[]>([]);
  const [selectedFileFilter, setSelectedFileFilter] = useState("");
  const [activeCitation, setActiveCitation] = useState<Citation | null>(null);
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [sessionId, setSessionId] = useState(() => crypto.randomUUID());

  const bottomRef = useRef<HTMLDivElement | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  const refreshDocuments = async () => {
    try {
      const docs = await fetchDocuments();
      setDocuments(docs);
    } catch {
      // Backend might still be starting up
    }
  };

  useEffect(() => {
    fetchHealth()
      .then(setHealth)
      .catch(() => setHealth(null));
    refreshDocuments();
  }, []);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  const sourcesUsed = useMemo(() => {
    const map = new Map<string, Citation>();
    for (const msg of messages) {
      for (const cit of msg.citations ?? []) {
        if (!map.has(cit.chunk_id)) {
          map.set(cit.chunk_id, cit);
        }
      }
    }
    return Array.from(map.values());
  }, [messages]);

  const handleNewChat = () => {
    abortRef.current?.abort();
    setMessages([]);
    setIsLoading(false);
    setSessionId(crypto.randomUUID());
  };

  const handleUpload = async (files: File[]) => {
    const res = await uploadDocuments(files);
    await refreshDocuments();
    return res;
  };

  const sendQuestion = async (questionText: string) => {
    const trimmed = questionText.trim();
    if (!trimmed || isLoading) return;

    const historyTurns: ChatTurn[] = messages
      .filter((m) => !m.error && m.content)
      .slice(-6)
      .map((m) => ({ role: m.role, content: m.content }));

    const userMsg: ChatMessage = {
      id: crypto.randomUUID(),
      role: "user",
      content: trimmed,
    };
    const assistantId = crypto.randomUUID();
    const placeholderMsg: ChatMessage = {
      id: assistantId,
      role: "assistant",
      content: "",
      isStreaming: true,
    };

    setMessages((prev) => [...prev, userMsg, placeholderMsg]);
    setInput("");
    setIsLoading(true);

    const controller = new AbortController();
    abortRef.current = controller;

    try {
      await streamQuestion(
        {
          question: trimmed,
          history: historyTurns,
          sessionId,
          fileFilter: selectedFileFilter || undefined,
        },
        {
          onMeta: (meta) => {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantId
                  ? {
                      ...m,
                      candidateCitations: meta.candidates,
                      confidence: meta.confidence,
                      rewrittenQuery: meta.rewritten_query,
                    }
                  : m
              )
            );
          },
          onToken: (token) => {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantId
                  ? { ...m, content: m.content + token }
                  : m
              )
            );
          },
          onDone: (done) => {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantId
                  ? {
                      ...m,
                      content: done.answer,
                      citations: done.citations,
                      confidence: done.confidence,
                      abstained: done.abstained,
                      rewrittenQuery: done.rewritten_query,
                      latencyMs: done.latency_ms,
                      stageLatencies: done.stage_latencies,
                      isStreaming: false,
                    }
                  : m
              )
            );
          },
        },
        controller.signal
      );
    } catch (err) {
      if ((err as Error).name !== "AbortError") {
        const errMsg =
          err instanceof Error ? err.message : "Failed to get a response.";
        setMessages((prev) =>
          prev.map((m) =>
            m.id === assistantId
              ? { ...m, error: errMsg, isStreaming: false }
              : m
          )
        );
      }
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <div className="flex h-screen flex-col bg-slate-50">
      {/* Header */}
      <header className="flex items-center justify-between border-b border-slate-200 bg-white px-4 py-3 shadow-sm">
        <div className="flex items-center gap-3">
          <button
            type="button"
            onClick={() => setSidebarOpen(true)}
            className="rounded-lg p-1.5 text-slate-600 hover:bg-slate-100 md:hidden"
            aria-label="Open sidebar"
          >
            <Menu className="h-5 w-5" />
          </button>
          <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-indigo-600 text-white shadow-sm">
            <GraduationCap className="h-5 w-5" />
          </div>
          <div>
            <h1 className="text-base font-bold tracking-tight text-slate-900">
              CampusGPT
            </h1>
            <p className="text-xs text-slate-500">
              Grounded College Regulations &amp; Placement Assistant
            </p>
          </div>
        </div>

        <div className="flex items-center gap-2">
          {health && (
            <span className="hidden items-center gap-1.5 rounded-full border border-emerald-200 bg-emerald-50 px-2.5 py-1 text-xs font-medium text-emerald-700 sm:inline-flex">
              <ShieldCheck className="h-3.5 w-3.5" />
              {health.llm_provider} &middot;{" "}
              {health.guardrails_enabled ? "Guardrails ON" : "Guardrails OFF"}
            </span>
          )}
          <button
            type="button"
            onClick={handleNewChat}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 transition hover:bg-slate-50"
          >
            <Plus className="h-3.5 w-3.5" />
            New Chat
          </button>
        </div>
      </header>

      {/* Main Content */}
      <div className="flex min-h-0 flex-1">
        <Sidebar
          open={sidebarOpen}
          onClose={() => setSidebarOpen(false)}
          documents={documents}
          sourcesUsed={sourcesUsed}
          selectedFileFilter={selectedFileFilter}
          onSelectFileFilter={setSelectedFileFilter}
          onUpload={handleUpload}
          onSelectCitation={setActiveCitation}
        />

        <main className="flex min-w-0 flex-1 flex-col">
          <div className="flex-1 overflow-y-auto px-4 py-6 sm:px-6">
            <div className="mx-auto max-w-3xl space-y-6">
              {messages.length === 0 ? (
                <div className="rounded-2xl border border-slate-200 bg-white p-6 text-center shadow-sm sm:p-8">
                  <div className="mx-auto mb-3 flex h-12 w-12 items-center justify-center rounded-2xl bg-indigo-50 text-indigo-600">
                    <Sparkles className="h-6 w-6" />
                  </div>
                  <h2 className="text-lg font-semibold text-slate-900">
                    Ask anything about campus policies &amp; placements
                  </h2>
                  <p className="mx-auto mt-1 max-w-md text-sm text-slate-500">
                    Every answer is grounded in your uploaded documents with
                    clickable page-level citations. If information is missing,
                    CampusGPT abstains instead of guessing.
                  </p>
                  <div className="mt-5 grid gap-2 sm:grid-cols-2">
                    {STARTER_QUESTIONS.map((q) => (
                      <button
                        key={q}
                        type="button"
                        onClick={() => sendQuestion(q)}
                        className="rounded-xl border border-slate-200 bg-slate-50 px-3.5 py-2.5 text-left text-xs font-medium text-slate-700 transition hover:border-indigo-300 hover:bg-indigo-50/50 hover:text-indigo-700"
                      >
                        {q}
                      </button>
                    ))}
                  </div>
                </div>
              ) : (
                messages.map((msg) => (
                  <MessageBubble
                    key={msg.id}
                    message={msg}
                    onSelectCitation={setActiveCitation}
                  />
                ))
              )}
              <div ref={bottomRef} />
            </div>
          </div>

          {/* Composer */}
          <div className="border-t border-slate-200 bg-white px-4 py-3 sm:px-6">
            <form
              onSubmit={(e) => {
                e.preventDefault();
                sendQuestion(input);
              }}
              className="mx-auto flex max-w-3xl items-center gap-2"
            >
              <input
                type="text"
                value={input}
                onChange={(e) => setInput(e.target.value)}
                placeholder={
                  selectedFileFilter
                    ? `Ask within ${selectedFileFilter}...`
                    : "Ask a question about academic rules, exams, or placements..."
                }
                disabled={isLoading}
                className="flex-1 rounded-xl border border-slate-200 bg-slate-50 px-4 py-2.5 text-sm text-slate-900 placeholder-slate-400 focus:border-indigo-500 focus:bg-white focus:outline-none disabled:opacity-60"
              />
              <button
                type="submit"
                disabled={isLoading || !input.trim()}
                className="inline-flex h-10 items-center justify-center gap-1.5 rounded-xl bg-indigo-600 px-4 text-sm font-medium text-white shadow-sm transition hover:bg-indigo-700 disabled:cursor-not-allowed disabled:opacity-50"
              >
                <Send className="h-4 w-4" />
                <span className="hidden sm:inline">Ask</span>
              </button>
            </form>
          </div>
        </main>
      </div>

      <CitationModal
        citation={activeCitation}
        onClose={() => setActiveCitation(null)}
      />
    </div>
  );
}
