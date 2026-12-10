import {
  AlertTriangle,
  Bot,
  Clock,
  Cpu,
  RotateCcw,
  ShieldAlert,
  User,
} from "lucide-react";
import type { ChatMessage, Citation } from "../types";

interface MessageBubbleProps {
  message: ChatMessage;
  onSelectCitation: (citation: Citation) => void;
  onRetry?: (message: ChatMessage) => void;
}

const CITATION_REGEX = /(\[\d+(?:\s*,\s*\d+)*\])/g;
const LATEX_SPAN_REGEX =
  /\$([^$\n]*\\(?:geq?|leq?|neq|approx|times|pm|%)[^$\n]*)\$/g;

const LATEX_REPLACEMENTS: ReadonlyArray<readonly [RegExp, string]> = [
  [/\\geq?(?![A-Za-z])/g, "≥"],
  [/\\leq?(?![A-Za-z])/g, "≤"],
  [/\\neq(?![A-Za-z])/g, "≠"],
  [/\\approx(?![A-Za-z])/g, "≈"],
  [/\\times(?![A-Za-z])/g, "×"],
  [/\\pm(?![A-Za-z])/g, "±"],
  [/\\%/g, "%"],
];

export function normalizeDisplayMath(text: string): string {
  if (!text || (!text.includes("\\") && !text.includes("$"))) {
    return text;
  }
  const replaceCommands = (value: string): string => {
    let out = value;
    for (const [pattern, symbol] of LATEX_REPLACEMENTS) {
      out = out.replace(pattern, symbol);
    }
    return out;
  };
  const unwrapped = text.replace(LATEX_SPAN_REGEX, (_full, inner: string) =>
    replaceCommands(inner).replace(/\s{2,}/g, " ").trim()
  );
  return replaceCommands(unwrapped);
}

export function MessageBubble({
  message,
  onSelectCitation,
  onRetry,
}: MessageBubbleProps) {
  const isUser = message.role === "user";
  const allCitations =
    message.citations && message.citations.length > 0
      ? message.citations
      : message.candidateCitations ?? [];

  const citationMap = new Map<number, Citation>(
    allCitations.map((c) => [c.index, c])
  );

  const renderContentWithChips = (text: string) => {
    const normalizedText = normalizeDisplayMath(text);
    const parts = normalizedText.split(CITATION_REGEX);
    return parts.map((part, idx) => {
      const match = /^\[(\d+(?:\s*,\s*\d+)*)\]$/.exec(part);
      if (!match) {
        return <span key={idx}>{part}</span>;
      }
      const nums = match[1].split(",").map((s) => Number(s.trim()));
      return (
        <span key={idx} className="inline-flex items-center gap-0.5 mx-0.5">
          {nums.map((num) => {
            const found = citationMap.get(num);
            if (!found) {
              return (
                <span
                  key={num}
                  className="rounded bg-slate-200 px-1 py-0.5 text-[11px] font-medium text-slate-600"
                >
                  [{num}]
                </span>
              );
            }
            return (
              <button
                key={num}
                type="button"
                onClick={() => onSelectCitation(found)}
                title={`${found.file} (p.${found.page})`}
                className="inline-flex items-center rounded-md bg-indigo-50 px-1.5 py-0.5 text-xs font-semibold text-indigo-700 ring-1 ring-indigo-200 transition hover:bg-indigo-600 hover:text-white"
              >
                [{num}]
              </button>
            );
          })}
        </span>
      );
    });
  };

  if (isUser) {
    return (
      <div className="flex justify-end gap-3">
        <div className="max-w-[85%] rounded-2xl rounded-tr-sm bg-indigo-600 px-4 py-3 text-sm leading-relaxed text-white shadow-sm sm:max-w-[75%]">
          <p className="whitespace-pre-wrap">{message.content}</p>
        </div>
        <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-indigo-100 text-indigo-700">
          <User className="h-4 w-4" />
        </div>
      </div>
    );
  }

  return (
    <div className="flex items-start gap-3">
      <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-slate-800 text-white">
        <Bot className="h-4 w-4" />
      </div>

      <div className="max-w-[90%] space-y-2 sm:max-w-[80%]">
        {message.rewrittenQuery && (
          <div className="text-[11px] text-slate-500">
            Searched as:{" "}
            <span className="italic text-slate-600">
              &ldquo;{message.rewrittenQuery}&rdquo;
            </span>
          </div>
        )}

        <div
          className={`rounded-2xl rounded-tl-sm border px-4 py-3 text-sm leading-relaxed shadow-sm ${
            message.error
              ? "border-rose-200 bg-rose-50 text-rose-800"
              : message.abstained
              ? "border-amber-200 bg-amber-50 text-amber-900"
              : "border-slate-200 bg-white text-slate-800"
          }`}
        >
          {message.error ? (
            <div className="space-y-2">
              {message.content && (
                <div className="whitespace-pre-wrap border-b border-rose-200 pb-2 text-slate-700">
                  {renderContentWithChips(message.content)}
                </div>
              )}
              <div className="flex items-start justify-between gap-3">
                <div className="flex items-start gap-2">
                  <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-rose-600" />
                  <span>{message.error}</span>
                </div>
                {onRetry && message.retryQuestion && (
                  <button
                    type="button"
                    onClick={() => onRetry(message)}
                    className="inline-flex shrink-0 items-center gap-1 rounded-lg border border-rose-300 bg-white px-2.5 py-1 text-xs font-medium text-rose-700 transition hover:bg-rose-100"
                  >
                    <RotateCcw className="h-3 w-3" />
                    Retry
                  </button>
                )}
              </div>
            </div>
          ) : (
            <>
              {message.abstained && (
                <div className="mb-1.5 inline-flex items-center gap-1.5 rounded-md bg-amber-100 px-2 py-0.5 text-xs font-medium text-amber-800">
                  <ShieldAlert className="h-3.5 w-3.5" />
                  Low confidence — abstained to prevent hallucination
                </div>
              )}
              <div className="whitespace-pre-wrap">
                {message.content ? (
                  renderContentWithChips(message.content)
                ) : (
                  <span className="inline-flex items-center gap-1.5 text-slate-400">
                    <span className="h-2 w-2 animate-pulse rounded-full bg-indigo-500" />
                    Searching regulations &amp; generating answer...
                  </span>
                )}
              </div>
            </>
          )}
        </div>

        {!message.isStreaming && !message.error && (
          <div className="flex flex-wrap items-center gap-2 text-xs text-slate-500">
            {message.citations &&
              message.citations.map((cit) => (
                <button
                  key={`${cit.chunk_id}-${cit.index}`}
                  type="button"
                  onClick={() => onSelectCitation(cit)}
                  className="inline-flex items-center gap-1 rounded-full border border-slate-200 bg-white px-2.5 py-0.5 text-xs text-slate-700 transition hover:border-indigo-300 hover:bg-indigo-50 hover:text-indigo-700"
                >
                  <span className="font-semibold text-indigo-600">
                    [{cit.index}]
                  </span>
                  <span className="max-w-[150px] truncate">{cit.file}</span>
                  <span className="text-slate-400">p.{cit.page}</span>
                </button>
              ))}

            {typeof message.latencyMs === "number" && (
              <span
                className="inline-flex items-center gap-1 text-[11px] text-slate-400"
                title={
                  message.stageLatencies
                    ? `Retrieve ${message.stageLatencies.retrieve_ms}ms | Rerank ${message.stageLatencies.rerank_ms}ms | Generate ${message.stageLatencies.generate_ms}ms`
                    : undefined
                }
              >
                <Clock className="h-3 w-3" />
                {message.latencyMs.toFixed(0)} ms
              </span>
            )}

            {message.provider && (
              <span className="inline-flex items-center gap-1 rounded-md bg-slate-100 px-2 py-0.5 text-[11px] font-medium text-slate-600">
                <Cpu className="h-3 w-3 text-slate-400" />
                {message.provider}
                {message.model ? ` · ${message.model}` : ""}
              </span>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
