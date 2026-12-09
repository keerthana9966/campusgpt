import { BookOpen, FileText, Hash, X } from "lucide-react";
import type { Citation } from "../types";

interface CitationModalProps {
  citation: Citation | null;
  onClose: () => void;
}

export function CitationModal({ citation, onClose }: CitationModalProps) {
  if (!citation) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/50 p-4 backdrop-blur-sm"
      onClick={onClose}
      role="dialog"
      aria-modal="true"
      aria-label="Source citation details"
    >
      <div
        className="w-full max-w-lg rounded-2xl border border-slate-200 bg-white shadow-xl"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-start justify-between border-b border-slate-100 px-5 py-4">
          <div className="flex items-center gap-2.5">
            <span className="inline-flex h-7 w-7 items-center justify-center rounded-lg bg-indigo-600 text-xs font-semibold text-white">
              [{citation.index}]
            </span>
            <div>
              <h3 className="text-sm font-semibold text-slate-900">
                {citation.file}
              </h3>
              <p className="text-xs text-slate-500">
                Page {citation.page} &middot; {citation.section_title}
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg p-1.5 text-slate-400 hover:bg-slate-100 hover:text-slate-700"
            aria-label="Close citation"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="space-y-3 px-5 py-4">
          <div className="flex flex-wrap gap-2 text-xs text-slate-600">
            <span className="inline-flex items-center gap-1 rounded-md bg-slate-100 px-2 py-1">
              <FileText className="h-3.5 w-3.5 text-slate-500" />
              Page {citation.page}
            </span>
            <span className="inline-flex items-center gap-1 rounded-md bg-slate-100 px-2 py-1">
              <BookOpen className="h-3.5 w-3.5 text-slate-500" />
              {citation.section_title}
            </span>
            <span className="inline-flex items-center gap-1 rounded-md bg-emerald-50 px-2 py-1 text-emerald-700">
              <Hash className="h-3.5 w-3.5" />
              Score {citation.score.toFixed(3)}
            </span>
          </div>

          <div className="rounded-xl border border-slate-200 bg-slate-50 p-3.5 text-sm leading-relaxed text-slate-800">
            &ldquo;{citation.snippet}&rdquo;
          </div>
        </div>
      </div>
    </div>
  );
}
