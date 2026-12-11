import { useRef, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  FileText,
  Filter,
  FolderOpen,
  Loader2,
  Trash2,
  Upload,
  X,
} from "lucide-react";
import type { Citation, DocumentInfo, IngestResponse } from "../types";

interface SidebarProps {
  open: boolean;
  onClose: () => void;
  demoMode?: boolean;
  documents: DocumentInfo[];
  sourcesUsed: Citation[];
  selectedFileFilter: string;
  deletingDocId: string | null;
  onSelectFileFilter: (file: string) => void;
  onUpload: (files: File[]) => Promise<IngestResponse>;
  onDeleteDocument: (doc: DocumentInfo) => Promise<void>;
  onSelectCitation: (citation: Citation) => void;
}

export function Sidebar({
  open,
  onClose,
  demoMode = false,
  documents,
  sourcesUsed,
  selectedFileFilter,
  deletingDocId,
  onSelectFileFilter,
  onUpload,
  onDeleteDocument,
  onSelectCitation,
}: SidebarProps) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [uploading, setUploading] = useState(false);
  const [uploadNotice, setUploadNotice] = useState<string | null>(null);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [confirmDoc, setConfirmDoc] = useState<DocumentInfo | null>(null);

  const handleFiles = async (fileList: FileList | null) => {
    if (!fileList || fileList.length === 0) return;
    setUploading(true);
    setUploadNotice(null);
    setUploadError(null);
    try {
      const result = await onUpload(Array.from(fileList));
      setUploadNotice(
        `Processed ${result.files_processed} file(s): ${result.chunks_created} chunks added, ${result.chunks_skipped} skipped.`
      );
    } catch (err) {
      setUploadError(err instanceof Error ? err.message : "Upload failed.");
    } finally {
      setUploading(false);
      if (fileInputRef.current) {
        fileInputRef.current.value = "";
      }
    }
  };

  const handleConfirmDelete = async () => {
    if (!confirmDoc) return;
    const target = confirmDoc;
    setConfirmDoc(null);
    await onDeleteDocument(target);
  };

  return (
    <>
      {open && (
        <div
          className="fixed inset-0 z-30 bg-slate-900/40 md:hidden"
          onClick={onClose}
        />
      )}
      <aside
        className={`fixed inset-y-0 left-0 z-40 flex w-80 flex-col border-r border-slate-200 bg-white transition-transform duration-200 md:static md:translate-x-0 ${
          open ? "translate-x-0" : "-translate-x-full"
        }`}
      >
        <div className="flex items-center justify-between border-b border-slate-100 px-4 py-3.5 md:hidden">
          <span className="text-sm font-semibold text-slate-900">
            Documents &amp; Sources
          </span>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg p-1 text-slate-500 hover:bg-slate-100"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="flex-1 space-y-6 overflow-y-auto p-4">
          {/* Upload Panel (hidden in read-only demo mode) */}
          {!demoMode && (
            <section className="space-y-2.5">
              <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                Ingest Documents
              </h2>
              <input
                ref={fileInputRef}
                type="file"
                multiple
                accept=".pdf,.docx,.txt,.md"
                className="hidden"
                onChange={(e) => handleFiles(e.target.files)}
              />
              <button
                type="button"
                disabled={uploading}
                onClick={() => fileInputRef.current?.click()}
                className="flex w-full flex-col items-center justify-center gap-1.5 rounded-xl border-2 border-dashed border-slate-200 bg-slate-50 px-3 py-4 text-center transition hover:border-indigo-400 hover:bg-indigo-50/40 disabled:opacity-60"
              >
                {uploading ? (
                  <Loader2 className="h-5 w-5 animate-spin text-indigo-600" />
                ) : (
                  <Upload className="h-5 w-5 text-indigo-600" />
                )}
                <span className="text-xs font-medium text-slate-700">
                  {uploading ? "Ingesting..." : "Upload PDF, DOCX, or TXT"}
                </span>
                <span className="text-[11px] text-slate-400">
                  Deduplicated by content hash
                </span>
              </button>

              {uploadNotice && (
                <div className="flex items-start gap-1.5 rounded-lg bg-emerald-50 p-2.5 text-xs text-emerald-800">
                  <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0 text-emerald-600" />
                  <span>{uploadNotice}</span>
                </div>
              )}
              {uploadError && (
                <div className="rounded-lg bg-rose-50 p-2.5 text-xs text-rose-700">
                  {uploadError}
                </div>
              )}
            </section>
          )}

          {/* Indexed Corpus + Filter */}
          <section className="space-y-2.5">
            <div className="flex items-center justify-between">
              <h2 className="flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-slate-500">
                <FolderOpen className="h-3.5 w-3.5" />
                Indexed Corpus ({documents.length})
              </h2>
            </div>

            {documents.length > 0 && (
              <div className="flex items-center gap-1.5">
                <Filter className="h-3.5 w-3.5 text-slate-400" />
                <select
                  aria-label="Filter by document"
                  value={selectedFileFilter}
                  onChange={(e) => onSelectFileFilter(e.target.value)}
                  className="w-full rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs text-slate-700 focus:border-indigo-500 focus:outline-none"
                >
                  <option value="">All documents</option>
                  {documents.map((doc) => (
                    <option key={doc.id} value={doc.file_name}>
                      {doc.file_name} ({doc.chunk_count} chunks)
                    </option>
                  ))}
                </select>
              </div>
            )}

            <ul className="space-y-1.5">
              {documents.length === 0 ? (
                <li className="rounded-lg bg-slate-50 p-2.5 text-xs text-slate-500">
                  No documents indexed yet. Upload files above or run{" "}
                  <code>make ingest</code>.
                </li>
              ) : (
                documents.map((doc) => {
                  const isDeleting = deletingDocId === doc.id;
                  return (
                    <li
                      key={doc.id}
                      className="flex items-center justify-between gap-2 rounded-lg border border-slate-100 bg-slate-50/70 px-2.5 py-2 text-xs"
                    >
                      <span
                        className="min-w-0 flex-1 truncate font-medium text-slate-700"
                        title={doc.file_name}
                      >
                        {doc.file_name}
                      </span>
                      <div className="flex shrink-0 items-center gap-1.5">
                        <span className="rounded bg-white px-1.5 py-0.5 text-[11px] text-slate-500 ring-1 ring-slate-200">
                          {doc.chunk_count}
                        </span>
                        {!demoMode && (
                          <button
                            type="button"
                            disabled={deletingDocId !== null}
                            onClick={() => setConfirmDoc(doc)}
                            aria-label={`Delete ${doc.file_name}`}
                            title={`Delete ${doc.file_name}`}
                            className="rounded p-1 text-slate-400 transition hover:bg-rose-50 hover:text-rose-600 disabled:cursor-not-allowed disabled:opacity-50"
                          >
                            {isDeleting ? (
                              <Loader2 className="h-3.5 w-3.5 animate-spin text-rose-600" />
                            ) : (
                              <Trash2 className="h-3.5 w-3.5" />
                            )}
                          </button>
                        )}
                      </div>
                    </li>
                  );
                })
              )}
            </ul>
          </section>

          {/* Sources Used */}
          <section className="space-y-2.5">
            <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
              Sources Used ({sourcesUsed.length})
            </h2>
            {sourcesUsed.length === 0 ? (
              <p className="text-xs text-slate-400">
                Cited document passages from your conversation will appear here.
              </p>
            ) : (
              <ul className="space-y-2">
                {sourcesUsed.map((src) => (
                  <li key={`${src.chunk_id}-${src.index}`}>
                    <button
                      type="button"
                      onClick={() => onSelectCitation(src)}
                      className="w-full rounded-xl border border-slate-200 bg-white p-2.5 text-left transition hover:border-indigo-300 hover:bg-indigo-50/30"
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="flex items-center gap-1.5 truncate text-xs font-semibold text-slate-800">
                          <FileText className="h-3.5 w-3.5 shrink-0 text-indigo-600" />
                          <span className="truncate">{src.file}</span>
                        </span>
                        <span className="shrink-0 text-[11px] font-medium text-indigo-600">
                          p.{src.page}
                        </span>
                      </div>
                      <p className="mt-1 line-clamp-2 text-[11px] text-slate-500">
                        {src.snippet}
                      </p>
                    </button>
                  </li>
                ))}
              </ul>
            )}
          </section>
        </div>
      </aside>

      {/* Delete Confirmation Modal */}
      {confirmDoc && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/50 p-4 backdrop-blur-sm"
          role="dialog"
          aria-modal="true"
          aria-label="Confirm document deletion"
          onClick={() => setConfirmDoc(null)}
        >
          <div
            className="w-full max-w-md rounded-2xl border border-slate-200 bg-white p-5 shadow-xl"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-start gap-3">
              <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-full bg-rose-100 text-rose-600">
                <AlertTriangle className="h-5 w-5" />
              </div>
              <div className="space-y-1">
                <h3 className="text-sm font-semibold text-slate-900">
                  Delete Document
                </h3>
                <p className="text-sm text-slate-600">
                  Remove {confirmDoc.file_name} and its {confirmDoc.chunk_count}{" "}
                  chunks? This cannot be undone.
                </p>
              </div>
            </div>
            <div className="mt-5 flex justify-end gap-2">
              <button
                type="button"
                onClick={() => setConfirmDoc(null)}
                className="rounded-lg border border-slate-200 bg-white px-3.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
              >
                Cancel
              </button>
              <button
                type="button"
                onClick={handleConfirmDelete}
                className="rounded-lg bg-rose-600 px-3.5 py-1.5 text-xs font-medium text-white hover:bg-rose-700"
              >
                Remove
              </button>
            </div>
          </div>
        </div>
      )}
    </>
  );
}
