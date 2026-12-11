import { act, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import App from "./App";

function createControllableStream() {
  let controller!: ReadableStreamDefaultController<Uint8Array>;
  const stream = new ReadableStream<Uint8Array>({
    start(c) {
      controller = c;
    },
  });
  const encoder = new TextEncoder();
  return {
    stream,
    pushEvent(event: string, data: unknown) {
      controller.enqueue(
        encoder.encode(`event: ${event}\ndata: ${JSON.stringify(data)}\n\n`)
      );
    },
    close() {
      controller.close();
    },
  };
}

describe("CampusGPT UI: New Chat, Stop generating, and Document Deletion", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("aborts in-flight stream on New Chat, resets backend memory, and ignores late tokens", async () => {
    const user = userEvent.setup();
    const controllable = createControllableStream();
    let abortedSignal: AbortSignal | undefined;
    const resetCalls: string[] = [];

    const fetchMock = vi.fn(
      async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        if (url.endsWith("/health")) {
          return new Response(
            JSON.stringify({
              status: "ok",
              app_name: "CampusGPT",
              environment: "test",
              version: "0.1.0",
              llm_provider: "mock",
              guardrails_enabled: true,
            }),
            { status: 200 }
          );
        }
        if (url.endsWith("/documents")) {
          return new Response(JSON.stringify([]), { status: 200 });
        }
        if (url.includes("/conversations/") && url.endsWith("/reset")) {
          resetCalls.push(url);
          return new Response(JSON.stringify({ status: "reset" }), {
            status: 200,
          });
        }
        if (url.endsWith("/ask/stream")) {
          abortedSignal = init?.signal as AbortSignal | undefined;
          return new Response(controllable.stream, {
            status: 200,
            headers: { "Content-Type": "text/event-stream" },
          });
        }
        return new Response("Not Found", { status: 404 });
      }
    );

    vi.stubGlobal("fetch", fetchMock);
    render(<App />);

    const input = screen.getByPlaceholderText(/Ask a question/i);
    await user.type(input, "What is Keerthana's CGPA?");
    await user.click(screen.getByRole("button", { name: /Ask/i }));

    // Stream is active: Stop generating button visible & user message shown
    await waitFor(() => {
      expect(
        screen.getByRole("button", { name: /Stop generating/i })
      ).toBeInTheDocument();
    });

    await act(async () => {
      controllable.pushEvent("token", { text: "Partial old token " });
    });
    expect(await screen.findByText(/Partial old token/i)).toBeInTheDocument();

    // Click New Chat while stream is still pending
    await user.click(screen.getByRole("button", { name: /New Chat/i }));

    expect(abortedSignal?.aborted).toBe(true);
    expect(resetCalls.length).toBe(1);
    expect(
      screen.getByText(/Ask anything about campus policies/i)
    ).toBeInTheDocument();
    expect(
      screen.queryByText(/Partial old token/i)
    ).not.toBeInTheDocument();

    // Even if a late SSE token arrives from the aborted stream, it must NOT render
    await act(async () => {
      try {
        controllable.pushEvent("token", { text: "STALE_LATE_TOKEN" });
      } catch {
        // stream already cancelled
      }
    });
    expect(screen.queryByText(/STALE_LATE_TOKEN/i)).not.toBeInTheDocument();
  });

  it("stops generation mid-stream when Stop generating is clicked", async () => {
    const user = userEvent.setup();
    const controllable = createControllableStream();
    let abortedSignal: AbortSignal | undefined;

    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        if (url.endsWith("/health")) {
          return new Response(
            JSON.stringify({
              status: "ok",
              app_name: "CampusGPT",
              environment: "test",
              version: "0.1.0",
              llm_provider: "mock",
              guardrails_enabled: true,
            }),
            { status: 200 }
          );
        }
        if (url.endsWith("/documents")) {
          return new Response(JSON.stringify([]), { status: 200 });
        }
        if (url.endsWith("/ask/stream")) {
          abortedSignal = init?.signal as AbortSignal | undefined;
          return new Response(controllable.stream, { status: 200 });
        }
        return new Response("Not Found", { status: 404 });
      })
    );

    render(<App />);
    await user.type(
      screen.getByPlaceholderText(/Ask a question/i),
      "Explain attendance"
    );
    await user.click(screen.getByRole("button", { name: /Ask/i }));

    const stopBtn = await screen.findByRole("button", {
      name: /Stop generating/i,
    });
    await user.click(stopBtn);

    expect(abortedSignal?.aborted).toBe(true);
    await waitFor(() => {
      expect(screen.getByRole("button", { name: /Ask/i })).toBeInTheDocument();
    });
  });

  it("deletes a document via confirmation dialog, clears filter, and shows toast", async () => {
    const user = userEvent.setup();
    let docs = [
      {
        id: "hash-resume",
        file_name: "resume (1) (1).pdf",
        chunk_count: 19,
        ingested_at: "2026-12-10 04:40:54",
      },
      {
        id: "hash-reg",
        file_name: "regulations.pdf",
        chunk_count: 100,
        ingested_at: "2026-12-10 05:37:13",
      },
    ];

    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        if (url.endsWith("/health")) {
          return new Response(
            JSON.stringify({
              status: "ok",
              app_name: "CampusGPT",
              environment: "test",
              version: "0.1.0",
              llm_provider: "mock",
              guardrails_enabled: true,
            }),
            { status: 200 }
          );
        }
        if (url.endsWith("/documents") && (!init || init.method !== "DELETE")) {
          return new Response(JSON.stringify(docs), { status: 200 });
        }
        if (
          url.endsWith("/documents/hash-resume") &&
          init?.method === "DELETE"
        ) {
          docs = docs.filter((d) => d.id !== "hash-resume");
          return new Response(
            JSON.stringify({
              status: "deleted",
              id: "hash-resume",
              file_name: "resume (1) (1).pdf",
              chunks_removed: 19,
            }),
            { status: 200 }
          );
        }
        return new Response("Not Found", { status: 404 });
      })
    );

    render(<App />);

    // Select the resume file in filter dropdown first
    const select = await screen.findByLabelText(/Filter by document/i);
    await user.selectOptions(select, "resume (1) (1).pdf");
    expect((select as HTMLSelectElement).value).toBe("resume (1) (1).pdf");

    // Click trash icon for resume (1) (1).pdf
    await user.click(
      screen.getByRole("button", { name: "Delete resume (1) (1).pdf" })
    );

    expect(
      screen.getByText(
        "Remove resume (1) (1).pdf and its 19 chunks? This cannot be undone."
      )
    ).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Remove" }));

    await waitFor(() => {
      expect(
        screen.getByText(/Removed resume \(1\) \(1\)\.pdf \(19 chunks\)\./i)
      ).toBeInTheDocument();
    });
    expect(
      screen.queryByRole("button", { name: "Delete resume (1) (1).pdf" })
    ).not.toBeInTheDocument();
    expect(
      (screen.getByLabelText(/Filter by document/i) as HTMLSelectElement).value
    ).toBe("");
  });

  it("shows friendly error with Retry button on stream error and displays provider/model after retry", async () => {
    const user = userEvent.setup();
    let askCount = 0;

    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.endsWith("/health")) {
          return new Response(
            JSON.stringify({
              status: "ok",
              app_name: "CampusGPT",
              environment: "test",
              version: "0.1.0",
              llm_provider: "gemini",
              guardrails_enabled: true,
            }),
            { status: 200 }
          );
        }
        if (url.endsWith("/documents")) {
          return new Response(JSON.stringify([]), { status: 200 });
        }
        if (url.endsWith("/ask/stream")) {
          askCount += 1;
          if (askCount === 1) {
            return new Response(
              JSON.stringify({ detail: "503 high demand raw error" }),
              { status: 503 }
            );
          }
          const encoder = new TextEncoder();
          const sse =
            `event: token\ndata: ${JSON.stringify({ text: "Minimum attendance is 75% [1]" })}\n\n` +
            `event: done\ndata: ${JSON.stringify({
              answer: "Minimum attendance is 75% [1]",
              citations: [],
              confidence: 0.9,
              abstained: false,
              provider: "groq",
              model: "llama-3.1-8b-instant",
              latency_ms: 42,
              stage_latencies: {
                rewrite_ms: 0,
                retrieve_ms: 10,
                rerank_ms: 12,
                generate_ms: 20,
                total_ms: 42,
              },
            })}\n\n`;
          return new Response(encoder.encode(sse), {
            status: 200,
            headers: { "Content-Type": "text/event-stream" },
          });
        }
        return new Response("Not Found", { status: 404 });
      })
    );

    render(<App />);
    await user.type(
      screen.getByPlaceholderText(/Ask a question/i),
      "What is minimum attendance?"
    );
    await user.click(screen.getByRole("button", { name: /Ask/i }));

    expect(
      await screen.findByText(
        "The AI service is busy. Please try again in a moment."
      )
    ).toBeInTheDocument();
    expect(screen.queryByText(/503 high demand/i)).not.toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: /Retry/i }));

    expect(
      await screen.findByText(/Minimum attendance is 75%/i)
    ).toBeInTheDocument();
    expect(
      screen.getByText(/groq · llama-3\.1-8b-instant/i)
    ).toBeInTheDocument();
  });

  it("renders LaTeX >= as Unicode ≥ while keeping inline citations clickable", async () => {
    const user = userEvent.setup();
    const controllable = createControllableStream();

    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.endsWith("/health")) {
          return new Response(
            JSON.stringify({
              status: "ok",
              app_name: "CampusGPT",
              environment: "test",
              version: "0.1.0",
              llm_provider: "gemini",
              guardrails_enabled: true,
            }),
            { status: 200 }
          );
        }
        if (url.endsWith("/documents")) {
          return new Response(JSON.stringify([]), { status: 200 });
        }
        if (url.endsWith("/ask/stream")) {
          return new Response(controllable.stream, {
            status: 200,
            headers: { "Content-Type": "text/event-stream" },
          });
        }
        return new Response("Not Found", { status: 404 });
      })
    );

    render(<App />);
    await user.type(
      screen.getByPlaceholderText(/Ask a question/i),
      "Does that apply to lateral-entry students?"
    );
    await user.click(screen.getByRole("button", { name: /Ask/i }));

    const citationObj = {
      index: 1,
      chunk_id: "r22__p40__c465",
      file: "VNR-R22.pdf",
      page: 40,
      section_title: "33.1 Award of B.Tech. Degree:",
      snippet: "Registered for 120 credits with CGPA ≥ 5.0 from II year to IV year.",
      score: 0.9889,
    };

    await act(async () => {
      controllable.pushEvent("meta", {
        rewritten_query:
          "Does the 160-credit graduation requirement apply to lateral-entry students?",
        candidates: [citationObj],
        confidence: 0.9889,
      });
      controllable.pushEvent("token", {
        text: "Lateral-entry students need 120 credits with CGPA $\\ge",
      });
      controllable.pushEvent("token", {
        text: "$ 5.0 [1], compared with 160 credits for regular entry.",
      });
      controllable.pushEvent("done", {
        answer:
          "Lateral-entry students need 120 credits with CGPA ≥ 5.0 [1], compared with 160 credits for regular entry.",
        citations: [citationObj],
        confidence: 0.9889,
        abstained: false,
        provider: "gemini",
        model: "gemini-flash-lite-latest",
        latency_ms: 120,
        stage_latencies: {
          rewrite_ms: 15,
          retrieve_ms: 30,
          rerank_ms: 25,
          generate_ms: 50,
          total_ms: 120,
        },
      });
      controllable.close();
    });

    expect(
      await screen.findByText(
        /Lateral-entry students need 120 credits with CGPA ≥ 5\.0/i
      )
    ).toBeInTheDocument();
    expect(screen.queryByText(/\\ge/i)).not.toBeInTheDocument();

    const citationButtons = await screen.findAllByRole("button", {
      name: /\[1\]/i,
    });
    await user.click(citationButtons[0]);

    const dialog = await screen.findByRole("dialog", {
      name: /Source citation details/i,
    });
    expect(dialog).toBeInTheDocument();
    expect(dialog).toHaveTextContent("Page 40");
  });

  it("renders demo banner and hides upload panel and delete buttons when demo_mode is true", async () => {
    const user = userEvent.setup();
    const resetCalls: string[] = [];

    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.endsWith("/health")) {
          return new Response(
            JSON.stringify({
              status: "ok",
              ready: true,
              app_name: "CampusGPT",
              environment: "production",
              version: "0.1.0",
              llm_provider: "gemini",
              guardrails_enabled: true,
              demo_mode: true,
              max_query_length: 500,
              rate_limit_per_minute: 20,
            }),
            { status: 200 }
          );
        }
        if (url.endsWith("/documents")) {
          return new Response(
            JSON.stringify([
              {
                id: "hash-r22",
                file_name: "VNR-R22.pdf",
                chunk_count: 372,
                ingested_at: "2026-12-10 18:22:27",
              },
            ]),
            { status: 200 }
          );
        }
        if (url.includes("/conversations/") && url.endsWith("/reset")) {
          resetCalls.push(url);
          return new Response(JSON.stringify({ status: "reset" }), {
            status: 200,
          });
        }
        return new Response("Not Found", { status: 404 });
      })
    );

    render(<App />);

    const banner = await screen.findByTestId("demo-banner");
    expect(banner).toHaveTextContent(/Demo Mode/i);
    expect(banner).toHaveTextContent(/20 req\/min/i);
    expect(banner).toHaveTextContent(/500 chars/i);

    await screen.findByText("VNR-R22.pdf");
    expect(screen.queryByText(/Ingest Documents/i)).not.toBeInTheDocument();
    expect(
      screen.queryByRole("button", { name: /Upload PDF, DOCX, or TXT/i })
    ).not.toBeInTheDocument();
    expect(
      screen.queryByRole("button", { name: /Delete VNR-R22\.pdf/i })
    ).not.toBeInTheDocument();

    const input = screen.getByPlaceholderText(/Ask a question/i);
    expect(input).toHaveAttribute("maxLength", "500");

    await user.click(screen.getByRole("button", { name: /New Chat/i }));
    expect(resetCalls.length).toBe(0);
  });
});
