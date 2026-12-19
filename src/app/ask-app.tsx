"use client";

import { useRef, useState, type FormEvent } from "react";
import type {
  AnswerEvent,
  DoneEvent,
  ErrorEvent,
  PublicSource,
  RefusalEvent,
  SourcesEvent,
  StatusEvent,
} from "../lib/api/events";
import { MAX_QUESTION_CHARS, MIN_QUESTION_CHARS } from "../lib/api/limits";
import { readSse } from "../lib/sse";
import { AnswerView } from "./answer-view";

type Result =
  | { kind: "answer"; event: AnswerEvent }
  | { kind: "refusal"; event: RefusalEvent }
  | { kind: "error"; event: ErrorEvent };

const PHASE_TEXT: Record<StatusEvent["phase"], string> = {
  retrieving: "Searching the docs…",
  generating: "Sending the passages to the model…",
  thinking: "The model is thinking…",
  writing: "The model is writing. The answer appears once its citations are checked.",
  validating: "Checking citations…",
};

const REFUSAL_EXPLANATION: Record<RefusalEvent["reason"], string> = {
  insufficient_evidence: "The model found no support for an answer in the retrieved passages.",
  validation_failed:
    "An answer was generated but withheld, because its citations failed the check (a sentence without a citation, or a source id that wasn't retrieved).",
  no_sources: "Search found no passages for this question.",
  model_declined: "The model's safety filter declined this question.",
};

export function AskApp() {
  const [question, setQuestion] = useState("");
  const [busy, setBusy] = useState(false);
  const [phase, setPhase] = useState<StatusEvent["phase"] | null>(null);
  const [sources, setSources] = useState<PublicSource[]>([]);
  const [result, setResult] = useState<Result | null>(null);
  const [done, setDone] = useState<DoneEvent | null>(null);
  const [selected, setSelected] = useState<string | null>(null);
  const controllerRef = useRef<AbortController | null>(null);

  const trimmed = question.trim();
  const canAsk =
    !busy && trimmed.length >= MIN_QUESTION_CHARS && trimmed.length <= MAX_QUESTION_CHARS;

  async function ask(event: FormEvent) {
    event.preventDefault();
    if (!canAsk) return; // also blocks a second submit while one is running
    const controller = new AbortController();
    controllerRef.current = controller;
    setBusy(true);
    setPhase(null);
    setSources([]);
    setResult(null);
    setDone(null);
    setSelected(null);
    try {
      const response = await fetch("/api/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: trimmed }),
        signal: controller.signal,
      });
      if (!response.ok || !response.body) {
        const body = (await response.json().catch(() => null)) as ErrorEvent | null;
        setResult({
          kind: "error",
          event: {
            code: body?.code ?? "internal_error",
            message: body?.message ?? `Request failed (HTTP ${response.status})`,
          } as ErrorEvent,
        });
        return;
      }
      for await (const message of readSse(response.body)) {
        if (message.event === "status") setPhase((message.data as StatusEvent).phase);
        else if (message.event === "sources") setSources((message.data as SourcesEvent).sources);
        else if (message.event === "answer")
          setResult({ kind: "answer", event: message.data as AnswerEvent });
        else if (message.event === "refusal")
          setResult({ kind: "refusal", event: message.data as RefusalEvent });
        else if (message.event === "done") setDone(message.data as DoneEvent);
        else if (message.event === "error")
          setResult({ kind: "error", event: message.data as ErrorEvent });
      }
    } catch {
      setResult({
        kind: "error",
        event: controller.signal.aborted
          ? { code: "cancelled", message: "You cancelled the request." }
          : { code: "internal_error", message: "The connection to the server failed." },
      });
    } finally {
      setBusy(false);
      setPhase(null);
      controllerRef.current = null;
    }
  }

  const citedIds = result?.kind === "answer" ? result.event.citedIds : [];
  const selectedSource = sources.find((s) => s.id === selected) ?? null;

  return (
    <div className="page">
      <header>
        <h1>PostgreSQL 18 Docs Q&amp;A</h1>
        <p className="subtitle">
          Answers come only from the PostgreSQL 18 documentation, with a citation on every sentence.
          If the docs don&apos;t cover it, the app says so.
        </p>
      </header>

      <form onSubmit={ask} className="ask-form">
        <label htmlFor="question">Your question</label>
        <textarea
          id="question"
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          maxLength={MAX_QUESTION_CHARS}
          rows={3}
          placeholder="How do I build an index without blocking writes?"
          disabled={busy}
          onKeyDown={(e) => {
            if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) void ask(e);
          }}
        />
        <div className="form-row">
          <span className="counter">
            {trimmed.length}/{MAX_QUESTION_CHARS}
          </span>
          {busy && (
            <button
              type="button"
              className="secondary"
              onClick={() => controllerRef.current?.abort()}
            >
              Cancel
            </button>
          )}
          <button type="submit" disabled={!canAsk}>
            {busy ? "Working…" : "Ask"}
          </button>
        </div>
      </form>

      {busy && phase && (
        <p className="status" role="status" aria-live="polite">
          {PHASE_TEXT[phase]}
        </p>
      )}

      <div className="layout">
        <main>
          {result?.kind === "answer" && (
            <section className="card answer">
              <h2>Answer</h2>
              <AnswerView
                text={result.event.text}
                sourceIds={sources.map((s) => s.id)}
                onCite={setSelected}
              />
              <p className="note">
                Each citation points at a retrieved passage. A valid citation shows where a claim
                came from; it doesn&apos;t prove the passage fully supports it.
              </p>
            </section>
          )}
          {result?.kind === "refusal" && (
            <section className="card refusal">
              <h2>No answer</h2>
              <p className="refusal-text">{result.event.text}</p>
              <p className="note">{REFUSAL_EXPLANATION[result.event.reason]}</p>
            </section>
          )}
          {result?.kind === "error" && (
            <section className="card error" role="alert">
              <h2>Something went wrong</h2>
              <p>{result.event.message}</p>
              <p className="note">Error code: {result.event.code}</p>
            </section>
          )}

          {sources.length > 0 && (
            <section className="card">
              <h2>Retrieved passages</h2>
              <ol className="sources">
                {sources.map((s) => (
                  <li key={s.id}>
                    <button
                      type="button"
                      className={`source-link${citedIds.includes(s.id) ? " cited" : ""}${selected === s.id ? " selected" : ""}`}
                      onClick={() => setSelected(s.id)}
                    >
                      <span className="source-id">{s.id}</span> {s.headingPath.join(" › ")}
                    </button>
                  </li>
                ))}
              </ol>
            </section>
          )}

          {done && (
            <details className="card metrics">
              <summary>Request details</summary>
              <dl>
                <dt>Total time</dt>
                <dd>{Math.round(done.timingsMs.total)} ms</dd>
                <dt>Retrieval</dt>
                <dd>
                  {Math.round(done.timingsMs.retrieval)} ms (query embedding{" "}
                  {Math.round(done.timingsMs.embedQuery)} ms, vector{" "}
                  {Math.round(done.timingsMs.vectorSearch)} ms, full-text{" "}
                  {Math.round(done.timingsMs.fullTextSearch)} ms)
                </dd>
                <dt>Generation</dt>
                <dd>{Math.round(done.timingsMs.generation)} ms</dd>
                <dt>Citation check</dt>
                <dd>
                  {Math.round(done.timingsMs.validation)} ms
                  {done.format?.problems.length
                    ? ` · format check failed (${[...new Set(done.format.problems)].join(", ")})`
                    : done.check &&
                      ` · ${done.check.ok ? "passed" : `failed (${done.check.failures.join(", ")})`}, ${done.check.citationCount} citations`}
                </dd>
                <dt>Answer tokens</dt>
                <dd>
                  {done.usage.inputTokens.toLocaleString()} in ·{" "}
                  {done.usage.outputTokens.toLocaleString()} out (thinking included)
                </dd>
                <dt>Answer calls</dt>
                <dd>
                  {done.calls.answerAttempts} made
                  {done.calls.failedAnswerAttempts > 0 &&
                    `, ${done.calls.failedAnswerAttempts} failed and retried`}
                </dd>
                <dt>Cost (list price)</dt>
                <dd>
                  Answer ${done.costUsd.answer.toFixed(4)} · query embedding $
                  {done.costUsd.queryEmbedding.toFixed(6)} · counted for this request $
                  {done.costUsd.requestCounted.toFixed(4)} (includes failed attempts at their full
                  reservation). Billed amounts aren&apos;t known to the app.
                </dd>
                <dt>Model</dt>
                <dd>
                  {done.model.servedBy ?? done.model.requested}
                  {done.model.fallbackUsed && " (refusal fallback ran)"}
                </dd>
              </dl>
            </details>
          )}
        </main>

        <aside className="card panel" aria-live="polite">
          {selectedSource ? (
            <>
              <h2>
                {selectedSource.id} · {selectedSource.title}
              </h2>
              <p className="heading-path">{selectedSource.headingPath.join(" › ")}</p>
              <a href={selectedSource.url} target="_blank" rel="noopener noreferrer">
                Open this section in the PostgreSQL docs ↗
              </a>
              <pre className="passage">{selectedSource.content}</pre>
            </>
          ) : (
            <p className="note">
              Select a citation or a passage to see the exact text the answer used.
            </p>
          )}
        </aside>
      </div>
    </div>
  );
}
