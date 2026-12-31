import { useState } from "react";
import {
  Check,
  CloudUpload,
  Download,
  FileSpreadsheet,
  PenLine,
  RotateCcw,
  SkipForward,
  Trash2,
  Undo2,
} from "lucide-react";
import {
  download,
  errorText,
  importCSV,
  json,
  post,
  request,
  sessionHeaders,
  UIError,
} from "./api";
import type { Imported, Model, Operation, State } from "./api";
import { duration, modelName, opposite, pct, pick, readable } from "./config";
import { Controls } from "./Controls";

type Queue = Imported & { messages: string[] };

export function Batch({ models }: { models: Model[] }) {
  const [settings, setSettings] = useState(() => pick(models, "sms"));
  const [queue, setQueue] = useState<Queue>();
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [consent, setConsent] = useState(false);
  const [key, setKey] = useState("");
  const [status, setStatus] = useState("");
  const state = queue?.state;
  const row = state?.rows.find((r) => r.row_id === state.pending[0]);
  const p = row?.prediction;
  const reviewed = state ? state.rows.length - state.pending.length : 0;
  const headers = sessionHeaders(queue?.session ?? "");
  async function perform(fn: () => Promise<void>) {
    setBusy(true);
    setError("");
    setStatus("");
    try {
      await fn();
    } catch (e) {
      setError(errorText(e));
    } finally {
      setBusy(false);
    }
  }
  function apply(op: Operation) {
    if (!queue) return;
    void perform(async () => {
      const next = await post<State>("/review/action", op, headers);
      setQueue({ ...queue, state: next });
      setConsent(false);
    });
  }
  async function clear() {
    try {
      await request("/review", { method: "DELETE", headers });
    } catch (e) {
      if (!(e instanceof UIError && e.code === "session_expired")) throw e;
    } finally {
      setQueue(undefined);
      setConsent(false);
    }
  }
  async function save() {
    const value = crypto.randomUUID().replaceAll("-", "");
    setKey(value);
    const result = await post<{ saved: number }>(
      "/review/save",
      { consent },
      { "X-Review-Key": value, ...headers },
    ).catch((e: unknown) => {
      if (e instanceof UIError && e.code) setKey("");
      throw e;
    });
    setConsent(false);
    setStatus("Saved " + result.saved + " decisions. Keep your deletion key.");
  }
  async function erase() {
    const response = await json<{ deleted: number }>("/review/saved", {
      method: "DELETE",
      headers: { "X-Review-Key": key },
    });
    setStatus(
      response.deleted
        ? "Deleted " + response.deleted + " decisions."
        : "No decisions found for this key.",
    );
    setKey("");
  }

  return (
    <>
      <div className="intro">
        <h1>Batch review</h1>
        <p>
          Score a CSV file and check uncertain cases first. Decisions stay in
          this session by default.
        </p>
      </div>
      {!queue && (
        <>
          <Controls
            models={models}
            value={settings}
            change={setSettings}
            disabled={busy}
          />
          <section className="card upload">
            <CloudUpload size={44} />
            <h2>Import messages</h2>
            <p>
              UTF-8 CSV with a <code>text</code> column and optional{" "}
              <code>id</code>. Up to 1 MiB, 1,000 records and 16,384 characters
              per message.
            </p>
            <label className="file primary">
              Choose CSV
              <input
                type="file"
                accept=".csv,text/csv"
                aria-label="Choose CSV"
                disabled={busy || !settings.model}
                onChange={(e) => {
                  const file = e.target.files?.[0];
                  e.target.value = "";
                  if (file)
                    void perform(async () =>
                      setQueue(await importCSV(settings, file)),
                    );
                }}
              />
            </label>
            <p>
              Each record gets a random key. Exports omit the original text and
              ID.
            </p>
          </section>
        </>
      )}
      {busy && <p role="status">Processing locally…</p>}
      {error && <p role="alert">{error}</p>}
      {queue && state && (
        <fieldset className="card panel queue" disabled={busy}>
          <div className="line">
            <h2>
              <FileSpreadsheet />
              Review queue
            </h2>
            <button className="ghost quiet" onClick={() => perform(clear)}>
              <Trash2 />
              Clear session
            </button>
          </div>
          <p>
            {modelName(settings.model)} · {settings.device.toUpperCase()} ·{" "}
            {duration(queue.elapsed_ms)} for {state.rows.length} records
          </p>
          <progress
            max={state.rows.length}
            value={reviewed}
            aria-label="Reviewed records"
          />
          <strong role="status">
            {reviewed} of {state.rows.length} reviewed
          </strong>
          {row && p ? (
            <div className="record">
              <div className="line">
                <strong>Record {row.row_number}</strong>
                <span>
                  {pct(p.score)} · {readable(p.label)} · {p.decision}
                </span>
              </div>
              <blockquote>{queue.messages[row.row_number - 1]}</blockquote>
              <div className="inline">
                <button
                  className="primary"
                  onClick={() =>
                    apply({ action: "accept", row_id: row.row_id })
                  }
                >
                  <Check />
                  Accept {readable(p.label)}
                </button>
                <button
                  onClick={() =>
                    apply({
                      action: "correct",
                      row_id: row.row_id,
                      label: opposite[p.label],
                    })
                  }
                >
                  <PenLine />
                  Correct to {readable(opposite[p.label])}
                </button>
                <button
                  onClick={() => apply({ action: "skip", row_id: row.row_id })}
                >
                  <SkipForward />
                  Skip
                </button>
              </div>
            </div>
          ) : (
            <p>
              Review complete. Export both files to match decisions by row_id.
            </p>
          )}
          <div className="line">
            <div className="inline">
              <button
                onClick={() => apply({ action: "undo" })}
                disabled={!state.can_undo}
              >
                <Undo2 />
                Undo
              </button>
              <button
                onClick={() => apply({ action: "reset" })}
                disabled={!state.can_undo}
              >
                <RotateCcw />
                Reset
              </button>
            </div>
            <div className="inline">
              {(["scores.csv", "decisions.csv"] as const).map((name) => (
                <button
                  key={name}
                  onClick={() => perform(() => download(queue.session, name))}
                >
                  <Download />
                  {name}
                </button>
              ))}
            </div>
          </div>
          <details>
            <summary>Review history</summary>
            {state.rows
              .filter((r) => r.action)
              .map((r) => (
                <p key={r.row_id}>
                  Record {r.row_number} · {r.action} ·{" "}
                  {readable(r.reviewed_label ?? "unlabeled")}
                </p>
              ))}
          </details>
        </fieldset>
      )}
      <details className="card storage">
        <summary>Optional PostgreSQL storage</summary>
        <p>
          Saved decisions survive session cleanup. They include model and policy
          versions, task, language, review action and label. They never trigger
          retraining.
        </p>
        {queue && (
          <div className="line">
            <label className="check">
              <input
                type="checkbox"
                checked={consent}
                disabled={!reviewed || busy}
                onChange={(e) => setConsent(e.target.checked)}
              />
              I agree to save the reviewed decisions locally.
            </label>
            <button
              disabled={busy || !consent || !reviewed || !!key}
              onClick={() => perform(save)}
            >
              Save snapshot
            </button>
          </div>
        )}
        <p>
          Keep this key privately to delete a snapshot after closing this tab.
          The browser does not store it.
        </p>
        <div className="inline">
          <input
            aria-label="Deletion key"
            placeholder="Deletion key"
            value={key}
            onChange={(e) => setKey(e.target.value)}
            autoComplete="off"
            spellCheck={false}
            disabled={busy}
          />
          <button
            disabled={busy || !/^[a-f0-9]{32}$/.test(key)}
            onClick={() => perform(erase)}
          >
            Delete snapshot
          </button>
        </div>
        {status && <p role="status">{status}</p>}
      </details>
    </>
  );
}
