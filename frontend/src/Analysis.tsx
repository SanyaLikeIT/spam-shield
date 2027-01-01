import { useEffect, useState } from "react";
import {
  ArrowRight,
  ChartNoAxesColumn,
  CheckCircle2,
  ChevronRight,
  Clock3,
  Columns2,
  FlaskConical,
  Info,
  LoaderCircle,
  MessageSquareText,
  ShieldAlert,
  ShieldCheck,
  Trash2,
  X,
} from "lucide-react";
import { analyze, choice, errorText, messageValid, post, UIError } from "./api";
import type {
  Choice,
  Explanation,
  Method,
  Model,
  Prediction,
  Result,
  Settings,
} from "./api";
import {
  duration,
  exceededOnTest,
  methods,
  modelName,
  pct,
  pick,
  readable,
  sample,
} from "./config";
import { Controls } from "./Controls";

function Score({ p }: { p: Prediction }) {
  const Icon =
    p.decision === "pass"
      ? ShieldCheck
      : p.decision === "flag"
        ? ShieldAlert
        : Info;
  const label = p.task === "toxicity" ? "Toxicity score" : "Spam score";
  const angle = Math.PI * (1 - p.score);
  return (
    <div className={"summary " + p.decision}>
      <div className="gauge">
        <svg viewBox="0 0 220 132" aria-hidden="true">
          <path
            d="M16 108 A94 94 0 0 1 204 108"
            fill="none"
            stroke="#e8eef2"
            strokeWidth="13"
            strokeLinecap="round"
          />
          <path
            d="M16 108 A94 94 0 0 1 204 108"
            fill="none"
            stroke="currentColor"
            strokeWidth="13"
            strokeLinecap="round"
            pathLength="100"
            strokeDasharray={p.score * 100 + " 100"}
          />
          <circle
            cx={110 + 94 * Math.cos(angle)}
            cy={108 - 94 * Math.sin(angle)}
            r="5"
            fill="white"
            stroke="currentColor"
            strokeWidth="3"
          />
          <text x="16" y="130">
            0
          </text>
          <text x="204" y="130">
            100
          </text>
        </svg>
        <strong data-testid="score">{pct(p.score)}</strong>
        <span>{label}</span>
      </div>
      <div className="classification">
        <span>Decision</span>
        <strong className="badge">
          <Icon size={17} />
          {p.decision}
        </strong>
        <span>Predicted label</span>
        <strong>{readable(p.label)}</strong>
      </div>
    </div>
  );
}
function Contributions({ data, text }: { data: Explanation; text: string }) {
  const { effects, positions, spans } = data.attribution;
  const points = Array.from(text);
  const items = effects.map((effect, i) => {
    const span = spans?.[i];
    if (typeof effect !== "number")
      return {
        label: effect.block + " #" + effect.column,
        value: effect.value,
      };
    return {
      label: span ? points.slice(...span).join("") : "Token " + positions?.[i],
      value: effect,
    };
  });
  const scale = Math.max(0.000001, ...items.map((x) => Math.abs(x.value)));
  return (
    <>
      <p>
        {methods[data.method]} · {duration(data.elapsed_ms)} ·{" "}
        {data.method === "linear"
          ? "Signed feature contributions to the margin."
          : "Positive values raise the score. Effects are local to this message."}
      </p>
      {items.length === 0 && <p>No contributing features were found.</p>}
      {items.map(({ label, value }, i) => (
        <div className="effect" key={i}>
          <span>{label}</span>
          <div>
            <i
              style={{
                width: (Math.abs(value) / scale) * 49 + "%",
                [value < 0 ? "right" : "left"]: "50%",
                background: value < 0 ? "var(--accent)" : "var(--red)",
              }}
            />
          </div>
          <code>
            {value >= 0 ? "+" : ""}
            {value.toFixed(4)}
          </code>
        </div>
      ))}
    </>
  );
}

function PredictionDetails({ p, text }: { p: Prediction; text: string }) {
  const [detail, setDetail] = useState<Explanation>();
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  async function explain(method: Method) {
    setLoading(true);
    setError("");
    setDetail(undefined);
    try {
      const data = await post<Explanation>("/explain", {
        ...choice(p),
        message: { language: p.language, text },
        method,
      });
      if (
        p.version !== data.prediction.version ||
        p.policy_version !== data.prediction.policy_version
      )
        throw new UIError("The model version changed. Analyze again.");
      setDetail(data);
    } catch (e) {
      setError(errorText(e));
    } finally {
      setLoading(false);
    }
  }
  return (
    <>
      <Score p={p} />
      <div className="version">
        <span>
          Model <code title={p.version}>{p.version.slice(0, 8)}</code>
        </span>
        <span>
          Policy{" "}
          <code title={p.policy_version}>{p.policy_version.slice(0, 8)}</code>
        </span>
      </div>
      {(p.research_only || exceededOnTest(p.model, p.device)) && (
        <p className="notice">Research only. Conversion limits exceeded.</p>
      )}
      <div className="details">
        <div className="line">
          <strong>Explain result</strong>
          <div className="inline">
            {p.explanations.map((method) => (
              <button
                type="button"
                className="mini"
                key={method}
                onClick={() => explain(method)}
                disabled={loading}
                aria-pressed={detail?.method === method}
              >
                {methods[method]}
              </button>
            ))}
          </div>
        </div>
        {!p.explanations.length && (
          <p>Explanations are unavailable for this model.</p>
        )}
        {loading && <p role="status">Calculating contributions…</p>}
        {error && <p role="alert">{error}</p>}
        {detail && <Contributions data={detail} text={text} />}
      </div>
    </>
  );
}

export function Analysis({ models }: { models: Model[] }) {
  const [settings, setSettings] = useState(() => pick(models, "sms"));
  const [text, setText] = useState(() => sample("sms", "en"));
  const [extra, setExtra] = useState<Choice[]>([]);
  const [compare, setCompare] = useState(false);
  const [result, setResult] = useState<Result>();
  const [index, setIndex] = useState(0);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(Boolean(settings.model));
  const { task, language } = settings;
  const example = sample(task, language);
  const prediction = result?.predictions[index];
  const valid = messageValid(text);
  const options = models
    .filter(
      (m) =>
        m.task === task &&
        m.languages.includes(language) &&
        m.name !== settings.model,
    )
    .flatMap((m) =>
      m.available_devices.map((device) => ({ task, model: m.name, device })),
    );
  function reset() {
    setResult(undefined);
    setIndex(0);
    setError("");
  }
  function change(next: Settings) {
    reset();
    if (text === example) setText(sample(next.task, next.language));
    setSettings(next);
    setExtra([]);
    setCompare(false);
  }
  function edit(value: string) {
    reset();
    setText(value);
  }
  async function run() {
    reset();
    setBusy(true);
    try {
      setResult(await analyze(settings, text, extra));
    } catch (e) {
      setError(errorText(e));
    } finally {
      setBusy(false);
    }
  }
  useEffect(() => {
    // Only the built-in synthetic example runs on mount.
    const initial = pick(models, "sms");
    if (!initial.model) return;
    let current = true;
    analyze(initial, sample("sms", "en"), [])
      .then((value) => {
        if (current) setResult(value);
      })
      .catch((e) => {
        if (current) setError(errorText(e));
      })
      .finally(() => {
        if (current) setBusy(false);
      });
    return () => {
      current = false;
    };
  }, [models]);

  return (
    <>
      <div className="intro">
        <h1>Message analysis</h1>
        <p>
          Check one message for spam or toxicity and inspect the model’s
          decision.
        </p>
      </div>
      <Controls
        models={models}
        value={settings}
        change={change}
        disabled={busy}
      />
      <div className="panels">
        <form
          className="card panel input"
          onSubmit={(e) => {
            e.preventDefault();
            void run();
          }}
        >
          <div className="line">
            <h2>
              <MessageSquareText />
              Message
            </h2>
            <button
              type="button"
              className="ghost"
              disabled={busy}
              onClick={() => edit(example)}
            >
              <FlaskConical />
              Synthetic example
            </button>
          </div>
          <div className="editor">
            <textarea
              aria-label="Message"
              value={text}
              onChange={(e) => edit(e.target.value)}
              placeholder="Type or paste a message…"
              disabled={busy}
              aria-invalid={Boolean(text) && !valid}
              spellCheck={false}
              autoComplete="off"
            />
            <div className="line">
              <span className="hint">
                {Array.from(text).length.toLocaleString("en-US")} / 16,384
                characters
              </span>
              <button
                type="button"
                className="ghost quiet"
                disabled={busy || !text}
                onClick={() => edit("")}
              >
                <Trash2 />
                Clear
              </button>
            </div>
          </div>
          {text && !valid && (
            <p role="alert">
              Use 1 to 16,384 characters with visible text and no null bytes.
            </p>
          )}
          {compare && (
            <div className="comparison">
              <strong>Compare up to 8 models</strong>
              <select
                aria-label="Add comparison model"
                disabled={busy || extra.length >= 7}
                value=""
                onChange={(e) => {
                  const item = options[Number(e.target.value)];
                  if (item) {
                    setExtra([...extra, item]);
                    reset();
                  }
                }}
              >
                <option value="" disabled>
                  Choose another model
                </option>
                {options.map((m, i) => (
                  <option
                    value={i}
                    key={i}
                    disabled={extra.some((x) => x.model === m.model)}
                  >
                    {modelName(m.model)} · {m.device.toUpperCase()}
                  </option>
                ))}
              </select>
              <div className="inline">
                {extra.map((m) => (
                  <button
                    type="button"
                    key={m.model}
                    className="mini"
                    disabled={busy}
                    onClick={() => {
                      setExtra(extra.filter((x) => x !== m));
                      reset();
                    }}
                  >
                    {modelName(m.model)} · {m.device.toUpperCase()}
                    <X />
                  </button>
                ))}
              </div>
            </div>
          )}
          <div className="actions">
            <button
              type="button"
              aria-pressed={compare}
              disabled={busy || !options.length}
              onClick={() => {
                reset();
                setCompare(!compare);
                setExtra([]);
              }}
            >
              <Columns2 />
              {compare ? "Single model" : "Compare models"}
            </button>
            <button
              className="primary"
              disabled={
                !valid || !settings.model || busy || (compare && !extra.length)
              }
            >
              {busy
                ? "Analyzing…"
                : compare
                  ? "Run comparison"
                  : "Analyze message"}
              {busy ? <LoaderCircle className="spin" /> : <ArrowRight />}
            </button>
          </div>
          {error && <p role="alert">{error}</p>}
        </form>
        <section
          className="card panel output"
          aria-label="Results"
          aria-live="polite"
        >
          <div className="line">
            <h2>
              <ChartNoAxesColumn />
              {extra.length ? "Comparison" : "Prediction"}
            </h2>
            {result && (
              <span className="timer">
                <Clock3 />
                {duration(result.elapsed_ms)}
              </span>
            )}
          </div>
          {busy ? (
            <div className="empty" role="status">
              <LoaderCircle className="spin" />
              Running local inference…
            </div>
          ) : !prediction ? (
            <div className="empty">
              <CheckCircle2 />
              Run analysis to see the result.
            </div>
          ) : (
            <>
              {result && result.predictions.length > 1 && (
                <div className="ranking">
                  {result.predictions.map((p, i) => (
                    <button
                      type="button"
                      key={i}
                      aria-pressed={i === index}
                      onClick={() => setIndex(i)}
                    >
                      <span>
                        {modelName(p.model)} · {p.device.toUpperCase()}
                        {p.research_only || exceededOnTest(p.model, p.device)
                          ? " · Research"
                          : ""}
                      </span>
                      <span>
                        {pct(p.score)} · {p.decision}
                      </span>
                      <ChevronRight />
                    </button>
                  ))}
                </div>
              )}
              <PredictionDetails
                p={prediction}
                key={prediction.version}
                text={text}
              />
            </>
          )}
        </section>
      </div>
      <div className="note">
        <Info />
        <span>
          The label uses a 50% cutoff. The decision uses the model’s calibrated
          policy and may send a message for review.
        </span>
      </div>
    </>
  );
}
