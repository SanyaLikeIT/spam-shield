import { useEffect, useState } from "react";
import { BarChart3, BookOpen, ChartSpline, Info } from "lucide-react";
import type { Language, Task } from "./api";
import { languages, modelName, pct, tasks } from "./config";
import { Select } from "./Controls";
import { Plot } from "./Plot";
import type { Band, Comparison, Experiment, Slice } from "./metrics";
import {
  comparisons,
  include,
  matrix,
  macroF1,
  thresholdFor,
  variant,
  verified,
} from "./metrics";
import expected from "./development.sha256?raw";
import testDigest from "./test.sha256?raw";
import "./analytics.css";

const number = (n: number | null) => (n === null ? "—" : n.toFixed(4));
const percent = (n: number | null) => (n === null ? "—" : pct(n));
const range = (band: Band) => band.ci95?.map(number).join(" – ") ?? "Undefined";
const title = (r: Slice) => modelName(r.model) + " · " + r.device.toUpperCase();
const count = (n: number) => n.toLocaleString("en-US");
function Explorer({
  r,
  partition,
}: {
  r: Slice;
  partition: Experiment["partition"];
}) {
  const [cut, setCut] = useState(50);
  const threshold = thresholdFor(partition, cut);
  const current = matrix(r, threshold);
  const points = r.tp.flatMap((_, i) => {
    const { recall, precision } = matrix(r, i);
    return recall === null || precision === null
      ? []
      : [
          {
            x: recall,
            y: precision,
            label:
              i +
              "% cutoff · precision " +
              pct(precision) +
              " · recall " +
              pct(recall),
            i,
          },
        ];
  });
  const bins = r.bins.flatMap((b) =>
    b.observed === null || b.predicted === null
      ? []
      : [
          {
            x: b.predicted,
            y: b.observed,
            label:
              "n = " +
              b.n +
              " · predicted " +
              pct(b.predicted) +
              " · observed " +
              pct(b.observed),
          },
        ],
  );
  return (
    <>
      <div className="kpis card">
        <div>
          <span>Observations</span>
          <strong>{count(r.n)}</strong>
          <small>
            {count(r.groups)} groups · {pct(r.positive / r.n)} positive
          </small>
        </div>
        <div>
          <span>Average precision</span>
          <strong data-testid="ap">{number(r.ap)}</strong>
          <small>95% CI {range(r.ap_interval)}</small>
        </div>
        <div>
          <span>Brier score</span>
          <strong>{number(r.brier)}</strong>
          <small>95% CI {range(r.brier_interval)}</small>
        </div>
        <div>
          <span>Calibration error</span>
          <strong>{pct(r.ece)}</strong>
          <small>{r.calibration} · 10 equal-width bins</small>
        </div>
      </div>
      {partition === "test" && r.policy && (
        <section className="panel card">
          <h2>Frozen policy</h2>
          <div className="line">
            <span>
              Flags{" "}
              <strong>
                {r.policy.flags === null ? "Disabled" : count(r.policy.flags)}
              </strong>
            </span>
            <span>
              Flag precision <strong>{percent(r.policy.flag_precision)}</strong>
            </span>
            <span>
              For review <strong>{count(r.policy.review)}</strong>
            </span>
            <span>
              Combined recall{" "}
              <strong>{percent(r.policy.combined_recall)}</strong>
            </span>
            <span>
              Missed positives <strong>{count(r.policy.combined_fn)}</strong>
            </span>
          </div>
          <p>
            Combined recall includes cases sent for human review. The matrix
            below uses the separate 50% label cutoff.
          </p>
        </section>
      )}
      <div className="figures">
        <section className="panel card">
          <h2>Precision–recall explorer</h2>
          <Plot
            series={[{ name: "PR", points }]}
            active={points.find((p) => p.i === threshold)}
            xLabel="Recall"
            yLabel="Precision"
          />
          <div className="line">
            <span>
              Precision <b>{percent(current.precision)}</b>
            </span>
            <span>
              Recall <b>{percent(current.recall)}</b>
            </span>
          </div>
          <p>
            One point per 1% threshold with defined precision. AP uses every
            distinct score.
          </p>
        </section>
        <section className="panel card">
          <h2>Confusion matrix</h2>
          <table className="matrix" aria-label="Confusion counts">
            <thead>
              <tr>
                <th>Actual</th>
                <th>Pred. −</th>
                <th>Pred. +</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <th>Negative</th>
                <td>
                  {count(current.tn)}
                  <small>TN</small>
                </td>
                <td>
                  {count(current.fp)}
                  <small>FP</small>
                </td>
              </tr>
              <tr>
                <th>Positive</th>
                <td>
                  {count(current.fn)}
                  <small>FN</small>
                </td>
                <td>
                  {count(current.tp)}
                  <small>TP</small>
                </td>
              </tr>
            </tbody>
          </table>
          {partition === "dev" ? (
            <label className="threshold">
              Dev threshold <b>{threshold}%</b>
              <input
                aria-label="Dev threshold"
                type="range"
                min="0"
                max="100"
                step="1"
                value={threshold}
                onChange={(e) => setCut(Number(e.target.value))}
              />
            </label>
          ) : (
            <strong>Read-only · 50% label threshold</strong>
          )}
          <p>
            This cutoff leaves the live policy unchanged.{" "}
            {r.low === null
              ? "All cases go to review."
              : r.high === r.low
                ? "No review band."
                : "Review starts at " + pct(r.low) + "."}{" "}
            {r.high === null
              ? "Flags are disabled."
              : "Flags start at " + pct(r.high) + "."}
          </p>
        </section>
        <section className="panel card">
          <h2>Reliability</h2>
          <Plot
            series={[{ name: "Reliability", points: bins }]}
            xLabel="Mean predicted score"
            yLabel="Observed positives"
            diagonal
          />
          <details>
            <summary>Inspect all 10 bins</summary>
            <table>
              <thead>
                <tr>
                  <th>Range</th>
                  <th>n</th>
                  <th>Mean</th>
                  <th>Actual</th>
                </tr>
              </thead>
              <tbody>
                {r.bins.map((b) => (
                  <tr key={b.lo}>
                    <td>
                      {Math.round(b.lo * 100)}–{Math.round(b.hi * 100)}%
                    </td>
                    <td>{b.n}</td>
                    <td>{percent(b.predicted)}</td>
                    <td>{percent(b.observed)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </details>
          <p>
            The dashed line marks perfect calibration. Empty bins have no point.
          </p>
        </section>
      </div>
    </>
  );
}

function Curves({ run, language }: { run: Experiment; language: Language }) {
  const [metric, setMetric] = useState<"ap" | "recall">("ap");
  const { active } = run;
  const strategies = ["entropy", "random"] as const;
  const budgets = [...new Set(active.points.map((p) => p.budget))].sort(
    (a, b) => a - b,
  );
  const series = strategies.map((strategy) => ({
    name: strategy,
    points: active.points.flatMap((point) => {
      const value = point.metrics[language]?.[metric];
      if (strategy !== point.strategy || !value) return [];
      return [
        {
          x: budgets.indexOf(point.budget) / Math.max(1, budgets.length - 1),
          y: value.mean,
          label:
            point.budget +
            " groups · " +
            number(value.mean) +
            " ± " +
            number(value.sd),
        },
      ];
    }),
  }));
  return (
    <section className="card panel">
      <div className="line">
        <h2>
          <ChartSpline />
          Active learning
        </h2>
        <div className="inline">
          {(["ap", "recall"] as const).map((v) => (
            <button
              key={v}
              className="mini"
              onClick={() => setMetric(v)}
              aria-pressed={metric === v}
            >
              {v === "ap" ? "AP" : "Recall"}
            </button>
          ))}
        </div>
      </div>
      <Plot
        series={series}
        budgets={budgets}
        xLabel="Labeled groups"
        yLabel={metric === "ap" ? "Average precision" : "Recall at 50%"}
      />
      <div className="inline legend">
        <b>Entropy</b>
        <b>Random</b>
      </div>
      <p>
        Inner validation · balanced logistic model · {languages[language]} ·{" "}
        {active.seeds.length} seeds. The validation set has {count(active.n)}{" "}
        rows across all languages.
      </p>
      <details>
        <summary>Mean ± sample SD</summary>
        <table>
          <thead>
            <tr>
              <th>Groups</th>
              <th>Entropy</th>
              <th>Random</th>
            </tr>
          </thead>
          <tbody>
            {budgets.map((b) => (
              <tr key={b}>
                <td>{b}</td>
                {strategies.map((strategy) => {
                  const x = active.points.find(
                    (p) => p.budget === b && p.strategy === strategy,
                  )?.metrics[language]?.[metric];
                  return (
                    <td key={strategy}>
                      {x ? number(x.mean) + " ± " + number(x.sd) : "—"}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </details>
    </section>
  );
}
function Diagnostics({ run, r }: { run: Experiment; r: Slice }) {
  return (
    <section className="panel card">
      <h2>
        <BarChart3 />
        Error categories
      </h2>
      <p>
        False positives and misses by message length in characters at the fixed
        50% label cutoff.
      </p>
      <table>
        <thead>
          <tr>
            <th>Length</th>
            <th>n</th>
            <th>False positives</th>
            <th>Misses</th>
          </tr>
        </thead>
        <tbody>
          {r.errors.map((e, i) => (
            <tr key={i}>
              <td>{["≤80", "81–320", ">320"][i]}</td>
              <td>{e.n}</td>
              <td>{e.fp}</td>
              <td>{e.fn}</td>
            </tr>
          ))}
        </tbody>
      </table>
      {run.task === "toxicity" && (
        <>
          <h2>Language comparison</h2>
          <table>
            <thead>
              <tr>
                <th>Language</th>
                <th>n</th>
                <th>AP</th>
                <th>Macro F1</th>
                <th>Brier</th>
              </tr>
            </thead>
            <tbody>
              {run.slices
                .filter((x) => variant(x) === variant(r))
                .map((s) => (
                  <tr key={s.language}>
                    <td>{languages[s.language]}</td>
                    <td>{s.n}</td>
                    <td>{number(s.ap)}</td>
                    <td>{number(macroF1(s))}</td>
                    <td>{number(s.brier)}</td>
                  </tr>
                ))}
            </tbody>
          </table>
        </>
      )}
      <p>
        Each language has its own slice. Positive means{" "}
        {run.task === "toxicity" ? "toxic" : "spam"}. The source and prevalence
        affect these results.
      </p>
    </section>
  );
}
function ComparisonTable({
  run,
  r,
  select,
}: {
  run: Experiment;
  r: Slice;
  select: (v: string) => void;
}) {
  const [comparison, setComparison] = useState<Comparison>("All models");
  const language = run.slices.filter((x) => x.language === r.language);
  const options = comparisons.filter(
    (c) =>
      language.some((s) => include(s, c)) &&
      (c !== "Distillation" || run.task === "sms") &&
      (c !== "ONNX trade-offs" || run.task === "sms") &&
      (c !== "Language transfer" || run.task === "toxicity"),
  );
  const rows = language
    .filter((s) => include(s, comparison))
    .sort((a, b) => b.ap - a.ap);
  return (
    <section className="card panel compare-table">
      <div className="line">
        <h2>
          <BarChart3 />
          Model comparison
        </h2>
        <div className="inline">
          {options.map((c) => (
            <button
              className="mini"
              key={c}
              aria-pressed={comparison === c}
              onClick={() => setComparison(c)}
            >
              {c}
            </button>
          ))}
        </div>
      </div>
      <p>
        Quality on {run.partition} · macro F1 at 50% · warm latency and peak
        process memory on synthetic messages. Select a row to inspect its
        scores.
      </p>
      <div
        className="scroll"
        tabIndex={0}
        role="region"
        aria-label="Model measurements"
      >
        <table>
          <thead>
            <tr>
              <th>Model and device</th>
              <th>AP</th>
              <th>Macro F1</th>
              <th>Brier</th>
              <th>p50 ms</th>
              <th>p95 ms</th>
              <th>RAM MiB</th>
              <th>VRAM MiB</th>
              <th>Weights MB</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((x) => (
              <tr
                key={variant(x)}
                className={variant(x) === variant(r) ? "chosen" : ""}
              >
                <td>
                  <button className="ghost" onClick={() => select(variant(x))}>
                    {title(x)}
                    {x.research ? " · Research only" : ""}
                  </button>
                  <small>{x.version.slice(0, 10)}</small>
                </td>
                <td data-label="AP">{number(x.ap)}</td>
                <td data-label="Macro F1">{number(macroF1(x))}</td>
                <td data-label="Brier">{number(x.brier)}</td>
                <td data-label="p50 ms">{x.p50.toFixed(2)}</td>
                <td data-label="p95 ms">{x.p95.toFixed(2)}</td>
                <td data-label="RAM MiB">{Math.round(x.rss)}</td>
                <td data-label="VRAM MiB">{x.vram ?? "—"}</td>
                <td data-label="Weights MB">{(x.bytes / 1e6).toFixed(2)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p>
        {run.repeats["1"]} single-message repetitions · {run.cpu} · {run.gpu}.
        GPU sampling can miss brief peaks. Research variants exceeded a
        conversion limit.
      </p>
    </section>
  );
}

function Dashboard({ data }: { data: Experiment[] }) {
  const [task, setTask] = useState<Task>("sms");
  const [language, setLanguage] = useState<Language>("en");
  const [model, setModel] = useState("selected.cpu");
  const [partition, setPartition] = useState("dev");
  const source = data.find((d) => d.task === task && d.partition === partition);
  const list = source?.slices.filter((s) => s.language === language) ?? [];
  const r = list.find((s) => variant(s) === model);
  return (
    <>
      <fieldset className="card controls">
        <Select
          title="Dataset"
          value={task}
          options={Object.entries(tasks)}
          onChange={(t) => {
            setTask(t as Task);
            setLanguage("en");
            setModel("selected.cpu");
          }}
        />
        <Select
          title="Language"
          value={language}
          options={
            task === "toxicity"
              ? Object.entries(languages)
              : [["en", "English"]]
          }
          onChange={(v) => setLanguage(v as Language)}
        />
        <Select
          title="Model and device"
          value={model}
          options={
            list.length
              ? list.map((s) => [variant(s), title(s)])
              : [["", "Unavailable"]]
          }
          disabled={!list.length}
          onChange={setModel}
        />
        <Select
          title="Partition"
          value={partition}
          options={[
            ["dev", "Dev"],
            ["test", "Test · read-only"],
          ]}
          onChange={setPartition}
        />
      </fieldset>
      {!source || !r ? (
        <section className="card empty" role="status">
          <BookOpen />
          No results for this slice.
        </section>
      ) : (
        <>
          <div className="line context">
            <strong>
              {source.source.name} · {languages[language]}
            </strong>
            <span>
              {r.device.toUpperCase()} · Model{" "}
              <code>{r.version.slice(0, 10)}</code> · Split{" "}
              <code>{source.split.slice(0, 10)}</code>
            </span>
          </div>
          <Explorer
            key={source.run + variant(r) + language}
            r={r}
            partition={source.partition}
          />
          <div className="note">
            <Info />
            <span>
              Intervals use {count(source.bootstrap)} template-group bootstrap
              samples with seed {source.seed}. Undefined AP samples ·{" "}
              {r.ap_interval.undefined}.{" "}
              {partition === "dev"
                ? "Development results informed policy selection and can be optimistic."
                : "Test results use frozen development policies. Precision can change on new sources."}
            </span>
          </div>
          <ComparisonTable
            key={source.run}
            run={source}
            r={r}
            select={setModel}
          />
          <div className="panels">
            <Curves run={source} language={language} />
            <Diagnostics run={source} r={r} />
          </div>
          <details className="storage card provenance">
            <summary>Data and run versions</summary>
            {Object.entries({
              "Source revision": source.source.revision,
              "Source SHA-256": source.source.sha256,
              Split: source.split,
              Registry: source.registry,
              Model: r.version,
              "Model run": r.model_run,
              "Analytics run": source.run,
              Benchmark: source.benchmark,
              "Active learning": source.active.run,
            }).map(([label, v]) => (
              <p key={label}>
                {label} <code>{v}</code>
              </p>
            ))}
          </details>
        </>
      )}
    </>
  );
}
export function Analytics() {
  const [data, setData] = useState<Experiment[]>();
  const [error, setError] = useState(false);
  useEffect(() => {
    const read = async (
      partition: Experiment["partition"],
      file: string,
      digest: string,
    ) => {
      const reply = await fetch(file, { cache: "no-store", redirect: "error" });
      if (!reply.ok) throw new Error("Missing experiment");
      return verified(await reply.arrayBuffer(), digest, partition);
    };
    Promise.all([
      read("dev", "/development.json", expected),
      read("test", "/test.json", testDigest),
    ])
      .then(([dev, test]) => setData([...dev, ...test]))
      .catch(() => setError(true));
  }, []);
  return (
    <div className="analytics">
      <div className="intro">
        <h1>Model analytics</h1>
        <p>
          Published aggregates · View recorded experiments without loading
          models or sending messages.
        </p>
      </div>
      {error ? (
        <p role="alert">
          Cannot verify published results. Check the report and its checksum.
        </p>
      ) : data ? (
        <Dashboard data={data} />
      ) : (
        <p role="status">Verifying the report…</p>
      )}
    </div>
  );
}
