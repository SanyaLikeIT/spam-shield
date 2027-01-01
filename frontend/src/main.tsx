import { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  ChartSpline,
  Files,
  LockKeyhole,
  RefreshCw,
  ScanText,
} from "lucide-react";
import "@fontsource-variable/inter";
import "./style.css";
import { Analytics } from "./Analytics";
import { Analysis } from "./Analysis";
import { Batch } from "./Batch";
import { json } from "./api";
import type { Model } from "./api";

function App() {
  const [page, setPage] = useState(
    location.hash === "#analytics" ? "Analytics" : "Analyze",
  );
  const [models, setModels] = useState<Model[]>();
  const [offline, setOffline] = useState(false);
  useEffect(() => {
    if (page === "Analytics" || models || offline) return;
    json<{ models: Model[] }>("/models")
      .then((data) => setModels(data.models))
      .catch(() => setOffline(true));
  }, [page, models, offline]);
  const count = models?.filter((m) => m.available_devices.length).length;
  return (
    <>
      <header>
        <div className="shell top">
          <div className="brand">
            <img src="/shield.svg" alt="" width="31" />
            SpamShield
          </div>
          <nav aria-label="Workspace">
            {(
              [
                ["Analyze", ScanText],
                ["Batch review", Files],
                ["Analytics", ChartSpline],
              ] as const
            ).map(([name, Icon]) => (
              <button
                type="button"
                key={name}
                onClick={() => {
                  setPage(name);
                  history.replaceState(
                    null,
                    "",
                    name === "Analytics" ? "#analytics" : location.pathname,
                  );
                }}
                aria-current={page === name ? "page" : undefined}
              >
                <Icon />
                {name}
              </button>
            ))}
          </nav>
          {page === "Analytics" ? (
            <span className="connection">Published results</span>
          ) : (
            <span className={"connection " + (count ? "" : "down")}>
              <i />
              {offline ? "API offline" : models ? "Local API" : "Connecting"}
              {models && <span>{count} models</span>}
            </span>
          )}
        </div>
      </header>
      <main className="shell">
        {page === "Analytics" && <Analytics />}
        <div hidden={page === "Analytics"}>
          {offline ? (
            <section className="card panel empty">
              <h1>Local API unavailable</h1>
              <p>
                Start the local server with <code>make api</code> and retry.
              </p>
              <button onClick={() => location.reload()}>
                <RefreshCw />
                Retry
              </button>
            </section>
          ) : !models ? (
            <p role="status">Loading local models…</p>
          ) : (
            <>
              <div hidden={page !== "Analyze"}>
                <Analysis models={models} />
              </div>
              <div hidden={page !== "Batch review"}>
                <Batch models={models} />
              </div>
            </>
          )}
        </div>
      </main>
      <footer className="shell">
        <LockKeyhole />
        Local processing · Message text stays on this device.
      </footer>
    </>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
