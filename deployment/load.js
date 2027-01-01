import http from "k6/http";
import { sleep } from "k6";
import { Rate, Trend } from "k6/metrics";

const failures = new Rate("prediction_failures");
const rejected = new Rate("busy_responses");
const success = new Trend("valid_latency", true);
const body = JSON.stringify({
  task: "sms", model: "selected", device: "cpu",
  message: { language: "en", text: "The library opens on Thursday at nine." },
});

export const options = {
  vus: 4, duration: "30s", maxRedirects: 0,
  summaryTrendStats: ["med", "p(95)", "max"],
  thresholds: {
    prediction_failures: ["rate<0.01"],
    valid_latency: ["p(95)<100"],
  },
};

export default function () {
  const response = http.post("http://127.0.0.1:8000/predict", body, {
    headers: { "Content-Type": "application/json" }, timeout: "5s",
  });
  const valid = response.status === 200 && response.json("prediction.model") === "selected"
    && response.json("prediction.device") === "cpu"
    && typeof response.json("prediction.score") === "number";
  rejected.add(response.status === 429);
  failures.add(!valid);
  if (valid) success.add(response.timings.duration);
  sleep(0.01);
}
