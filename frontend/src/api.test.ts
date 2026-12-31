import { describe, expect, it } from "vitest";
import { messageValid, parseCSV } from "./api";
import { opposite, pct, pick, sample } from "./config";
import type { Model } from "./api";
const parse = (s: string) => parseCSV(new TextEncoder().encode(s).buffer);

describe("input boundaries", () => {
  it("counts Unicode code points like the API", () => {
    expect(messageValid(" ")).toBe(false);
    expect(messageValid("ab\0")).toBe(false);
    expect(messageValid("🙂".repeat(16384))).toBe(true);
    expect(messageValid("🙂".repeat(16385))).toBe(false);
  });
  it("keeps duplicate records and quoted line breaks but discards original IDs", () => {
    expect(
      parse('\ufeffid,text\r\n=8+8,"a,b"\r\n=8+8,"a,b"\r\n1,"c\r\nd"\r\n'),
    ).toEqual(["a,b", "a,b", "c\r\nd"]);
    expect(parse("text\n" + "item\n".repeat(1000))).toHaveLength(1000);
  });
  it.each([
    "text",
    "id\n1",
    "text,id\nx",
    "text\nx\n\nx",
    "text\n" + "a\n".repeat(1001),
    "text\n" + "x".repeat(16385),
    "text\nbad\0",
    'text\n"unclosed',
    '"id,text"\nhi',
  ])("rejects malformed or oversized CSV", (data) => {
    expect(() => parse(data)).toThrow();
  });
  it("rejects invalid bytes before uploading", () => {
    expect(() => parseCSV(new Uint8Array([0xff]).buffer)).toThrow(/UTF-8/);
    expect(() => parseCSV(new ArrayBuffer(1048577))).toThrow(/MiB/);
  });
});
it("does not mix domains or use unavailable devices", () => {
  const models: Model[] = [
    {
      name: "selected",
      task: "sms",
      family: "linear",
      version: "0".repeat(64),
      languages: ["en"],
      available_devices: ["cpu"],
      research_only: [],
      explanations: [],
      limit: 4096,
    },
  ];
  expect(pick(models, "sms")).toMatchObject({
    model: "selected",
    device: "cpu",
  });
  expect(pick(models, "toxicity", "es").model).toBe("");
  expect(sample("toxicity", "es")).not.toBe(sample("toxicity", "en"));
  expect(opposite.spam).toBe("ham");
  expect(opposite.non_toxic).toBe("toxic");
  expect(pct(0.7612)).toBe("76.1%");
});
