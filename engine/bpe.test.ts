import {describe, expect, it} from "vitest";
import {readFileSync} from "node:fs";
import {join} from "node:path";
import {loadGpt2, encode, decode, train, applyMerges, toByteChars, fromByteString} from "./bpe";

const FIXTURES = join(__dirname, "..", "public", "fixtures");
const gpt2 = loadGpt2(
  readFileSync(join(FIXTURES, "gpt2-merges.txt"), "utf8"),
  JSON.parse(readFileSync(join(FIXTURES, "gpt2-vocab.json"), "utf8"))
);

describe("GPT-2 parity", () => {
  it('encodes "Hello world" to the canonical GPT-2 ids [15496, 995]', () => {
    expect(encode("Hello world", gpt2)).toEqual([15496, 995]);
  });

  it("round-trips English, Hindi, emoji and code exactly", () => {
    const samples = [
      "The quick brown fox jumps over the lazy dog.",
      "संपर्क करें — यह एक परीक्षण है।",
      "🚀 emoji + ünïcödé mix\n\ttabs too",
      'def f(x):\n    return {"k": x ** 2}'
    ];
    for (const s of samples) {
      expect(decode(encode(s, gpt2), gpt2)).toBe(s);
    }
  });

  it("has the full 50,257-token vocabulary and 50,000 merges", () => {
    expect(gpt2.vocab.size).toBe(50257);
    expect(gpt2.ranks.size).toBe(50000);
  });
});

describe("byte-level plumbing", () => {
  it("byte chars round-trip arbitrary bytes", () => {
    const s = "a b\ncé€😀";
    expect(fromByteString(toByteChars(s).join(""))).toBe(s);
  });

  it("applyMerges is a no-op with empty ranks", () => {
    const word = toByteChars("hello");
    expect(applyMerges(word, new Map())).toEqual(word);
  });
});

describe("training", () => {
  // Repeated so pair counts stay ≥2 long enough for real merging to happen.
  const corpus = "the cat sat on the mat. the cat ate the rat. the mat sat on the cat. ".repeat(8);

  it("is deterministic", () => {
    const a = train(corpus, 30);
    const b = train(corpus, 30);
    expect(a.mergeList).toEqual(b.mergeList);
  });

  it("compression improves monotonically with merges", () => {
    const t = train(corpus, 40);
    const series = t.stats.map(s => s.tokens);
    for (let i = 1; i < series.length; i++) {
      expect(series[i]).toBeLessThanOrEqual(series[i - 1]);
    }
    expect(series[series.length - 1]).toBeLessThan(series[0]);
  });

  it("trained tokenizer round-trips text, including words it never saw", () => {
    const t = train(corpus, 50);
    for (const s of [corpus, "the cathedral sat", "completely unseen words!"]) {
      expect(decode(encode(s, t), t)).toBe(s);
    }
  });

  it("learns the most frequent pair first", () => {
    // "the" appears constantly: expect an early merge to build it.
    const t = train(corpus, 10);
    const built = t.mergeList.map(([a, b]) => a + b);
    expect(built.some(tok => tok === "th" || tok === "he")).toBe(true);
  });
});
