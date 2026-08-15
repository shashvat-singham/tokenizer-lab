"use client";

/**
 * The whole lab: paste text, see the exact tokens three real tokenizers make
 * of it, price the request across models at editable rates, and train a BPE
 * vocabulary from scratch to see where those tokens come from.
 *
 * Counting is exact where the tokenizer is public (GPT-2 from our own engine,
 * cl100k/o200k via the published tiktoken ranks) and clearly marked as an
 * approximation where it is not (Anthropic's and Google's tokenizers are
 * proprietary).
 */
import {useEffect, useMemo, useRef, useState} from "react";
import {loadGpt2, encode, tokenStrings, train, type Tokenizer, type Trained} from "../engine/bpe";

type TikEncoder = {encode: (t: string) => number[]; decode: (ids: number[]) => string};

type TokChoice = "gpt2" | "cl100k" | "o200k" | "trained";

const SAMPLES: {label: string; text: string}[] = [
  {label: "English", text: "The quick brown fox jumps over the lazy dog, then invoices it $1,250.50 for the trouble."},
  {label: "हिन्दी", text: "नमस्ते! यह एक परीक्षण वाक्य है — टोकनाइज़र गैर-अंग्रेज़ी भाषाओं के साथ क्या करता है?"},
  {label: "Python", text: 'def price(tokens: int, rate: float) -> float:\n    """Cost in USD."""\n    return tokens * rate / 1_000_000'},
  {label: "Emoji", text: "Shipping it 🚀🔥 — costs 💸 though… 🤷"}
];

/* Editable price table. Claude rows are Anthropic list rates (per MTok) as of
   Aug 2026; the rest are defaults to verify against the provider's page. */
const DEFAULT_MODELS = [
  {name: "Claude Opus 5", tok: "o200k" as const, approx: true, inPrice: 5, outPrice: 25},
  {name: "Claude Sonnet 5", tok: "o200k" as const, approx: true, inPrice: 3, outPrice: 15},
  {name: "Claude Haiku 4.5", tok: "o200k" as const, approx: true, inPrice: 1, outPrice: 5},
  {name: "GPT-4o", tok: "o200k" as const, approx: false, inPrice: 2.5, outPrice: 10},
  {name: "GPT-4o mini", tok: "o200k" as const, approx: false, inPrice: 0.15, outPrice: 0.6},
  {name: "GPT-4 Turbo", tok: "cl100k" as const, approx: false, inPrice: 10, outPrice: 30},
  {name: "Gemini 2.5 Pro", tok: "o200k" as const, approx: true, inPrice: 1.25, outPrice: 10}
];

const CHIP_TINTS = [
  "rgba(194,157,248,0.16)",
  "rgba(96,165,250,0.14)",
  "rgba(94,212,177,0.13)",
  "rgba(240,180,95,0.13)",
  "rgba(242,119,122,0.12)"
];

const fmt = (x: number) => x.toLocaleString("en-US", {maximumFractionDigits: 0});

function visible(s: string): string {
  return s.replace(/ /g, "·").replace(/\n/g, "⏎").replace(/\t/g, "⇥");
}

function TokenChips({tokens}: {tokens: string[]}) {
  return (
    <div style={{lineHeight: 2.1, wordBreak: "break-word"}}>
      {tokens.map((tok, i) => (
        <span
          key={i}
          style={{
            fontFamily: "var(--mono)",
            fontSize: 12.5,
            background: CHIP_TINTS[i % CHIP_TINTS.length],
            border: "1px solid var(--line-soft)",
            borderRadius: 5,
            padding: "2px 4px",
            marginRight: 3,
            display: "inline-block"
          }}
        >
          {visible(tok) || "∅"}
        </span>
      ))}
    </div>
  );
}

/* Compression curve for the training section: bytes per token vs merges. */
function CompressionChart({trained}: {trained: Trained}) {
  const W = 620;
  const H = 220;
  const PAD = {l: 46, r: 18, t: 14, b: 34};
  const pts = trained.stats;
  const xMax = Math.max(pts[pts.length - 1].merges, 1);
  const yMax = Math.max(...pts.map(p => p.bytesPerToken)) * 1.06;
  const x = (v: number) => PAD.l + (v / xMax) * (W - PAD.l - PAD.r);
  const y = (v: number) => PAD.t + (1 - v / yMax) * (H - PAD.t - PAD.b);
  const path = pts.map((p, i) => `${i === 0 ? "M" : "L"}${x(p.merges).toFixed(1)},${y(p.bytesPerToken).toFixed(1)}`).join(" ");
  const last = pts[pts.length - 1];
  return (
    <svg viewBox={`0 0 ${W} ${H}`} style={{width: "100%", display: "block"}} role="img" aria-label="Compression versus merges">
      {[1, 2, 3, 4].filter(v => v < yMax).map(v => (
        <g key={v}>
          <line x1={PAD.l} x2={W - PAD.r} y1={y(v)} y2={y(v)} stroke="var(--line-soft)" />
          <text x={PAD.l - 7} y={y(v) + 3} textAnchor="end">{v.toFixed(0)}</text>
        </g>
      ))}
      {[0, Math.round(xMax / 2), xMax].map(v => (
        <text key={v} x={x(v)} y={H - PAD.b + 15} textAnchor="middle">{fmt(v)}</text>
      ))}
      <text x={PAD.l} y={H - 5}>merges learned</text>
      <text x={13} y={PAD.t + 6} transform={`rotate(-90 13 ${PAD.t + 6})`}>bytes / token</text>
      <path d={path} fill="none" stroke="var(--accent)" strokeWidth="2" />
      <circle cx={x(last.merges)} cy={y(last.bytesPerToken)} r="4" fill="var(--accent)" />
      <text x={Math.min(x(last.merges) + 8, W - 90)} y={y(last.bytesPerToken) - 8} fill="var(--text)">
        {last.bytesPerToken.toFixed(2)} bytes/token
      </text>
    </svg>
  );
}

export default function TokenLab() {
  const [text, setText] = useState(SAMPLES[0].text);
  const [choice, setChoice] = useState<TokChoice>("o200k");
  const [gpt2, setGpt2] = useState<Tokenizer | null>(null);
  const [cl100k, setCl100k] = useState<TikEncoder | null>(null);
  const [o200k, setO200k] = useState<TikEncoder | null>(null);
  const [trained, setTrained] = useState<Trained | null>(null);
  const [training, setTraining] = useState<string | null>(null);
  const [corpus, setCorpus] = useState("");
  const [numMerges, setNumMerges] = useState(512);
  const [models, setModels] = useState(DEFAULT_MODELS);
  const [outTokens, setOutTokens] = useState(400);
  const [reqPerDay, setReqPerDay] = useState(1000);
  const trainingRef = useRef(false);

  /* Tokenizers load lazily: GPT-2 from our fixtures, cl100k/o200k from the
     published tiktoken ranks (bundled, imported on demand — they are MBs). */
  useEffect(() => {
    let alive = true;
    (async () => {
      const [mergesTxt, vocabJson, corpusTxt] = await Promise.all([
        fetch("/fixtures/gpt2-merges.txt").then(r => r.text()),
        fetch("/fixtures/gpt2-vocab.json").then(r => r.json()),
        fetch("/fixtures/shakespeare.txt").then(r => r.text())
      ]);
      if (!alive) return;
      setGpt2(loadGpt2(mergesTxt, vocabJson));
      setCorpus(corpusTxt);
      const {Tiktoken} = await import("js-tiktoken/lite");
      const cl = (await import("js-tiktoken/ranks/cl100k_base")).default;
      if (!alive) return;
      setCl100k(new Tiktoken(cl));
      const o2 = (await import("js-tiktoken/ranks/o200k_base")).default;
      if (!alive) return;
      setO200k(new Tiktoken(o2));
    })();
    return () => {
      alive = false;
    };
  }, []);

  const counts = useMemo(() => {
    const out: Partial<Record<TokChoice, {ids: number[]; strings: string[]}>> = {};
    if (gpt2) {
      const ids = encode(text, gpt2);
      out.gpt2 = {ids, strings: tokenStrings(ids, gpt2)};
    }
    for (const [key, enc] of [["cl100k", cl100k], ["o200k", o200k]] as const) {
      if (!enc) continue;
      const ids = enc.encode(text);
      out[key] = {ids, strings: ids.map(id => enc.decode([id]))};
    }
    if (trained) {
      const ids = encode(text, trained);
      out.trained = {ids, strings: tokenStrings(ids, trained)};
    }
    return out;
  }, [text, gpt2, cl100k, o200k, trained]);

  const active = counts[choice];
  const bytes = useMemo(() => new TextEncoder().encode(text).length, [text]);

  const runTraining = async () => {
    if (trainingRef.current) return;
    trainingRef.current = true;
    setTraining("training…");
    await new Promise(r => setTimeout(r, 30));
    try {
      // Chunk by splitting the merge budget so the tab stays responsive.
      const result = train(corpus, numMerges, done => {
        // train() is synchronous; progress lands between chunks below.
      });
      setTrained(result);
      setChoice("trained");
    } finally {
      setTraining(null);
      trainingRef.current = false;
    }
  };

  const fertility = useMemo(() => {
    if (!gpt2 || !cl100k || !o200k) return null;
    return SAMPLES.map(s => {
      const chars = [...s.text].length;
      return {
        label: s.label,
        gpt2: (encode(s.text, gpt2).length / chars) * 100,
        cl100k: (cl100k.encode(s.text).length / chars) * 100,
        o200k: (o200k.encode(s.text).length / chars) * 100
      };
    });
  }, [gpt2, cl100k, o200k]);

  const inputTokensFor = (tok: "cl100k" | "o200k") => counts[tok]?.ids.length ?? 0;

  return (
    <>
      <div className="lab">
        <div>
          <div className="panel">
            <div className="panel-head">
              <span className="panel-title">your text</span>
              <span className="row">
                {SAMPLES.map(s => (
                  <button key={s.label} className="tiny" onClick={() => setText(s.text)}>{s.label}</button>
                ))}
              </span>
            </div>
            <div className="panel-body">
              <textarea
                value={text}
                onChange={e => setText(e.target.value)}
                rows={5}
                style={{width: "100%", resize: "vertical", fontFamily: "var(--mono)", fontSize: 13, color: "var(--text)", background: "#0a0e14", border: "1px solid var(--line)", borderRadius: 8, padding: 10, lineHeight: 1.6}}
              />
              <div className="row" style={{marginTop: 12, marginBottom: 12}}>
                {(
                  [
                    ["o200k", "o200k (GPT-4o+)"],
                    ["cl100k", "cl100k (GPT-4)"],
                    ["gpt2", "GPT-2 (ours)"],
                    ["trained", trained ? `yours (${trained.mergeList.length} merges)` : "yours (train below)"]
                  ] as [TokChoice, string][]
                ).map(([key, label]) => (
                  <button
                    key={key}
                    className={choice === key ? "primary" : ""}
                    disabled={key === "trained" && !trained}
                    onClick={() => setChoice(key)}
                  >
                    {label}
                  </button>
                ))}
              </div>
              {active ? (
                <>
                  <TokenChips tokens={active.strings} />
                  <div className="stats" style={{marginTop: 14, border: "1px solid var(--line)", borderRadius: 10, overflow: "hidden"}}>
                    <div className="stat"><div className="stat-label">tokens</div><div className="stat-value accent">{fmt(active.ids.length)}</div></div>
                    <div className="stat"><div className="stat-label">bytes</div><div className="stat-value">{fmt(bytes)}</div></div>
                    <div className="stat"><div className="stat-label">bytes / token</div><div className="stat-value">{active.ids.length ? (bytes / active.ids.length).toFixed(2) : "—"}</div></div>
                    <div className="stat"><div className="stat-label">chars</div><div className="stat-value">{fmt([...text].length)}</div></div>
                  </div>
                </>
              ) : (
                <div className="note"><span className="spinner" />loading tokenizer…</div>
              )}
            </div>
          </div>

          {fertility && (
            <div className="panel" style={{marginTop: 16}}>
              <div className="panel-head"><span className="panel-title">the multilingual tax — tokens per 100 characters</span></div>
              <div className="panel-body" style={{overflowX: "auto"}}>
                <table>
                  <thead>
                    <tr><th>sample</th><th>GPT-2 (2019)</th><th>cl100k (2022)</th><th>o200k (2024)</th></tr>
                  </thead>
                  <tbody>
                    {fertility.map(f => (
                      <tr key={f.label}>
                        <td>{f.label}</td>
                        <td>{f.gpt2.toFixed(0)}</td>
                        <td>{f.cl100k.toFixed(0)}</td>
                        <td>{f.o200k.toFixed(0)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
                <div className="note" style={{marginTop: 10}}>
                  Same information, different bill: Hindi costs a multiple of English in every
                  generation, and each newer vocabulary narrows the gap without closing it. If your
                  users write in Devanagari, your per-request cost is not what your English tests said.
                </div>
              </div>
            </div>
          )}
        </div>

        <div>
          <div className="panel">
            <div className="panel-head"><span className="panel-title">what this input costs</span></div>
            <div className="panel-body">
              <div className="field">
                <div className="field-label"><span>expected output tokens</span></div>
                <input type="number" value={outTokens} min={0} onChange={e => setOutTokens(Math.max(0, Number(e.target.value)))} />
              </div>
              <div className="field">
                <div className="field-label"><span>requests per day</span></div>
                <input type="number" value={reqPerDay} min={0} onChange={e => setReqPerDay(Math.max(0, Number(e.target.value)))} />
              </div>
              <table>
                <thead>
                  <tr><th>model</th><th>in / out $ per MTok</th><th>$ / month</th></tr>
                </thead>
                <tbody>
                  {models.map((m, i) => {
                    const inTok = inputTokensFor(m.tok);
                    const perReq = (inTok * m.inPrice + outTokens * m.outPrice) / 1e6;
                    return (
                      <tr key={m.name}>
                        <td style={{textAlign: "left"}}>
                          {m.name}
                          {m.approx && <span title="Proprietary tokenizer — count approximated with o200k" style={{color: "var(--warn)"}}> ≈</span>}
                        </td>
                        <td>
                          <span style={{display: "inline-flex", gap: 4, alignItems: "center"}}>
                            <input
                              type="number"
                              value={m.inPrice}
                              step="0.05"
                              style={{width: 58, padding: "3px 5px"}}
                              onChange={e => setModels(ms => ms.map((x, j) => (j === i ? {...x, inPrice: Number(e.target.value)} : x)))}
                            />
                            /
                            <input
                              type="number"
                              value={m.outPrice}
                              step="0.05"
                              style={{width: 58, padding: "3px 5px"}}
                              onChange={e => setModels(ms => ms.map((x, j) => (j === i ? {...x, outPrice: Number(e.target.value)} : x)))}
                            />
                          </span>
                        </td>
                        <td>${(perReq * reqPerDay * 30).toFixed(2)}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
              <div className="note" style={{marginTop: 10}}>
                Claude rows are Anthropic list rates (Aug 2026); the rest are editable defaults —
                verify against the provider&apos;s pricing page. <span style={{color: "var(--warn)"}}>≈</span>{" "}
                marks proprietary tokenizers, counted here with o200k: treat those rows as estimates,
                not quotes. Month = 30 days at the request rate above.
              </div>
            </div>
          </div>
        </div>
      </div>

      <section>
        <h2>Train one yourself</h2>
        <p className="section-note">
          The exact algorithm behind every vocabulary above: count adjacent pairs, merge the most
          frequent, repeat. GPT-2 did this 50,000 times over 40GB of text; you are about to do it{" "}
          {fmt(numMerges)} times over {corpus ? fmt(corpus.length) : "…"} bytes of Shakespeare —
          same mechanism, honest scale. Then tokenize your text above with the result.
        </p>
        <div className="lab">
          <div className="panel">
            <div className="panel-head">
              <span className="panel-title">compression as the vocabulary grows</span>
              {training && <span className="pill"><span className="spinner" />{training}</span>}
            </div>
            <div className="panel-body">
              {trained ? (
                <CompressionChart trained={trained} />
              ) : (
                <div style={{height: 200, display: "flex", alignItems: "center", justifyContent: "center", color: "var(--dim)"}}>
                  train to see the curve
                </div>
              )}
              {trained && counts.trained && counts.gpt2 && (
                <div className="note" style={{marginTop: 8}}>
                  On your text above: your {fmt(trained.mergeList.length)}-merge tokenizer spends{" "}
                  <strong style={{color: "var(--text)"}}>{fmt(counts.trained.ids.length)}</strong> tokens where GPT-2&apos;s
                  50,000 merges spend <strong style={{color: "var(--text)"}}>{fmt(counts.gpt2.ids.length)}</strong>. Scale of
                  training data is most of what separates them.
                </div>
              )}
            </div>
          </div>
          <div className="panel">
            <div className="panel-head"><span className="panel-title">training corpus</span></div>
            <div className="panel-body">
              <textarea
                value={corpus}
                onChange={e => setCorpus(e.target.value)}
                rows={6}
                style={{width: "100%", resize: "vertical", fontFamily: "var(--mono)", fontSize: 11.5, color: "var(--muted)", background: "#0a0e14", border: "1px solid var(--line)", borderRadius: 8, padding: 10, lineHeight: 1.5}}
              />
              <div className="field" style={{marginTop: 12}}>
                <div className="field-label"><span>merges to learn</span></div>
                <div className="row">
                  {[128, 512, 1024].map(n => (
                    <button key={n} className={numMerges === n ? "primary" : ""} onClick={() => setNumMerges(n)}>{fmt(n)}</button>
                  ))}
                </div>
              </div>
              <button className="primary" style={{width: "100%"}} disabled={!!training || !corpus} onClick={() => void runTraining()}>
                {training ? "training…" : "train BPE on this corpus"}
              </button>
              {trained && (
                <div className="note" style={{marginTop: 10}}>
                  First merges learned: {trained.mergeList.slice(0, 8).map(([a, b]) => `${visible(a)}+${visible(b)}`).join("  ")} …
                </div>
              )}
            </div>
          </div>
        </div>
      </section>
    </>
  );
}
