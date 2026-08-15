import TokenLab from "../components/TokenLab";

const REPO = "https://github.com/shashvat-singham/tokenizer-lab";

export default function Page() {
  return (
    <main className="wrap">
      <header className="masthead">
        <div className="eyebrow">byte-level BPE · exact counts · the bill, before you send it</div>
        <h1>Every LLM bill is a token count. Count them properly.</h1>
        <p className="lede">
          Teams budget LLM features in requests and paragraphs; providers bill them in tokens.
          The two are related by a tokenizer — a trained, versioned artifact that treats English,
          Hindi, code and emoji completely differently — and most cost surprises live in that gap.
        </p>
        <p className="lede">
          Paste what you actually send. This page counts it exactly under the public tokenizers
          (GPT-2 via an implementation written from scratch and pinned to the canonical ids;
          cl100k and o200k via the published tiktoken ranks), prices it across models at editable
          rates, and then lets you train a BPE vocabulary yourself to see where tokens come from.
        </p>
        <div className="masthead-links">
          <a href={REPO}>source ↗</a>
          <a href={`${REPO}/blob/main/engine/bpe.ts`}>bpe.ts ↗</a>
          <a href={`${REPO}/blob/main/engine/bpe.test.ts`}>parity tests ↗</a>
        </div>
      </header>

      <section>
        <TokenLab />
      </section>

      <section>
        <h2>What the counter is actually doing</h2>
        <div className="panel">
          <div className="panel-body">
            <table>
              <tbody>
                {[
                  [
                    "Bytes first, so nothing is ever unknown",
                    "Byte-level BPE maps every possible input to a sequence of the 256 byte values before any merging happens — there is no <UNK>. That is why the trained toy tokenizer on this page round-trips text it has never seen: worst case, a word costs one token per byte."
                  ],
                  [
                    "Merges are the vocabulary",
                    "Training counts adjacent pairs across the corpus and welds the most frequent pair into a new unit, 50,000 times for GPT-2, ~200,000 for o200k. Encoding replays those merges in the order they were learned. The entire difference between tokenizer generations is the corpus and the merge count."
                  ],
                  [
                    "The pre-tokenizer draws the boundaries",
                    "A regex splits text into words, digit runs and punctuation before BPE runs, so no merge ever crosses a word boundary — ' the' with its leading space is one unit, which is why removing a space changes the token count. Digits split into runs of at most a few characters, which is why LLMs see '1250.50' as several pieces."
                  ],
                  [
                    "Counts are exact only where the tokenizer is public",
                    "GPT-2, cl100k and o200k are published, so those counts are exact — the GPT-2 path here is verified against canonical token ids in the test suite. Anthropic's and Google's tokenizers are not public; rows marked ≈ use the o200k count as a stand-in, which is honest for budgeting and wrong for byte-exact quotas."
                  ]
                ].map(([title, body]) => (
                  <tr key={title}>
                    <td style={{width: 300, textAlign: "left", verticalAlign: "top", color: "var(--accent)"}}>{title}</td>
                    <td style={{textAlign: "left", color: "var(--muted)", paddingLeft: 18, lineHeight: 1.6}}>{body}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </section>

      <section>
        <h2>What this does not show</h2>
        <p className="section-note">The honest limits, in the order they would matter.</p>
        <div className="panel">
          <div className="panel-body">
            <table>
              <tbody>
                {[
                  [
                    "Prices rot",
                    "The Claude rows carry Anthropic's list rates as of August 2026; every other default is a starting point. Provider pricing changes without notice, which is exactly why every price on this page is an input field rather than a constant."
                  ],
                  [
                    "≈ means approximately",
                    "A proprietary tokenizer can differ from o200k by ±20% on ordinary text and more on unusual scripts. Use the ≈ rows for budgeting scale, and the provider's own count_tokens endpoint for anything contractual."
                  ],
                  [
                    "Your real bill has more terms",
                    "System prompts, tool schemas, conversation history and retried requests all bill as input tokens; caching discounts repeated prefixes. This page prices the text you paste, not your whole architecture."
                  ],
                  [
                    "60KB of Shakespeare is not 40GB of web text",
                    "The training playground runs the true algorithm at a toy scale. What it teaches — merges, boundaries, the compression curve — transfers; the resulting vocabulary does not, and the comparison line under the chart says exactly how far short it falls."
                  ]
                ].map(([title, body]) => (
                  <tr key={title}>
                    <td style={{width: 260, textAlign: "left", verticalAlign: "top"}}>{title}</td>
                    <td style={{textAlign: "left", color: "var(--muted)", paddingLeft: 18, lineHeight: 1.6}}>{body}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </section>

      <footer>
        <span>Shashvat Singham · Sennrich et al. (2016), Radford et al. (2019), implemented and verified</span>
        <span>
          <a href={REPO}>github.com/shashvat-singham/tokenizer-lab</a>
        </span>
      </footer>
    </main>
  );
}
