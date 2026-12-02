<div align="center">
<!-- hero -->

# Tokenizer Lab

**Every LLM bill is a token count. This counts them properly — and shows where they come from.**

[![Live demo](https://img.shields.io/badge/Live%20demo-tokenizer--lab--mauve.vercel.app-2ea44f?style=for-the-badge&logo=vercel&logoColor=white)](https://tokenizer-lab-mauve.vercel.app)

![Next.js](https://img.shields.io/badge/Next.js-000000?logo=nextdotjs&logoColor=white) ![React](https://img.shields.io/badge/React-20232A?logo=react&logoColor=white) ![TypeScript](https://img.shields.io/badge/TypeScript-3178C6?logo=typescript&logoColor=white) ![Vitest](https://img.shields.io/badge/Vitest-6E9F18?logo=vitest&logoColor=white) ![Vercel](https://img.shields.io/badge/Vercel-000000?logo=vercel&logoColor=white)

<a href="https://tokenizer-lab-mauve.vercel.app"><img src="docs/demo/demo.gif" alt="Tokenizer Lab in action" width="880"></a>

<sub>Recorded on the live site · <a href="docs/demo/demo.mp4">full-quality video (MP4)</a></sub>

<!-- /hero -->
</div>

## What it is

Paste the text you actually send to a model and get:

- **Exact token counts** under the public tokenizers: GPT-2 (byte-level BPE implemented from
  scratch in `engine/bpe.ts`, pinned to canonical ids — `"Hello world"` → `[15496, 995]` — in the
  test suite), and cl100k / o200k via the published tiktoken ranks.
- **A cost calculator** across models with editable $/MTok rates (Claude rows prefilled with
  Anthropic's list rates as of Aug 2026, everything editable because prices rot), expected output
  tokens, and request volume → $/month.
- **The multilingual tax, measured**: tokens per 100 characters for English, Hindi, code and emoji
  across three tokenizer generations. Hindi costs a multiple of English in every one of them.
- **A BPE trainer**: the exact GPT-2 algorithm (pre-tokenisation regex, byte→unicode table, greedy
  merge loop) trained live in the browser on Shakespeare — watch bytes/token fall as the vocabulary
  grows, then tokenize your own text with the result and compare it against GPT-2's 50,000 merges.

## Honesty notes

Anthropic's and Google's tokenizers are proprietary — those rows are marked **≈** and counted with
o200k as a stand-in: fine for budgeting scale, wrong for byte-exact quotas (use the provider's
`count_tokens` endpoint for anything contractual). Every price is an input field, not a constant.
The trainer runs the true algorithm at toy scale; the comparison line under the chart says exactly
how far a 512-merge vocabulary falls short of a 50,000-merge one.

## Implementation notes

- `engine/bpe.ts` — byte↔unicode table, GPT-2 split regex, shared merge loop for encoding and
  training, deterministic training (lexicographic tie-breaks).
- One subtle bug the tests would have caught if we hadn't: eight of GPT-2's 50,000 merges *start
  with `#`* — a naive comment filter on `merges.txt` silently drops them and the vocabulary check
  fails at 49,992.

## Run it

```bash
npm install
npm run dev
npm test        # GPT-2 parity, round-trips (Hindi/emoji/code), training determinism & compression
```

## Tech stack

Next.js · React · TypeScript · Vitest · Vercel

## Project structure

| Path | What it holds |
|---|---|
| `app/` | Next.js App Router: pages, layouts and API routes |
| `components/` | React UI components |
| `engine/` | Core logic, framework-free and unit-tested |
| `public/` | Static assets served as-is |

## Deployment

Deployed on Vercel from this repository: every push to the production branch ships automatically, and pushes that only touch this README or `docs/demo/` are skipped.
