import type {Metadata} from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Tokenizer Lab — count the tokens, price the request, train the BPE",
  description:
    "Exact token counts under GPT-2, cl100k and o200k, an editable cost calculator across LLM providers, the multilingual tokenizer tax measured — and byte-level BPE trained live in your browser with the same algorithm GPT-2 used."
};

export default function RootLayout({children}: {children: React.ReactNode}) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
