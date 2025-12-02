# BenchMonitor

BenchMonitor helps you keep track of the latest performance numbers reported for an NLP benchmark:

1. Find the benchmark's original paper on Semantic Scholar.
2. Read the paper (prefers the PDF text) and let an LLM determine the canonical evaluation metrics.
3. Enumerate citing papers via the Semantic Scholar Graph API, fetch their text, and ask the LLM whether they report results for the benchmark.
4. Capture any reported metric values along with alternative metrics or notable notes in a Markdown table.

## Getting Started

```bash
pip install -e .
export OPENAI_API_KEY=...
export SEMANTIC_SCHOLAR_API_KEY=... # You can get one at https://www.semanticscholar.org/product/api
benchmonitor track "SuperGLUE" --max-citations 15 --model gpt-4o-mini
# Shortcut: `benchmonitor "SuperGLUE"` also works (the `track` subcommand is optional).
# Attach benchmark PDFs directly via OpenAI Responses:
# benchmonitor track "HybridQA" --use-responses
```

You can optionally copy `.env.example` to `.env` to pre-load credentials plus any LLM parameters:

Environment knobs:

| Variable | Purpose |
| --- | --- |
| `SEMANTIC_SCHOLAR_API_KEY` | Your semantic scholar API key. You can get one at https://www.semanticscholar.org/product/api. |
| `BENCHMONITOR_LLM_MODEL` | Default chat model if `--model` is omitted (fallback: `gpt-4o-mini`). |
| `BENCHMONITOR_LLM_TEMPERATURE` | Float temperature passed to the chat model (defaults to `0`). |
| `BENCHMONITOR_LLM_PROVIDER` | `openai` (default) or `azure`. |
| `AZURE_OPENAI_API_KEY` | Required when provider is `azure`. |
| `AZURE_OPENAI_ENDPOINT` | Your Azure OpenAI resource endpoint. |
| `AZURE_OPENAI_DEPLOYMENT` | Deployment name (or set `BENCHMONITOR_LLM_MODEL`). |
| `AZURE_OPENAI_API_VERSION` | API version string for Azure OpenAI. |
| `BENCHMONITOR_USE_RESPONSES` | Set to `1` to enable the OpenAI Responses API with PDF attachments. |
| `BENCHMONITOR_CITATION_WORKERS` | Number of threads used to analyze citing papers in parallel (default `3`). |

The Markdown table written to stdout lists all benchmark metrics (columns) and fills in any reported values; alternative metrics or extra commentary is preserved in the final columns so you can build a running leaderboard.


### Choosing the Benchmark Paper

Each run pauses after the Semantic Scholar search to let you pick the original benchmark paper. The CLI shows the top results in a Rich table (10 per page by default) and prompts:

- Press `Enter` to accept candidate #1.
- Type a number to pick another candidate from the table.
- Type `m` to fetch 10 more results, or `q` to exit.

Flags:

- `--paper-limit`: change how many papers appear per page (default 10).
- `--paper-id`: skip search entirely by providing a specific Semantic Scholar `paperId`.
- `--auto-select`: bypass the prompt and auto-pick the top result (useful for scripting).

## Interactive Progress Output

The CLI streams progress using Rich:

- Prints the benchmark paper selected and its venue/link.
- Displays the extracted metric schema as a table before scanning citations.
- Announces how many citing papers will be inspected, then announces each citation as it finishes (in parallel), noting skips or successes.
- Shows an updated leaderboard table whenever a citing paper contributes new numbers, and again at completion.

Use `--max-citations` if you want to limit how many of these updates appear.

## PDF Attachments

BenchMonitor no longer parses PDFs itself. When you run the tracker with `--use-responses` (or set `BENCHMONITOR_USE_RESPONSES=1`), it switches to the OpenAI Responses API and attaches each `openAccessPdf` URL as an `input_file` block. The LLM can then read tables and figures directly from the source PDF without any preprocessing. If you omit `--use-responses`, the tracker falls back to the abstract-only chat pipeline for compatibility (no attachments). Currently the Responses mode requires the standard OpenAI API; Azure OpenAI is supported only in the chat/abstract path.

## Testing

```bash
pip install -e .[dev]
pytest
```
