# refcheck-mcp

[![CI](https://github.com/ashrafbadalof/refcheck-mcp/actions/workflows/ci.yml/badge.svg)](https://github.com/ashrafbadalof/refcheck-mcp/actions/workflows/ci.yml)

An MCP server that lets Claude (or any MCP client) check whether the **references in a text are
real and correctly cited**. Paste an essay or an AI-written answer; Claude extracts each reference,
this server looks it up in Crossref and arXiv, and you get a verdict per reference: real, real but
with wrong details, or not found (likely fabricated).

![Demo: checking a reference list in Claude](docs/demo.gif)

## Why

Language models invent citations that look real, and they also get real ones slightly wrong
(year, authors, DOI). Asking the model "is this real?" only tests its memory. This server answers
from the actual records, with deterministic code, so the same input always gives the same verdict
and the result can be measured.

## How it works

```
 Claude (client)                         refcheck-mcp (this server)
 ───────────────                         ──────────────────────────
 reads the text, extracts               verify_reference(title, authors, year, doi)
 title / authors / year / DOI  ──MCP──►    1. DOI given?  look it up (arXiv DOIs go to arXiv)
 for each reference                        2. search Crossref; stop early if verified
                                           3. search arXiv
 writes the report  ◄──────────────────    4. compare fields -> verdict + exact mismatches
```

**Division of labour:** the model does the language work (finding references in messy text);
the server does the checking with plain code (fuzzy title matching, author family names and
initials, year tolerance). No LLM calls on the server, no API keys.

## Install

Needs [uv](https://docs.astral.sh/uv/) (or see "From source" below).

**Claude Code** (all projects):

```bash
claude mcp add --scope user refcheck -- uvx --from git+https://github.com/ashrafbadalof/refcheck-mcp refcheck-mcp
```

**Claude Desktop, Cursor and other clients:** add this to the client's MCP config
(Claude Desktop: Settings → Developer → Edit Config; Cursor: `.cursor/mcp.json`):

```json
{
  "mcpServers": {
    "refcheck": {
      "command": "uvx",
      "args": ["--from", "git+https://github.com/ashrafbadalof/refcheck-mcp", "refcheck-mcp"]
    }
  }
}
```

Optional: set `CROSSREF_MAILTO=you@example.org` in the server's environment to use Crossref's
"polite pool" (see `.env.example`).

Then ask, for example: *"Is this reference real: LeCun, Bengio, Hinton (2019). Deep learning.
Nature."* Claude should answer that the paper exists but the year is 2015.

**From source:**

```bash
git clone https://github.com/ashrafbadalof/refcheck-mcp && cd refcheck-mcp
python -m venv .venv && .venv/Scripts/activate      # Windows; on macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
cp .mcp.json.example .mcp.json                       # then put your own path to the venv's python in it
```

## Evaluation

`evals/run_eval.py` calls the same `Verifier.verify` that the MCP tool uses, on a hand-made test
set, and grades the verdicts with plain code. No LLM, no API cost; HTTP answers are cached on
disk so reruns take about a second.

**Test set** (`evals/references.jsonl`, 60 references):
- **30 real**: each checked by hand against the arXiv/Crossref record.
- **30 broken**: wrong year (5), wrong author (5), slightly altered title (5), DOI that does not
  exist (4), DOI of a different paper (3), fully invented (8). Several are deliberately hard,
  e.g. invented titles with real authors from the field.
- **10 held out** (5 real, 5 broken), not looked at until the tool was tuned on the other 50.

**Results:**

| Step | Dev (50) | Holdout (10) | Broken flagged | False alarms |
|---|---|---|---|---|
| Baseline | 45/50 | – | 23/25 | 1/25 |
| Keep version numbers whole in arXiv queries ("Qwen2.5") | 47/50 | – | 23/25 | 0/25 |
| Compare first initials; flag added/removed title words | 49/50 | **8/10** (first look) | 25/25 | 0/25 |
| Crossref: paper types only, first author as its own field, retries | 50/50 | 10/10 (no longer clean) | 30/30 | 0/30 |

**The honest number is the first holdout run: 8/10.** Everything after that was fixed with
knowledge of the holdout, so the final 60/60 is a measure of the test set, not of real-world
accuracy.

## What went wrong

- **The holdout found a problem the dev set never showed.** Crossref's relevance ranking put
  look-alike records first: five "Faculty Opinions recommendation of ..." review records for
  AlphaFold, and for Ajzen's 1991 article a questionnaire dataset and four book chapters with
  near-identical titles, including a 2012 chapter by Ajzen with exactly the same title. The tool only
  read the top 5, so it either found nothing or matched the wrong record ("year: cited 1991,
  actual 2012"). Fix: search only paper record types, read 10 results, and send just the first
  author, in Crossref's author field.
- **Mixing all cited authors into the search query hurt.** A wrong co-author ("D. Baker" on the
  AlphaFold paper) is exactly the error we want to detect, but in the query it pushed the real
  paper out of the results.
- **My own answer key had a mistake.** One broken case claimed that David Silver is not an
  AlphaFold author. He is (author 29 of 34). The tool exposed it once the paper was found.
- **Family names are not enough.** "Yuheng Li" matched "Chunyuan Li". Now first initials must
  agree when both sides have them. Side effect: nicknames ("Bill" vs "William") would be flagged.
- **Overall similarity misses small edits in long titles.** "... in large *vision-*language
  models" scored 95/100 against the real title, which counted as "same". Titles are now also
  compared word by word, ignoring filler words, spelling variants (behaviour/behavior) and
  joined words (pre-training/pretraining).
- **arXiv indexes "Qwen2.5" as one word.** Splitting it into "qwen2" + "5" made a real paper
  `not_found` (the only false alarm in the baseline).
- **Transient Crossref failures** appeared during bursts of uncached requests; requests are now
  retried after 1 s and 2 s.
- **The eval checks verdicts, not which record was matched.** "Language models are *zero*-shot
  learners" (GPT-3 with an altered title) gets the right verdict, but is matched to a different
  real paper with that title (FLAN).

## Limitations and future work

- Only Crossref and arXiv: books, websites, court cases, and many non-English or medical sources
  are out of scope (they may come back `not_found`). OpenAlex would be the next source.
- It checks that a reference exists and is cited correctly, **not** that the paper supports the
  claim it is cited for.
- The verdict depends on the client model extracting fields correctly.
- The test set is small, ML-heavy, and its broken cases are synthetic.
- arXiv asks for one request every 3 seconds, so long reference lists take a while.
- Runs locally over stdio; a hosted (HTTP) version would make it usable from claude.ai and phones.

## Development

```bash
pytest -q                                   # 96 tests, offline (fake HTTP via httpx.MockTransport)
ruff check . && ruff format --check .
python evals/run_eval.py --split dev        # or: --split holdout, --refresh (empty the cache)
```

```
src/refcheck_mcp/
  server.py        MCP layer: 3 tools + 1 prompt, thin on purpose
  verifier.py      which source to ask, in what order, when to stop
  matching.py      pure functions: normalise, compare, decide the verdict
  sources/         Crossref and arXiv clients (know nothing about MCP)
  transports.py    httpx layers: cache -> retry -> rate limit -> network
  models.py        Paper / Author records, DOI helpers
  config.py        settings from the environment
evals/             test set and eval script
tests/             unit tests and in-process MCP tests
```