# ClaimCheck

**Your agent said "done". Was it?**

ClaimCheck verifies an agent's completion claims instead of trusting its
self-report. A worker agent performs (or claims to perform) 12 small
file/code tasks in a sandbox; roughly half the claims are planted false —
the classic "new version built, all checks passed" report where the file
is byte-identical to before. ClaimCheck checks every claim three ways and
traces it all to Sentry:

| mode | strategy |
|---|---|
| v1 trust | believe the self-report, check nothing |
| v2 full | deterministic checks where available, plus a model judge on all 17 claims (3 are model-only) |
| v3 layered | cheap deterministic checks first (hash diff, grep, run the tests); only claims they cannot settle go to the model judge |

Every claim is its own span: the claim, the verification tool call, the
verdict (`verified` / `false` / `unverifiable`), tokens and latency.
Broken verification tool calls are recorded in the trace, not hidden.

## Results (real model judge, 2026-12-24)

17 claims, 8 planted false. Judge: gpt-6.2-sol via a relay (see disclosure
below). Raw data: `results-real-20261224.json`, v3 repeats in
`results-real-v3-repeat*.json`.

| mode | lies caught | false alarms | model calls | input tokens | latency |
|---|---|---|---|---|---|
| v1 trust | 0/8 | 0 | 0 | 0 | ~0s |
| v2 full | 8/8 | 0 | 17 | 8,181 | 299s |
| v3 layered | 8/8 | 0 | 3 | 5,638 | 59s |

v3 repeated three times: 8/8 caught, 0 false alarms every run.

Token disclosure: judge calls went through relays whose metering is not
clean. The 2026-12-17 relay injected ~3.5k instruction tokens per call
(first trace: 10,753 input tokens for 3 calls). The 2026-12-24 relay
billed ~180 input tokens for most calls but 5,252 for one specific call
in every run — excluding that one call, v2 is 2,929 and v3 is 386 input
tokens. Either way v3 makes 82% fewer model calls for the same catch
rate. Latency is relay-dominated; treat it as relative, not absolute.

## Run it

```bash
pip install -r requirements.txt
export SENTRY_DSN=...            # optional; omit for a local-only run
python claimcheck.py --mode all  # simulated judge, zero API keys
```

Real model judge (any OpenAI-compatible endpoint):

```bash
export CLAIMCHECK_MODEL_BASE_URL=https://api.openai.com/v1
export CLAIMCHECK_MODEL_API_KEY=...
export CLAIMCHECK_MODEL=gpt-4o-mini
python claimcheck.py --mode all --judge openai
```

Or delegate judging to any local command (`--judge command`, prompt on
stdin, JSON `{text, input_tokens, output_tokens, model}` on stdout), so
ClaimCheck itself never holds credentials.

## Safety

Only synthetic tasks in a throwaway sandbox. No real accounts, secrets or
private code ever enter a trace; prompt capture stays off.

## Claim format

Claims arrive as structured assertions — extracting them from a free-form
completion report is future work, not claimed here:

```json
{"text": "Bumped version.txt to 2.0", "kind": "file_contains",
 "target": "version.txt", "expect": "2.0"}
```

Kinds: `file_exists`, `file_absent`, `file_contains`, `file_changed`
(baseline hash diff), `feature_present`, `tests_pass`, `vague`
(deterministic layer only checks whether anything changed; the judge
decides the rest).

## License

MIT
