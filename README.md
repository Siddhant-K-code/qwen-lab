# qwen-lab

Five experiments on [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), served by vLLM on one rented NVIDIA RTX PRO 6000 (96 GB). Each one starts from something people argued about in the model's first week.

Write-up: [Nine strange things Qwen4 did on one rented GPU](https://siddhantkhare.com/writing/nine-strange-things-qwen4-did) Full numbers: [REPORT.md](REPORT.md).

![After an echo of its earlier reasoning, Qwen4 polls again 98% of the time](results/charts/polling-echo.png)

## What it found

| | Question | Answer |
|---|---|---|
| B | Why does Qwen4 keep polling a background task it was told to wait for ([QwenLM/Qwen4#16](https://github.com/QwenLM/Qwen4/issues/16))? | Its new reasoning copies the last turn's "I should wait... let me just check once" (281 of 360 replies, word for word), and after an echo it polls 98% of the time. One reminder line at the end of the context brings waiting from 19% to 99%. |
| A | Does reasoning effort change Qwen4 as the model behind Claude Code? | No clear effect: off, low, high and xhigh recover 18%, 11%, 9% and 23% of the hidden fix tests, with overlapping intervals. Whether Qwen4 thinks at all follows the session's history, not the effort setting. |
| C | Do Qwen4's experts specialise? | Two experts fire on maths in any notation and a third only on LaTeX maths. One German word switches the German expert on for the rest of an English paragraph. Japanese, German and Hindi have 16 to 24 strong specialists each; Chinese and English have 1 and 2. |
| D | Is greedy decoding repeatable at long context, and can the model combine many scattered facts? | Not past 2K tokens: the sparse-attention top-k kernel returns the chosen blocks in a different order every run and breaks ties differently, so the same prompt gives five different answers in five runs. Sorting the blocks and breaking ties by block id makes two cold runs bit-identical at every position. The model lists 1,024 scattered facts but cannot count them. |
| E | How far do FP8 weights and FP8 or NVFP4 KV caches move the output? | Perplexity cannot tell the configs apart. A 4-bit KV cache alone moves the output nearly as far as FP8 weights alone, the two together do not add up, and Chinese pays the most for every shortcut. At 32K the indexer's run-to-run noise is three quarters of the recipe's distance from BF16. |

## B: the polling loop

`polling/run_polling.py` runs Suaroman's reproduction from the issue unmodified (`polling/fetch_synthetic.sh` downloads it) and adds reasoning effort as an axis: none, low, high and xhigh, 20 samples per point, with and without the earlier reasoning in the history. Then a one-line nudge at the end of the context, as a user or system message.

![Yield rate by number of earlier checks](results/charts/polling-curve.png)

## A: Qwen4 behind Claude Code

Same five closed [agent-trace](https://github.com/Siddhant-K-code/agent-trace) issues and grading as [ergo-routing](https://github.com/Siddhant-K-code/ergo-routing): Claude Code works at the fix commit's parent in a repository with no remote, then the fix commit's own tests, which it never sees, are copied in and run. Four efforts, three seeds per issue, 60 runs. The score is **fix tests recovered**: of the hidden tests that fail before the fix, the share a run makes pass. An agent that changes nothing already passes 80% to 97% of the hidden tests.

![Fix tests recovered by arm](results/charts/agentic-recovered.png)

Claude Code sends `output_config.effort: high` on every request, and vLLM's `/v1/messages` lets it override `chat_template_kwargs.reasoning_effort`. `agentic/effort_proxy.py` strips it, so each arm runs at its own effort. Without the proxy, every arm runs at high, and there is no way to turn thinking off from Claude Code.

`agentic/effort_replay.py` cuts real sessions at three depths and replays each prefix at three efforts, with and without the earlier thinking. With the thinking removed, the model almost never thinks (5 of 108 replies); with it kept, effort barely matters.

![Replaying sessions with and without their earlier thinking](results/charts/effort-replay.png)

## C: expert routing

vLLM's `--enable-return-routed-experts` returns the 8 of 256 experts each prompt token picks in all 40 layers. `routing/collect.py` sends each text on its own, so nothing carries over. `routing/texts.py` holds eight 2,048-token domains (the Moon on Wikipedia in five languages, Python, LaTeX maths, JSON tool calls) and probes that hold the meaning fixed and change the form. The maths, code, Hindi and JSON probes are the ones used for Ergo, so the two models compare probe for probe.

![The German expert switches on at the first German word](results/charts/routing-switch.png)

| Expert | Probe | Share of tokens |
|---|---|---|
| Layer 20, expert 253 | Five maths identities in LaTeX / Unicode / English words / Python | 81% / 86% / 88% / 78% |
| Layer 24, expert 45 | Same identities | 76% / 83% / 84% / 79% |
| Layer 37, expert 225 | Same identities / LaTeX with no maths | 95% / 0% / 0% / 0% / 3% |
| Layer 39, expert 25 | English Moon paragraph / with four German words / German | 0% / 81% / 100% |
| Layer 38, expert 252 | Hindi, Marathi, Nepali in Devanagari / Hindi in Latin letters | 100% / 50% |
| Layer 29, expert 234 | Python source / maths in Python / JavaScript, Go, Rust | 97% / 51% / 0% |
| Layer 21, expert 148 | JSON tool calls / JSON config | 64% / 3% |

"Share of tokens" is the share of a probe's tokens whose top 8 at that layer include the expert. A random router would give 8/256 = 3.1%. Numbers are for FP8 weights with a BF16 KV cache; FP8 and NVFP4 KV caches move them by at most a point.

![Maths, LaTeX and Devanagari experts across the probes](results/charts/routing-probe.png)

## D: determinism and aggregation

Every fourth layer is full attention with Qwen Sparse Attention: an indexer scores the context in blocks of 4 tokens and each query reads its top 512 blocks (2,048 tokens). `indexer/determinism.py` sends the same greedy request five times. At 1K the answer is identical every time; from 4K up every run differs, usually within the first few tokens.

![Distinct outputs out of five greedy runs, by prompt length and top-k version](results/charts/indexer-determinism.png)

Two runs of the same prompt-logprob request are bit-identical through position 2,051 and differ from 2,052 on, the first position where the indexer must drop a block. `indexer/topk_repeat.py` calls vLLM's top-k directly: past 512 blocks it returns the right set in a different order every run, and when scores tie at the cutoff (common, since a block's score is a sum of ReLUs) the set changes too. Two drop-in replacements, each appended to vLLM's indexer module by `run_servers.sh`:

| | Two cold 32K runs: positions bit-identical | Greedy, distinct outputs of 5 at 4K / 32K / 128K |
|---|---|---|
| vLLM's kernel | 6.3% / 8.5% | 5 / 5 / 5 |
| `indexer/sorted_topk.py`: kernel, then sort each row | 32.4% / 47.5% | 2 / 2 / 2 |
| `indexer/stable_topk.py`: stable sort, lower block id wins ties | 100% / 100% | 2 / 2 / 2 |

The remaining 2 is always the first run, computed from scratch, against four identical runs read from the prefix cache. Neither patch moves perplexity or KLD against BF16. `stable_topk.py` is slower than the kernel; it is a test, not a fix. vLLM's batch-invariant mode refuses to start this model (no batch-invariant kernel for its linear-attention layers).

`indexer/aggregate.py` plants up to 1,024 locker codes in a 32K or 128K Wikipedia document and asks for the highest code, the full list and the count. It finds the highest code 84 times out of 90 and lists 97 to 100% of 1,024 facts at 32K, but counts 1,024 right once in 9 tries; the worst guesses come in the shortest replies.

![Aggregation across a long document](results/charts/indexer-aggregate.png)

## E: quantisation

`kld/collect_logprobs.py` scores the same fixed token windows (English, Chinese, LaTeX maths and Python at 2K; English and Python at 32K) under each config with `prompt_logprobs=20`, and `kld/compare.py` measures KL divergence and top-token changes against BF16 weights with a BF16 KV cache. Reruns of the same config give the noise floor.

![Distance from BF16 by config, with reruns as noise floors](results/charts/kld.png)

| Config | Mean KLD, 2K / 32K | Top token changes, 2K / 32K |
|---|---|---|
| BF16 weights, NVFP4 KV cache | 0.0202 / 0.0149 | 5.0% / 4.0% |
| FP8 weights, BF16 KV cache | 0.0244 / 0.0184 | 5.8% / 4.5% |
| FP8 weights, FP8 KV cache | 0.0250 / 0.0189 | 5.6% / 4.5% |
| FP8 weights, NVFP4 KV cache (recipe) | 0.0288 / 0.0218 | 6.0% / 4.9% |
| Recipe rerun | 0 / 0.0165 | 0% / 4.1% |
| Recipe rerun, stable top-k | 0 / 0 | 0% / 0% |

Every config's perplexity is within 1.3% of BF16, in both directions. At 2K, Chinese changes its top token 11 to 13% of the time, English 5.5 to 7.5%, maths and Python about 2%. Binned by the gap between BF16's top two tokens (`kld/flip_by_margin.py`), Chinese still changes more often than English at every gap and in every config.

![Top-token changes by text](results/charts/kld-by-text.png)

## Files

| File | What it does |
|---|---|
| `box/serve.sh` | Starts the vLLM container on the GPU box: the recipe flags for RTX PRO 6000, NVFP4 KV cache, MTP, prefix caching, `--language-model-only`. Environment variables pick the checkpoint, KV dtype and extra flags. |
| `run_servers.sh` | Runs on the laptop. Restarts the box's server in each configuration over SSH and runs the C, D and E collectors against it. |
| `polling/` | Experiment B. `fetch_synthetic.sh` downloads the reproduction from QwenLM/Qwen4#16, `run_polling.py` adds the effort and history axes and the nudge, `run_B.sh` runs the matrix. |
| `agentic/` | Experiment A. `effort_proxy.py` pins each arm's effort and logs every request; `run_task.sh` runs one task and grades it; `run_arms.sh` runs arms in sequence; `real_lib.sh` and `real-*/` hold each issue's base and fix commits and hidden tests; `noop_floor.sh` grades with no agent; `effort_replay.py` is the history replay; `recover_transcripts.py` finds transcripts for runs killed at the time limit. |
| `analyze_A.py`, `bg_polls.py`, `charts_effort.py` | Turn A's runs and proxy log into `results/agentic-summary.*`, count background-task polls, and draw the effort charts. |
| `routing/` | Experiment C. `texts.py` builds the domains and probes, `collect.py` records the routes. |
| `indexer/` | Experiment D. `determinism.py` repeats one greedy request, `aggregate.py` plants N facts in a long document and asks for their count, maximum and list, `hay.py` builds the Wikipedia haystack. `topk_repeat.py` calls vLLM's QSA top-k on fixed scores and checks the set and order; `sorted_topk.py` and `stable_topk.py` are the two replacements, appended to vLLM's indexer module inside the container. |
| `kld/` | Experiment E. `collect_logprobs.py` records top-K prompt logprobs on fixed token windows, `compare.py` computes KL divergence and top-1 agreement against a reference config, `flip_by_margin.py` bins top-token changes by BF16's top-two gap. |
| `charts_B.py` to `charts_E.py`, `house.py`, `styles/theme.json` | Draw `results/charts/`. Colours, fonts and sizes live in `theme.json`. |

## Run it

Tested on one RTX PRO 6000 Blackwell Workstation (96 GB, driver 580) with 70 GB of host RAM, on a CloudRift VM, with `vllm/vllm-openai:qwen4`.

On the box:

```bash
uvx --from "huggingface_hub[hf_xet]" hf download Qwen/Qwen4-35B-A3B-FP8 --local-dir /data/models/Qwen4-35B-A3B-FP8
cp box/serve.sh /data/serve.sh && chmod +x /data/serve.sh
/data/serve.sh                      # FP8, NVFP4 KV cache, MTP; port 8000
```

On the laptop, with an SSH alias for the box and a tunnel from `localhost:18000` to the box's port 8000:

```bash
./polling/fetch_synthetic.sh && URL=http://127.0.0.1:18000 ./polling/run_B.sh
uv run -q --with aiohttp python agentic/effort_proxy.py --upstream http://127.0.0.1:18000 --port 4100 --log results/proxy.jsonl &
agentic/run_arms.sh qwen4-xhigh 3 real-149-hooks-pending-call-ids real-576-hook-result-json   # and so on
Q4_SSH_HOST=<alias> ./run_servers.sh D-default D-aggregate D-sorted D-stable E-fp8-nvfp4 E-fp8-fp8 E-fp8-auto D-stable-lp
```

Charts:

```bash
uv run --with matplotlib --with numpy python charts_C.py --fonts fonts/   # and charts_B, charts_D, charts_E
```

`fonts/` holds [Source Sans 3](https://github.com/adobe-fonts/source-sans) and [DejaVu Sans Mono](https://dejavu-fonts.github.io/); download them, they are not committed. Wikipedia text is fetched at run time and not committed. The agent transcripts (except one sample run in `results/agentic/qwen4-xhigh/`), the per-token routes and the raw logprobs are not committed either; the scripts regenerate them. Local paths in the sample run are replaced with `~` and `/tmp`.

## Limits

- Small samples: 20 replies per polling point, three seeds per issue behind Claude Code, three seeds per aggregation cell.
- One card, one vLLM build, one serving recipe. Another stack may template the history differently. The top-k test covers the one kernel this GPU runs.
- The polling test is one synthetic conversation from one bug report.
- agent-trace is public, so Qwen4 may have seen these fixes in training.
- Routing covers prefill only, and one article per language.
- E uses one window per text at 2K and two at 32K, and the KLD is over the top 20 tokens plus a tail bucket. The BF16 runs also used a shorter maximum length, fewer sequences and the n-gram table on disk.
- D does not find where a cold prefill and a prefix-cache hit part ways past 2K tokens.

## License

The code in this repository is under the [MIT License](LICENSE). Qwen4's weights are not included. They are on Hugging Face at [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), under the Apache 2.0 license. `synthetic.py` is Suaroman's, from [QwenLM/Qwen4#16](https://github.com/QwenLM/Qwen4/issues/16); it is downloaded, not committed.
