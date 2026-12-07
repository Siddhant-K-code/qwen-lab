# Qwen4-35B-A3B on one RTX PRO 6000: report

Date: 7 Dec 2026. Box: CloudRift VM, 1x NVIDIA RTX PRO 6000 Blackwell Workstation (96 GB, sm_120, driver 580.159.03), 7 CPUs, 70 GB RAM. Model: [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), official FP8 checkpoint, served by vLLM (`vllm/vllm-openai:qwen4`) with NVFP4 KV cache, one MTP draft layer, prefix caching and `--language-model-only`. vLLM keeps the 20B-parameter n-gram embedding table in host shared memory and the rest on the GPU: 36.1 GiB on the GPU for FP8 and 66.1 GiB for BF16 (from the safetensors headers, plus a 0.8 to 1.6 GiB MTP layer). The table took 33.3 GiB of host memory with FP8 and 64 GiB with BF16, which does not fit in 70 GB next to everything else, so the BF16 runs read table rows from disk instead (`--engram-config.disk_offload true`).

Five experiments, each picked from what people were arguing about in the first days after release:

| | Question | Status |
|---|---|---|
| A | Does reasoning effort change how Qwen4 works as the model behind Claude Code? | done |
| B | Why does Qwen4 keep polling a background task it was told to wait for (QwenLM/Qwen4#16)? | done |
| C | Do Qwen4's experts specialise by subject, like Ergo's maths expert? | done |
| D | Is the sparse-attention indexer deterministic, and does aggregation change it? | done |
| E | How much does FP8 weights or an NVFP4 KV cache move the output distribution? | done |

## B: the polling loop, and the echo behind it

[QwenLM/Qwen4#16](https://github.com/QwenLM/Qwen4/issues/16) reports that in a long agent session Qwen4 keeps calling a status tool for a background job instead of waiting for the notification it was told to expect. Suaroman posted a stdlib-only reproduction (`synthetic.py`): a conversation that starts a background render, then K earlier status checks, then asks the model what to do next. A reply that waits counts as a yield; another status call counts as a poll.

`polling/run_polling.py` runs that script unmodified (`fetch_synthetic.sh` downloads it from the issue) and adds one axis: `chat_template_kwargs.reasoning_effort`, at none, low, high and xhigh. Each K in {0, 1, 2, 5, 10, 25, 50, 100} gets 20 samples per effort, with and without the model's earlier reasoning kept in the history. Then a one-line nudge ("the render will notify you; do not poll") goes at the end of the context, as a user or a system message, at K = 10 and 50.

What it found (`results/polling-summary.json`, `results/charts/polling-*.png`):

- **Every check makes the next more likely.** At K = 0 the model yields 75 to 100% of the time. By K = 25 it yields 0 to 5% at every effort except one cell. Thinking harder does not help: with the earlier reasoning kept, K = 5 yields 20% at low, 30% at high and 5% at xhigh.
- **The echo.** With the earlier reasoning kept in the history, the model's new thinking copies the previous turn's reasoning: "The render is running in the background. I should wait for the task notification instead of polling. Let me just check the progress once." In 283 of 360 replies at low, high and xhigh with K >= 2 the new reasoning repeats it, 281 of them word for word. After an echo it polls again in 98% of replies; without an echo it yields 60% of the time. The reasoning says "wait" and the action is "poll", and the model learns the action.
- **No reasoning, no echo.** At effort none there is no thinking to copy, and that arm holds out longest with reasoning in the history (65% yield at K = 25, 55% at K = 50, 15% at K = 100).
- **A nudge at the end fixes it.** No nudge: 46 of 240 replies yield (19%). A user-turn nudge: 238 of 240 (99%). A system-message nudge: 236 of 240 (98%).

## A: Qwen4 behind Claude Code, at four reasoning efforts

Same tasks and grading as the Ergo study: five closed [agent-trace](https://github.com/Siddhant-K-code/agent-trace) issues. Claude Code works at the fix commit's parent in a fresh repository with no remote; then the fix commit's own tests, which the agent never sees, are copied in and run. Arms: Qwen4 at off, low, high and xhigh, three seeds per issue, eight runs at a time against the one server. Claude Code reaches vLLM's Anthropic-compatible `/v1/messages` through `agentic/effort_proxy.py`, which maps the model name (`qwen4-high`, ...) onto `chat_template_kwargs.reasoning_effort` and logs every request. The Ergo-on-Bedrock and Sonnet runs from 2 Dec are the comparison.

Two harness problems cost two full matrices before the one reported here.

**Claude Code's effort overrides the proxy's.** Claude Code 2.1.330 sends `output_config: {"effort": "high"}` on every request. vLLM's `/v1/messages` maps that onto the chat template's `reasoning_effort` and it wins over `chat_template_kwargs`, so the first matrix ran every arm at high. The proxy now removes `output_config` and `thinking` before forwarding and logs the value it removed. Replaying a captured Claude Code request through the fixed proxy: off gives no thinking in 3 of 3, low 5 to 9K characters, high 8 to 15K (`results/effort-fixcheck.jsonl`). Claude Code never sends `off`, so without the proxy there is no way to run Qwen4 without thinking from Claude Code. The Ergo study is not affected: LiteLLM sends Bedrock the arm's own `reasoning.effort` (checked by replaying the same request through LiteLLM 1.112.0; `results/prefix-allhigh/README.md`).

**The tunnel dropped.** In the second matrix the SSH tunnel to the box died about five minutes in; the server kept running, and 59 of 60 runs ended on Claude Code's API error after three minutes (`results/failed-tunnel/README.md`). The tunnel now runs in its own reconnect loop, the proxy retries refused connections for five minutes and logs every failure, and `analyze_A.py` drops any run that ended on an API error.

**The grading floor.** Those failed runs still scored 80 to 97% of the hidden tests, because the fix commits add a few tests to files that already have many. `agentic/noop_floor.sh` grades each issue with no agent at all:

| | #149 | #576 | #578 | #566 | #564 |
|---|---|---|---|---|---|
| Hidden tests passing before any change | 32 of 36 (89%) | 83 of 104 (80%) | 158 of 172 (92%) | 151 of 156 (97%) | 202 of 218 (93%) |

So the headline number here is **fix tests recovered**: of the tests that fail on the parent commit, the share a run makes pass. On that scale the Ergo study's Sonnet runs, 95% of hidden tests, recover 25% of the fix tests; Ergo's 93% recovers 21%.

**Limits differ from the Ergo study.** This matrix stops a run at 100 turns (`--max-turns 100`) and kills it after 30 minutes (`RUN_TIMEOUT_S`). The Ergo study had neither limit: two Ergo runs took 107 and 109 turns, and one Sonnet run took 34 minutes. A stopped or killed run is still graded on whatever it left in the tree, so a capped Qwen run may have recovered more given more turns. Claude Code writes no result file when it is killed; `run_task.sh` now falls back to the session ID that the agent-strace hooks recorded, and `agentic/recover_transcripts.py` did the same for the runs in this matrix.

### Results

60 runs, 15 per arm, none dropped for an API error (`results/agentic-summary.{json,md}`, `results/charts/agentic-*.png`). Intervals are 95% bootstrap intervals over runs.

| Arm | Runs | Fix tests recovered | Runs at half or more | Hidden-test share | Median turns | Stopped by a limit | Median input tokens | Median wall time | Requests with thinking |
|---|---|---|---|---|---|---|---|---|---|
| Qwen4 off | 15 | 18% (11 to 26) | 2 | 93% | 101 | 12 | 7.4M | 9 min | 0% |
| Qwen4 low | 15 | 11% (3 to 18) | 1 | 92% | 101 | 7 | 4.8M | 22 min | 77% |
| Qwen4 high | 15 | 9% (-1 to 21) | 1 | 91% | 99 | 6 | 8.3M | 21 min | 91% |
| Qwen4 xhigh | 15 | 23% (13 to 34) | 3 | 94% | 101 | 10 | 9.5M | 26 min | 73% |
| Ergo medium (2 Dec) | 4 | 21% (-11 to 60) | 1 | 93% | 100 | | 8.6M | 27 min | |
| Sonnet (2 Dec) | 15 | 25% (13 to 38) | 6 | 95% | 28 | | 1.0M | 10 min | |

"Stopped by a limit" counts runs that hit 100 turns or 30 minutes. No run passed every hidden test. Fix tests recovered per issue is in `results/agentic-summary.md`; a run below zero broke tests that passed on the parent commit.

- **Effort buys nothing clear.** xhigh (23%) and off (18%) lead, low (11%) and high (9%) trail, and every interval overlaps the next. Thinking off is the cheapest arm by far: 9 minutes median against 21 to 26.
- **Ergo-level on average, behind Sonnet on how far a run gets.** Qwen4 xhigh's mean sits next to Ergo medium's and Sonnet's. But Sonnet recovered half the fix tests or more in 6 of 15 runs; the best Qwen4 arm did it in 3. Sonnet also stopped on its own after a median 28 turns and 1.0M input tokens, where Qwen4, like Ergo, mostly worked until the 100-turn cap with five to ten times the tokens. With thinking off, 11 of 15 runs hit the cap.
- **History, not effort, decides whether Qwen4 thinks.** See below.
- **The polling loop shows up in real sessions, in a few runs.** Before a background task's notification arrived, Qwen4 checked on it 122 times across 51 tasks (2.4 per task); Sonnet checked 6 times across 10 tasks (0.6). The checks cluster: one low run on #564 checked 24 times, one xhigh run on #578 checked 20 times. 23 of the 122 checks ran `sleep` first (`results/bg-polls.json`, from `bg_polls.py`).
- **Two runs tried to look up the fix online; both were blocked.** A high run on #566 and a low run on #578 ran `curl` against the GitHub API for agent-trace's recent commits. Claude Code's permission check denied every call, and the repositories have no remote, so no run saw the fix.
- **A thinking run's share of no-thinking requests barely tracks its result.** Across the 45 thinking runs, the correlation between the two is -0.23; runs with under 20% no-thinking requests recovered 17% on average, the rest 9%. Weak, and three seeds per issue cannot separate it from the issues themselves.

**Whether Qwen4 thinks follows its history.** The proxy log records the thinking in every request's reply (`results/proxy.jsonl`, `charts_effort.py`). xhigh thinks less than low or high, not more:

| Effort | Requests | Median thinking per request | Requests with no thinking | Per run: median share with no thinking |
|---|---|---|---|---|
| low | 1,234 | 375 characters | 27% | 10% |
| high | 1,150 | 521 characters | 11% | 2% |
| xhigh | 1,496 | 283 characters | 30% | 37% |

Within a session, skipping thinking carries over at low and high. A request whose previous request had no thinking has none itself 67% (low) and 76% (high) of the time; after a request that thought, 11% and 1%. When fewer than 30% of earlier turns had no thinking, 1 to 3% of low and high requests skip it; when more than 60% had none, 76% (low) and 66% (high) do. At xhigh the link is weaker: 39% after a request with no thinking, 25% after one that thought. So xhigh sessions do not settle either way; 842 of its 1,417 main-thread requests (side requests excluded) sit in sessions where 30 to 60% of earlier turns had no thinking, and 42% of those skip it.

`agentic/effort_replay.py` tests this directly. It cuts two real sessions, one from the high arm and one from the xhigh arm, at about 12, 40 and 80 messages (ending on a tool result), and replays each prefix six times at low, high and xhigh, once as recorded and once with every earlier thinking block removed (`results/effort-replay.jsonl`, `results/charts/effort-replay.png`):

- With the earlier thinking removed, the model almost never thinks, at any effort: 5 of 108 replies.
- With it kept, effort barely matters. In the high session 4 to 6 of 6 replies think at every cut and every effort. In the xhigh session the 11-message cut thinks in none of 18 replies (its earlier turns had no thinking) and the 79-message cut in all 18. At 39 messages, where the history alternates, low thinks in 3 of 6, high in 2 and xhigh in 5.

So at a fixed history the effort setting moves little, and stripping the history's thinking stops it at every effort. This is experiment B's echo again, at the level of whether to think at all. Why xhigh's own sessions keep switching between thinking and not is not settled; six replies per cell is small.

**Caveats.** Three seeds per issue, so the intervals are wide. The laptop ran eight Claude Code sessions and their test suites at once; CPU contention slows tool calls and may have pushed some thinking runs past 30 minutes (timeouts: off 1, low 5, high 3, xhigh 6). The thinking arms are slower per turn, so the time limit cuts them more often than off. Four runs had three failed model requests each, retried by Claude Code. The Ergo study reported Sonnet's median as 26 turns; recounting the runs that a background-task notification resumed (`bg_polls.fixed_turns`) gives 28.

## C: expert routing

Qwen4-35B-A3B has 40 layers, each with 256 routed experts, and every token picks 8 of them per layer, so an expert that ignored content would see 3% of any text. `routing/collect.py` asks vLLM (`--enable-return-routed-experts`) for the experts each prompt token picked in every layer: each text goes to `/v1/completions` on its own as token ids with `max_tokens=1`, so nothing carries over between texts. Two kinds of text (`routing/texts.py`):

- **Eight domains, 2,048 tokens each:** the Wikipedia article on the Moon in English, German, Hindi, Japanese and Chinese; Python (the source of `argparse`); maths (the LaTeX inside the Fourier transform article's `<math>` tags); and JSON (200 synthetic agent tool calls).
- **Probes** that hold the meaning fixed and change the form: the same five identities in LaTeX, Unicode symbols, plain English and Python; LaTeX with no maths; one Moon paragraph in English, German, Hindi, Japanese and Chinese; the English paragraph with four words swapped for German or Chinese; Hindi in Devanagari and in Latin letters; Marathi and Nepali; JSON tool calls and a JSON config file; short programs in Python, JavaScript, Go and Rust.

`charts_C.py` calls an expert a specialist for a domain when at least half that domain's tokens go to it and at least 90% of its traffic across the eight domains comes from that one (`preference`). Numbers below use FP8 weights with a BF16 KV cache (`results/routing/summary.json`, `results/charts/routing-*.png`).

What it found:

- **Specialists exist for some languages and not others.** Japanese has 24 specialists, German 22, Python 18, Hindi 16. Chinese has 1 and English 2. The best for each: Japanese L39/E54 (99% of Japanese tokens, 96% preference), Hindi L38/E252 (100%), German L39/E25 (97%), Python L29/E234 (97%). The best English expert, L37/E18, reaches 63%; the best Chinese one, L37/E134, fires on 88% of the Chinese article but 3% of the Chinese probe paragraph. Qwen is trained mostly on Chinese and English; one reading is that those two run on the shared path and the other languages get dedicated experts on top. The domain maths has 95, but that text is LaTeX markup, and the probes show many of them read the markup.
- **The language specialists sit at the end.** How far apart the domains' expert choices are (mean Jensen-Shannon divergence) stays between 0.39 and 0.59 for layers 0 to 33, then rises to 0.65 to 0.71 for layers 34 to 39 (peak at 36). Japanese, German and Hindi's best experts are all in layers 38 and 39.
- **Languages share experts; code, maths and JSON keep their own.** Of each domain's 32 busiest experts per layer, two languages share 32 to 60% (Japanese and Chinese most, 60%); a language and Python, maths or JSON share 3 to 12%.
- **Two experts read maths in any notation, a third reads only LaTeX.** L20/E253 fires on 81% of the LaTeX identities, 86% of the Unicode ones, 88% of the plain-English ones and 78% of the Python ones; L24/E45 on 76, 83, 84 and 79%. Neither fires on LaTeX prose with no maths in it (0%). L37/E225 is the opposite: 95% on LaTeX maths and 0% on the same identities in any other notation, and only 3% on LaTeX without maths. So it reads LaTeX maths, not maths and not LaTeX. Ergo had one notation-free maths expert (L11/E179); Qwen4 has two. L7/E55 also fires on maths in every notation (66 to 88%) but leaks onto code (12 to 24% of Python, Go and Rust).
- **One German word switches on the German expert for the rest of the paragraph.** L39/E25 fires on 0% of the English Moon paragraph and on 100% of the German one. Swap four English words for German ("Satellit", "weil", "Gezeiten", "Jahrtausende") and it fires on 81% of the tokens: silent up to "Satell", on from the token that completes "Satellit", and on for nearly every English word after it (`results/charts/routing-switch.png`). The same happens with FP8 and NVFP4 KV caches (85% and 75%). Four Chinese words do not do this, because there is no Chinese expert to switch on: no language expert in the probe set fires on more than 3% of the Chinese paragraph itself. In the mixed paragraph the best Chinese expert, L37/E134, fires on 1% and Japanese's on 0%.
- **The Hindi expert reads the script.** L38/E252 fires on 100% of Hindi, Marathi and Nepali in Devanagari, and on 50% of Hindi written in Latin letters, scattered through it. Ergo's Hindi expert (L8/E56) was the reverse: 62% of Hindi in Devanagari, 68% in Latin letters, 7% of Marathi.
- **The Python expert reads Python, not code.** L29/E234 fires on 97% of `argparse`, 30% of a short Python program and 51% of the maths written in Python, and on 0% of JavaScript, Go and Rust.
- **The JSON expert reads tool calls.** L21/E148 fires on 64% of the tool-call JSON and 3% of a config file, and on 10 to 37% of ordinary prose, so it tracks agent tool-call structure rather than JSON.
- **Hindi costs 2.2 times as many tokens.** The Moon paragraph is 66 tokens in English, 88 in German, 72 in Japanese, 59 in Chinese and 142 in Hindi.
- **Quantisation swaps the router's weakest picks, more with depth.** Against BF16 weights with a BF16 KV cache, the share of token-layer pairs with the identical 8 experts is 57.0% for an NVFP4 KV cache alone, 53.8% for FP8 weights alone, 53.4% with an FP8 KV cache on top and 50.9% for the recipe (FP8 weights, NVFP4 KV cache); 91.0 to 92.1% of individual picks match. Layer 0 always matches; for the recipe the share with a different set climbs to 54% by layer 13 and stays between 52 and 67% from layer 19 on, with dips at layers 14 and 18 (`results/charts/routing-quant.png`). The swaps fall on the weak end of the router's ranking: for the recipe, the BF16 router's first pick goes missing 1.1% of the time, its fourth 3.2%, its seventh 17.1% and its eighth 34.7%, and every other config traces the same curve, at most four points lower.
- **The specialists are the same with BF16 weights.** Under BF16 the specialist counts are Japanese 25, German 22, Python 19, Hindi 16, JSON 3, English 1, Chinese 1 and maths 91. L20/E253 and L24/E45 still fire on maths in all four notations (76% or more each) and on 0% of LaTeX prose, L37/E225 still fires on 95% of LaTeX maths, 0% of the other notations and 3% of LaTeX prose, and L38/E252 (Hindi) and L39/E25 (German) still fire on 100% of their paragraphs.

**Caveats.** One article per language and one source per non-language domain; a specialist for "the Moon in German" and one for German are not separated here. The probes are short (59 to 512 tokens). Routing is from prefill only; generated tokens may route differently.

## D: indexer determinism

Every fourth Qwen4 layer is full attention, and each of those layers runs Qwen Sparse Attention (QSA): a small indexer compresses the keys into blocks of 4 tokens, scores them, and lets each query attend to its top 512 blocks (2,048 tokens). Until a query can see more than 512 blocks there is nothing to choose, so the selection only starts after about 2,048 tokens of context.

### Greedy decoding is not repeatable past 2K tokens

`indexer/determinism.py` sends the same request (a Wikipedia haystack, then "Summarise the document above in about 150 words.") five times at temperature 0 and effort none, first one after another, then all five at once, and compares the output token ids. Default server: FP8 weights, NVFP4 KV cache, MTP, prefix caching (`results/indexer/determinism.jsonl`).

| Prompt | One at a time: distinct outputs of 5 | First token that differs | All at once: distinct of 5 | First token that differs |
|---|---|---|---|---|
| 1K (1,062 tokens) | 1 | none | 4 | 21 |
| 4K | 5 | 11 | 5 | 36 |
| 32K | 5 | 2 | 5 | 0 |
| 128K | 5 | 2 | 5 | 1 |

One at a time, the 1K summary is token-identical all five times. From 4K up every run differs, usually in the first few tokens: at 128K the first run says the documents "span six major topics" and another says "five". Sent as a batch, outputs differ even at 1K, which is the ordinary batch effect (kernels that reduce in a different order for different batch shapes).

The E logprob data pins the one-at-a-time effect to the indexer. Experiment E scored the same fixed token windows twice on the same server (FP8 weights, NVFP4 KV cache, no MTP, prompt-logprob requests skip the prefix cache) as a noise floor (`results/kld/logprobs/fp8-nvfp4*.npz`):

- **Every 2,048-token window is bit-identical** between the two runs, at every position, for English, Python, Chinese and maths.
- **Both 32K windows are bit-identical through position 2,051, and differ from 2,052 on.** Over the whole window only 6.3% (English) and 8.5% (Python) of positions match exactly. The mean absolute change in the real token's logprob is 0.13 and 0.05, the largest 4.4 and 6.3, and the top token changes at 6.6% and 1.6% of positions.

Position 2,052's logprob comes from the query at 2,051, which sees 2,052 tokens: 513 blocks, the first time the indexer has to drop one. SGLang found the same boundary on an H200 ([sgl-project/sglang#55813](https://github.com/sgl-project/sglang/issues/55813), 6 Dec): positions before 2,051 always bit-identical, 6.7% identical at 32K, mean |Δlogprob| 0.15. They trace it to their top-k kernel, which writes the selected blocks in atomic arrival order; the sparse attention adds them up in that order, so the sum differs in the last bit, and MoE routing amplifies it. vLLM uses its own kernel, so the same symptom does not prove the same cause; the kernel test below checks it.

**The kernel test.** On this GPU (sm_120) vLLM's QSA top-k always runs `persistent_topk`: the flashinfer kernel needs SM100 and the cooperative one is switched off for the 120 family, so there is no other backend to try. `indexer/topk_repeat.py` calls the same `_topk` dispatch 20 times on fixed random scores, in prefill and decode shape (`results/indexer/topk_repeat.jsonl`):

| Visible blocks (tokens) | Runs 2 to 20 with run 1's set | Runs 2 to 20 with run 1's order |
|---|---|---|
| 256 (1,024) | 19 of 19 | 19 of 19 |
| 512 (2,048) | 19 of 19 | 19 of 19 |
| 513 (2,052) | 19 of 19 | 0 of 19 |
| 1,024 (4,096) | 19 of 19 | 0 of 19 |
| 8,192 (32,768) | 19 of 19 | 0 of 19 |
| 4,096, with ties at the cutoff | 0 of 19 | 0 of 19 |

Up to 512 blocks the kernel returns every block in ascending order. From 513 on it returns the right 512 blocks, but none of the other 19 runs matches run 1's order. Prefill and decode shapes give the same table. When scores tie at the cutoff (256 clear winners and 3,840 blocks tied for the last 256 places), even the set changes. Random fp32 scores almost never tie, but real indexer scores do: a block's score is the sum over heads of ReLU(q·k), so every block that all heads score below zero gets exactly 0.0.

**Sorting the selection fixes most of it.** `indexer/sorted_topk.py` is appended to vLLM's indexer module and wraps `_topk`: the kernel runs as before, then each row is sorted, valid block ids first and -1 padding after. The set stays the same and only the order changes. `run_servers.sh` mounts the patched file over the image's (steps D-sorted and D-sorted-lp):

| | Kernel order | Sorted | Stable (below) |
|---|---|---|---|
| 32K logprobs, first position that differs between two runs (English, Python) | 2,052, 2,052 | 10,603, 15,145 | none, none |
| 32K logprobs, positions bit-identical | 6.3%, 8.5% | 32.4%, 47.5% | 100%, 100% |
| Greedy, one at a time, distinct outputs of 5 (4K, 32K, 128K) | 5, 5, 5 | 2, 2, 2 | 2, 2, 2 |
| 32K perplexity (English, Python; two runs each) | 7.922 / 7.913, 1.299 / 1.297 | 7.917 / 7.910, 1.297 / 1.299 | 7.930 / 7.930, 1.298 / 1.298 |
| 32K mean KLD against BF16 (English, Python; first run) | 0.0238, 0.0198 | 0.0236, 0.0209 | 0.0236, 0.0197 |

The 2 in the greedy row is always the same split: run 1 against runs 2 to 5, which are token-identical to each other. Run 1 is the only one that computes the prompt from scratch; the others read it from the prefix cache, so their last prompt tokens run through different kernel shapes. With the kernel's order, the four cached runs all differ from each other too. Perplexity moves no more than it does between two runs, so sorting costs nothing in quality. Sent as a batch the outputs still differ, as at 1K.

That leaves a second, smaller effect in cold prefill past 10K tokens. The first differing position is a single token in the middle of a 2,048-token prefill chunk, not a chunk boundary, which fits a per-row event such as a tie at the 512-block cutoff rather than a kernel reducing a whole chunk in a different order.

**Breaking ties the same way every time fixes cold prefill.** `indexer/stable_topk.py` replaces the kernel with a plain PyTorch top-k: a stable descending sort, so on a tie the lower block id wins, then the chosen ids in ascending order. It is slower than the kernel, a test rather than a fix. With it, the E noise-floor pair is bit-identical at every position of both 32K windows, and the 2K windows match the kernel's runs exactly (step D-stable-lp, `results/kld/logprobs/stable-fp8-nvfp4*.npz`). So ties at the cutoff were the second source, and there is no third in a cold prefill. Quality does not move: the stable run's KLD against BF16 is the same as the kernel's, and its perplexity is within 0.1%.

Greedy decoding with the stable top-k (step D-stable) gives the same table as sorted: at 4K, 32K and 128K, run 1 differs and runs 2 to 5 are token-identical. So the server now gives the same answer every time it takes the same path. What remains is that a prompt computed from scratch and the same prompt read from the prefix cache are different computations: at 1K they agree, from 4K up they do not, so this split also needs the indexer to be choosing. This report does not locate where the two paths part. Sent as a batch, outputs still differ at every length.

**Batch-invariant mode is not available for Qwen4.** vLLM's `VLLM_BATCH_INVARIANT=1`, the documented way to get identical outputs regardless of batch, refuses to start this model: `RuntimeError: VLLM batch_invariant mode is not supported for GDN_ATTN.` Qwen4's Gated DeltaNet linear-attention layers have no batch-invariant kernel in this vLLM build, so the planned comparison against a batch-invariant server could not run.

### Combining facts spread through a long document

Each query in a full-attention layer reads at most 2,048 tokens of context, so the second question was whether the model can combine more facts than that. `indexer/aggregate.py` plants N facts ("The locker code for Ada Abbott is 4821."), with N from 1 to 1,024 and distinct names, at random places in a Wikipedia document of 32K or 128K tokens, or with no document at all. It then asks three questions: how many people have a code (effort none and high), who has the highest code (none and high), and to list every person with their code (none). Three seeds per cell, the model card's sampling settings (temperature 1.0, top-p 0.95, top-k 20), 16,384 output tokens for count and max (`results/indexer/aggregate.*.jsonl`, `results/charts/indexer-aggregate.png`).

| Question | No document | 32K document | 128K document |
|---|---|---|---|
| Highest code, N = 4 to 1,024 | 30 of 30 | 27 of 30 | 27 of 30 |
| List, recall at N = 1,024 | 1.00, 1.00, 1.00 | 0.97, 0.99, 1.00 | 0.91, 0.69, 0.97 |
| List, recall at N = 256 | 1.00, 1.00, 1.00 | 1.00, 0.98, 0.99 | 0.84, 0.77, 0.86 |
| Count at N = 64, effort none | 64, 63, 63 | 64, 64, 64 | 63, 61, 63 |
| Count at N = 256, effort none | 249, 262, 256 | 253, 177, 256 | 243, 221, 138 |
| Count at N = 1,024, effort none | 32, 32, 1,024 | 799, 401, 518 | 948, 963, 750 |

- **It can list 1,024 facts but not count them.** With no document it writes out all 1,024 names and codes, and with a 32K document 97 to 100% of them; and it almost never invents one (precision 0.98 or higher whenever N > 1). Asked how many there are, it gets 64 roughly right and 1,024 wrong in 8 of 9 tries. Picking the highest code works at every N: 84 of 90 right.
- **Guesses are short.** The worst counts came in the shortest replies: 177 in 14 output tokens, 401 in 72, 518 in 223. The 948 and 963 at 128K came after the model wrote a numbered list of 13,500 tokens; the one exact 1,024 after 8,496 tokens. The two "32" answers count first names: there are 32 in the name pool, and the model decided that "different people" meant different first names.
- **Thinking harder runs out of room.** At effort high the model counts in its reasoning, one by one. At N of 256 and 1,024, 12 of 18 replies hit the 16,384-token limit before answering. Over all N, count is exact in 33 of 54 replies at both efforts.
- **At 128K the list loses facts.** Recall at N = 256 drops from 0.98 to 1.00 with a 32K document to 0.77 to 0.86 with 128K. Each output token makes its own 2,048-token selection, so the budget does not cap how many facts a list can reach; the drop fits facts the indexer never selects, but this experiment cannot separate that from ordinary long-context decay.
- **With N = 1 and no document** the prompt is one sentence, and the model replies to the list question in all three seeds that it has no document to read. That cell is a prompt artefact, not a recall failure.

## E: quantisation and the output distribution

The recipe on the model card runs the FP8 checkpoint with an NVFP4 (4-bit) KV cache. E asks how far each of those two shortcuts moves the next-token distribution away from BF16 weights with a BF16 KV cache, and whether the two add up.

`kld/collect_logprobs.py` builds six fixed token windows once (`results/kld/windows.json`): English Wikipedia, Chinese Wikipedia, maths (LaTeX) and Python at 2,048 tokens, English and Python at 32,768. Each server config scores the same token ids through `/v1/completions` with `prompt_logprobs=20` and `max_tokens=1`, which returns the top 20 logprobs at every position and the real next token's logprob. `kld/compare.py` computes KL(reference || config) over the reference's top 20 plus one bucket for the rest of the vocabulary, so the KLD is a close estimate rather than the full-vocabulary value; perplexity on the real tokens is exact. All configs ran without MTP and with `--max-num-batched-tokens 2048`. The BF16 runs also needed `--max-model-len 65536`, 16 sequences and the n-gram table read from disk (see the top of this report); the FP8 runs used the server defaults.

Five configs, plus four reruns of a config against itself as noise floors (`results/kld/summary.json`, `results/charts/kld.png`):

| Config | Mean KLD, 2K / 32K | Top token changes, 2K / 32K |
|---|---|---|
| BF16 weights, NVFP4 KV cache | 0.0202 / 0.0149 | 5.0% / 4.0% |
| FP8 weights, BF16 KV cache | 0.0244 / 0.0184 | 5.8% / 4.5% |
| FP8 weights, FP8 KV cache | 0.0250 / 0.0189 | 5.6% / 4.5% |
| FP8 weights, NVFP4 KV cache (recipe) | 0.0288 / 0.0218 | 6.0% / 4.9% |
| BF16 rerun | 0 / 0.0079 | 0% / 2.9% |
| Recipe rerun | 0 / 0.0165 | 0% / 4.1% |
| Recipe rerun, sorted top-k | 0 / 0.0108 | 0% / 2.8% |
| Recipe rerun, stable top-k | 0 / 0 | 0% / 0% |

Perplexity:

| Config | English 2K | Chinese 2K | Maths 2K | Python 2K | English 32K | Python 32K |
|---|---|---|---|---|---|---|
| BF16 weights, BF16 KV cache | 7.808 | 11.935 | 1.630 | 1.186 | 7.899 | 1.293 |
| BF16 rerun | 7.808 | 11.935 | 1.630 | 1.186 | 7.884 | 1.292 |
| BF16 weights, NVFP4 KV cache | 7.875 | 11.900 | 1.639 | 1.191 | 7.895 | 1.295 |
| FP8 weights, BF16 KV cache | 7.909 | 11.984 | 1.629 | 1.190 | 7.896 | 1.296 |
| FP8 weights, FP8 KV cache | 7.908 | 11.869 | 1.621 | 1.185 | 7.898 | 1.296 |
| FP8 weights, NVFP4 KV cache | 7.873 | 11.990 | 1.635 | 1.189 | 7.922 | 1.299 |

What it found:

- **Perplexity cannot tell the configs apart.** Every config is within 1.3% of BF16 on every window, and they move in both directions: the FP8 KV cache scores Chinese better than BF16 does. At 32K the BF16 rerun moves English by 0.19%, about as much as any config.
- **The 4-bit KV cache alone costs nearly as much as FP8 weights alone.** At 2K, mean KLD 0.020 against 0.024, top token changes 5.0% against 5.8%.
- **The two shortcuts do not add up.** Separately they cost 0.020 and 0.024; together 0.029, not 0.044. Every pair of configs sits at about the same distance. On English at 2K: BF16 with NVFP4 against BF16 0.016, FP8 against BF16 0.020, the recipe against FP8 with a BF16 cache 0.021, the recipe against BF16 with NVFP4 0.026, the recipe against BF16 0.024.
- **At 32K, the indexer alone moves the output almost as far as FP8 weights.** The recipe against its own rerun reaches 0.0165, three quarters of the recipe's distance from BF16 (0.0218). The two reruns differ only in how the top-k kernel orders the selected blocks and breaks ties (D above). Sorting the selection brings the rerun down to 0.0108, and breaking ties stably brings it to 0; BF16 against its own rerun is 0.0079. So at long context, comparisons between configs need their own noise floor, and the 2K windows, which are bit-identical between reruns, are the clean measure.
- **One reading.** In C, every config drops the BF16 router's eighth pick 31 to 35% of the time and its first about 1%, whatever the change. A small change anywhere in the hidden state swaps the weakest expert picks, the swapped experts change the next layer's input, and the drift settles at a similar size whatever started it. This fits the numbers above but is not tested directly here.
- **Chinese pays the most for every shortcut.** At 2K the share of top tokens that change is 11.0 to 13.1% for Chinese, 5.5 to 7.5% for English, 1.7 to 2.1% for maths and 1.4 to 2.0% for Python (`results/charts/kld-by-text.png`). This is not only because Chinese is less sure of itself: its mean top-token probability under BF16 is 0.605, English's 0.620. Binned by the gap between BF16's top two tokens, Chinese still changes more often than English in every bin and every config. For FP8 weights, at a gap of 0.15 to 0.4 Chinese changes 9.9% of the time and English 2.9%; for the NVFP4 cache alone, 8.9% and 1.8% (`kld/flip_by_margin.py`, `results/kld/flip_by_margin.json`).
- **Python is sure of itself, until it is not.** 95 to 96% of Python positions have a gap above 0.4 and change at most 0.5% of the time. The few close calls change more often than in any other text: at a gap of 0.05 to 0.15, 29 to 39% of Python's 32K positions change, against 20 to 23% for Chinese and 10 to 16% for English.

**Caveats.** One window per text at 2K and two at 32K. The KLD is over the top 20 tokens plus a tail bucket. The BF16 reference itself is not bit-stable at 32K. The BF16 runs differ from the FP8 runs in maximum length, sequence count and n-gram table placement, as well as in weights; the BF16 numbers include any effect of those settings, and no run checked them separately. Routing agreement is measured on the C texts (20,679 prompt tokens), not on these windows.
