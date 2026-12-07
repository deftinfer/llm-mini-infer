# Benchmark summary

Numbers are derived from the files in this folder by summarize.py. **Every ratio is taken inside one host**, and is llm-mini-infer over vLLM v0.34.0 unless a table says otherwise; each table names its host. The one ratio across two host labels is the validation's vendor-image check, vLLM against vLLM on one machine. Times are in milliseconds, TPOT is milliseconds per output token after the first, TTFT the time to the first token. At 1 in flight the prompts are paired by workload index and the interval is a 95% bootstrap interval over the pairs (10,000 resamples, seed 0); an interval that holds 1 reads `within ±x%`, x the larger distance of its bounds from 1, and never a lead. A dash is a value the files do not hold.

At 64 in flight each engine has two fresh servers, and a window's throughput is read by several estimators (`bench/load/pair.py`): requests a second served, by end, by overlap and by Little's law; tokens a second by overlap and served. Per kind (requests, tokens) the stated ratio is the overlap estimator's, the ratio of the two engines' means over their servers. Its band is the larger of half the largest relative range of an engine's two servers on any estimator and half the distance between the largest and the smallest estimator ratio (by end counts the same stream as served and is no second estimator; nor is tokens served on chat, where every reply has one length). An engine is ahead in a kind when the band excludes 1, and a cell ranks only when requests and tokens both exclude 1 on the same side.

No request failed and none was dropped: 80 loads in 80 run reports, 26,022 measured requests, 38 units with the status `ok`.

## Gemma 4 scene (h1)

### Gemma 4 scene: 1 in flight

A is llm-mini-infer, B is vLLM v0.34.0, both on `h1`; prompts paired by workload index over an engine's units.

| cell | A | B | A / B [95%] | half-width | verdict | pairs | left out | prompt tokens differ | reply tokens, A / B | replies under 50 tokens, A / B | replies that parse, A / B |
|---|---|---|---|---|---|---|---|---|---|---|---|
| scene TPOT, token-weighted (ms) | 5.740 | 7.013 | 0.8184 [0.8120, 0.8247] | ±0.6% | below 1 | 300 | 0 | 0 | 227.5 / 192.1 | 16.7% / 30.7% | 100.0% / 100.0% |
| scene TPOT, token-weighted, both replies at least 100 tokens | 5.704 | 6.896 | 0.8271 [0.8212, 0.8328] | ±0.6% | below 1 | 204 | 96 | 0 | 269.4 / 266.5 | 0.0% / 0.0% | 100.0% / 100.0% |
| scene TTFT p50 (ms) | 79.396 | 135.224 | 0.5871 [0.5850, 0.5887] | ±0.2% | below 1 | 300 | 0 | 0 | 227.5 / 192.1 | 16.7% / 30.7% | 100.0% / 100.0% |

Units on `h1`, scene: llm-mini-infer r1-ours-1, r1-ours-2; vLLM v0.34.0 r1-vllm-1, r1-vllm-2. A verify step on `h1`:

| engine | load (its unit) | ms a verify step | tokens a verify step |
|---|---|---|---|
| llm-mini-infer | r1-ours-1 | 25.22 | 4.417 |
| llm-mini-infer | r1-ours-2 | 25.22 | 4.369 |
| llm-mini-infer | pooled, 2 loads | 25.22 | 4.394 |
| vLLM v0.34.0 | r1-vllm-1 | 30.19 | 4.319 |
| vLLM v0.34.0 | r1-vllm-2 | 30.22 | 4.293 |
| vLLM v0.34.0 | pooled, 2 loads | 30.20 | 4.307 |

A verify step on scene, pooled, A / B: 25.22 / 30.20 ms = 0.8350; tokens a step: 4.394 / 4.307 = 1.0203. Each side has 2 and 2 loads, in the table: no interval is given. On scene the tokens a step are no acceptance comparison: llm-mini-infer also delivers tokens that a grammar forces.

### Gemma 4: scene at 64 in flight

Both engines on `h1`: each engine's two servers of the round, then the rule over them.

| engine | server | requests/s: served | by end | overlap | Little | tokens/s: overlap | served | reply tokens | length finishes | replies that parse |
|---|---|---|---|---|---|---|---|---|---|---|
| llm-mini-infer | r1-ours-1 | 8.292 | 8.292 | 8.304 | 8.293 | 1883.400 | 1882.740 | 227.1 | 0.0% | 100.0% |
| llm-mini-infer | r1-ours-2 | 8.283 | 8.283 | 8.303 | 8.294 | 1882.860 | 1880.350 | 227.0 | 0.0% | 100.0% |
| vLLM v0.34.0 | r1-vllm-1 | 7.108 | 7.108 | 7.134 | 7.138 | 1307.310 | 1301.280 | 183.1 | 0.0% | 100.0% |
| vLLM v0.34.0 | r1-vllm-2 | 7.092 | 7.092 | 7.107 | 7.095 | 1322.360 | 1319.380 | 186.0 | 0.0% | 100.0% |

| kind | llm-mini-infer | vLLM v0.34.0 | stated ratio and band | verdict | ratio by estimator | server ranges | estimator spread |
|---|---|---|---|---|---|---|---|
| requests a second (overlap) | 8.304 | 7.121 | 1.1661 ± 0.3% | llm-mini-infer ahead | served 1.1673, by end 1.1673, overlap 1.1661, Little 1.1654 | 0.1%, 0.2%, 0.1%, 0.2%, 0.0%, 0.4%, 0.0%, 0.6% | 0.1% |
| tokens a second (overlap) | 1883.1 | 1314.8 | 1.4322 ± 0.7% | llm-mini-infer ahead | overlap 1.4322, served 1.4359 | 0.0%, 1.1%, 0.1%, 1.4% | 0.2% |

**Ranks at 64 in flight: llm-mini-infer ahead** (`h1`, scene; means of each engine's 2 and 2 servers).

## Gemma 4 chat (h2)

### Gemma 4 chat: 1 in flight

A is llm-mini-infer, B is vLLM v0.34.0, both on `h2`; prompts paired by workload index over an engine's units.

| cell | A | B | A / B [95%] | half-width | verdict | pairs | left out | prompt tokens differ | reply tokens, A / B | replies under 50 tokens, A / B | replies that parse, A / B |
|---|---|---|---|---|---|---|---|---|---|---|---|
| chat TPOT, mean (ms) | 15.874 | 16.257 | 0.9765 [0.9500, 1.0032] | ±2.7% | within ±5.0% | 500 | 0 | 0 | 256.0 / 256.0 | 0.0% / 0.0% | - / - |
| chat TPOT, mean (ms), the first look: each engine's first two servers | 15.651 | 16.184 | 0.9671 [0.9334, 1.0021] | ±3.5% | within ±6.7% | 300 | 0 | 0 | 256.0 / 256.0 | 0.0% / 0.0% | - / - |
| chat TTFT p50 (ms) | 133.304 | 168.191 | 0.7926 [0.7901, 0.7938] | ±0.3% | below 1 | 500 | 0 | 0 | 256.0 / 256.0 | 0.0% / 0.0% | - / - |

Units on `h2`, chat: llm-mini-infer r1-ours-1, r1-ours-2, x1-ours-1, x1-ours-2, x2-ours-1, x2-ours-2; vLLM v0.34.0 r1-vllm-1, r1-vllm-2, x1-vllm-1, x1-vllm-2, x2-vllm-1, x2-vllm-2. A verify step on `h2`:

| engine | load (its unit) | ms a verify step | tokens a verify step |
|---|---|---|---|
| llm-mini-infer | r1-ours-1 | 29.50 | 1.877 |
| llm-mini-infer | r1-ours-2 | 29.41 | 1.887 |
| llm-mini-infer | x1-ours-1 | 29.50 | 1.805 |
| llm-mini-infer | x1-ours-2 | 29.49 | 1.737 |
| llm-mini-infer | x2-ours-1 | 29.48 | 1.819 |
| llm-mini-infer | x2-ours-2 | 29.45 | 1.924 |
| llm-mini-infer | pooled, 6 loads | 29.47 | 1.856 |
| vLLM v0.34.0 | r1-vllm-1 | 30.07 | 1.844 |
| vLLM v0.34.0 | r1-vllm-2 | 30.04 | 1.871 |
| vLLM v0.34.0 | x1-vllm-1 | 30.09 | 1.852 |
| vLLM v0.34.0 | x1-vllm-2 | 30.09 | 1.696 |
| vLLM v0.34.0 | x2-vllm-1 | 30.07 | 1.818 |
| vLLM v0.34.0 | x2-vllm-2 | 30.07 | 2.014 |
| vLLM v0.34.0 | pooled, 6 loads | 30.06 | 1.849 |

A verify step on chat, pooled, A / B: 29.47 / 30.06 ms = 0.9801 [0.9787, 0.9813]; tokens a step: 1.856 / 1.849 = 1.0037 [0.9642, 1.0403]. The interval is a bootstrap over each side's loads (6 and 6).

### Gemma 4: chat at 64 in flight

Both engines on `h2`: each engine's two servers of the round, then the rule over them.

| engine | server | requests/s: served | by end | overlap | Little | tokens/s: overlap | served | reply tokens | length finishes | replies that parse |
|---|---|---|---|---|---|---|---|---|---|---|
| llm-mini-infer | r1-ours-1 | 2.793 | 2.793 | 2.783 | 2.785 | 711.870 | 715.090 | 256.0 | 100.0% | - |
| llm-mini-infer | r1-ours-2 | 2.773 | 2.773 | 2.761 | 2.766 | 706.550 | 709.970 | 256.0 | 100.0% | - |
| vLLM v0.34.0 | r1-vllm-1 | 2.650 | 2.650 | 2.649 | 2.651 | 677.610 | 678.400 | 256.0 | 100.0% | - |
| vLLM v0.34.0 | r1-vllm-2 | 2.647 | 2.647 | 2.645 | 2.647 | 676.650 | 677.550 | 256.0 | 100.0% | - |

| kind | llm-mini-infer | vLLM v0.34.0 | stated ratio and band | verdict | ratio by estimator | server ranges | estimator spread |
|---|---|---|---|---|---|---|---|
| requests a second (overlap) | 2.772 | 2.647 | 1.0473 ± 0.4% | llm-mini-infer ahead | served 1.0510, by end 1.0510, overlap 1.0473, Little 1.0478 | 0.7%, 0.1%, 0.7%, 0.1%, 0.8%, 0.1%, 0.7%, 0.2% | 0.2% |
| tokens a second (overlap) | 709.2 | 677.1 | 1.0474 ± 0.4% | llm-mini-infer ahead | overlap 1.0474, served 1.0510 | 0.8%, 0.1%, 0.7%, 0.1% | 0.0% |

**Ranks at 64 in flight: llm-mini-infer ahead** (`h2`, chat; means of each engine's 2 and 2 servers).

## Qwen3.8 (h3)

### Qwen3.8: 1 in flight

A is llm-mini-infer, B is vLLM v0.34.0, both on `h3`; prompts paired by workload index over an engine's units.

| cell | A | B | A / B [95%] | half-width | verdict | pairs | left out | prompt tokens differ | reply tokens, A / B | replies under 50 tokens, A / B | replies that parse, A / B |
|---|---|---|---|---|---|---|---|---|---|---|---|
| scene TPOT, token-weighted (ms) | 5.966 | 9.238 | 0.6459 [0.6291, 0.6627] | ±1.7% | below 1 | 300 | 0 | 0 | 30.4 / 29.1 | 97.0% / 97.7% | 100.0% / 100.0% |
| scene TTFT p50 (ms) | 133.480 | 212.153 | 0.6292 [0.6280, 0.6307] | ±0.2% | below 1 | 300 | 0 | 0 | 30.4 / 29.1 | 97.0% / 97.7% | 100.0% / 100.0% |
| chat TPOT, mean (ms) | 8.809 | 10.811 | 0.8148 [0.7919, 0.8380] | ±2.3% | below 1 | 300 | 0 | 0 | 256.0 / 256.0 | 0.0% / 0.0% | - / - |
| chat TTFT p50 (ms) | 113.951 | 135.731 | 0.8395 [0.8370, 0.8422] | ±0.3% | below 1 | 300 | 0 | 0 | 256.0 / 256.0 | 0.0% / 0.0% | - / - |

2 pairs have both replies at least 100 tokens: too few for that row.

Units on `h3`, scene: llm-mini-infer r1-ours-1, r1-ours-2; vLLM v0.34.0 r1-vllm-1, r1-vllm-2. A verify step on `h3`:

| engine | load (its unit) | ms a verify step | tokens a verify step |
|---|---|---|---|
| llm-mini-infer | r1-ours-1 | 21.67 | 3.621 |
| llm-mini-infer | r1-ours-2 | 21.66 | 3.640 |
| llm-mini-infer | pooled, 2 loads | 21.66 | 3.631 |
| vLLM v0.34.0 | r1-vllm-1 | 30.64 | 3.274 |
| vLLM v0.34.0 | r1-vllm-2 | 30.68 | 3.358 |
| vLLM v0.34.0 | pooled, 2 loads | 30.66 | 3.319 |

A verify step on scene, pooled, A / B: 21.66 / 30.66 ms = 0.7065; tokens a step: 3.631 / 3.319 = 1.0938. Each side has 2 and 2 loads, in the table: no interval is given. On scene the tokens a step are no acceptance comparison: llm-mini-infer also delivers tokens that a grammar forces.

Units on `h3`, chat: llm-mini-infer r1-ours-1, r1-ours-2; vLLM v0.34.0 r1-vllm-1, r1-vllm-2. A verify step on `h3`:

| engine | load (its unit) | ms a verify step | tokens a verify step |
|---|---|---|---|
| llm-mini-infer | r1-ours-1 | 24.03 | 2.858 |
| llm-mini-infer | r1-ours-2 | 24.01 | 2.607 |
| llm-mini-infer | pooled, 2 loads | 24.02 | 2.727 |
| vLLM v0.34.0 | r1-vllm-1 | 29.58 | 2.806 |
| vLLM v0.34.0 | r1-vllm-2 | 29.56 | 2.668 |
| vLLM v0.34.0 | pooled, 2 loads | 29.57 | 2.735 |

A verify step on chat, pooled, A / B: 24.02 / 29.57 ms = 0.8124; tokens a step: 2.727 / 2.735 = 0.9970. Each side has 2 and 2 loads, in the table: no interval is given.

### Qwen3.8: scene at 64 in flight

Both engines on `h3`: each engine's two servers of the round, then the rule over them.

| engine | server | requests/s: served | by end | overlap | Little | tokens/s: overlap | served | reply tokens | length finishes | replies that parse |
|---|---|---|---|---|---|---|---|---|---|---|
| llm-mini-infer | r1-ours-1 | 8.467 | 8.467 | 8.482 | 8.513 | 233.430 | 229.700 | 27.1 | 0.0% | 100.0% |
| llm-mini-infer | r1-ours-2 | 8.492 | 8.492 | 8.493 | 8.525 | 234.080 | 230.650 | 27.2 | 0.0% | 100.0% |
| vLLM v0.34.0 | r1-vllm-1 | 6.433 | 6.433 | 6.474 | 6.495 | 183.090 | 181.380 | 28.2 | 0.0% | 100.0% |
| vLLM v0.34.0 | r1-vllm-2 | 6.467 | 6.467 | 6.460 | 6.392 | 187.960 | 191.850 | 29.7 | 0.0% | 100.0% |

| kind | llm-mini-infer | vLLM v0.34.0 | stated ratio and band | verdict | ratio by estimator | server ranges | estimator spread |
|---|---|---|---|---|---|---|---|
| requests a second (overlap) | 8.488 | 6.467 | 1.3124 ± 0.8% | llm-mini-infer ahead | served 1.3146, by end 1.3146, overlap 1.3124, Little 1.3222 | 0.3%, 0.5%, 0.3%, 0.5%, 0.1%, 0.2%, 0.1%, 1.6% | 0.5% |
| tokens a second (overlap) | 233.8 | 185.5 | 1.2600 ± 2.8% | llm-mini-infer ahead | overlap 1.2600, served 1.2334 | 0.3%, 2.6%, 0.4%, 5.6% | 1.3% |

**Ranks at 64 in flight: llm-mini-infer ahead** (`h3`, scene; means of each engine's 2 and 2 servers).

### Qwen3.8: chat at 64 in flight

Both engines on `h3`: each engine's two servers of the round, then the rule over them.

| engine | server | requests/s: served | by end | overlap | Little | tokens/s: overlap | served | reply tokens | length finishes | replies that parse |
|---|---|---|---|---|---|---|---|---|---|---|
| llm-mini-infer | r1-ours-1 | 5.773 | 5.773 | 5.755 | 5.734 | 1472.720 | 1477.970 | 256.0 | 100.0% | - |
| llm-mini-infer | r1-ours-2 | 5.793 | 5.793 | 5.768 | 5.749 | 1476.060 | 1483.090 | 256.0 | 100.0% | - |
| vLLM v0.34.0 | r1-vllm-1 | 4.753 | 4.753 | 4.768 | 4.771 | 1220.630 | 1216.850 | 256.0 | 100.0% | - |
| vLLM v0.34.0 | r1-vllm-2 | 4.773 | 4.773 | 4.772 | 4.769 | 1221.690 | 1221.970 | 256.0 | 100.0% | - |

| kind | llm-mini-infer | vLLM v0.34.0 | stated ratio and band | verdict | ratio by estimator | server ranges | estimator spread |
|---|---|---|---|---|---|---|---|
| requests a second (overlap) | 5.761 | 4.770 | 1.2078 ± 0.5% | llm-mini-infer ahead | served 1.2141, by end 1.2141, overlap 1.2078, Little 1.2036 | 0.3%, 0.4%, 0.3%, 0.4%, 0.2%, 0.1%, 0.3%, 0.0% | 0.5% |
| tokens a second (overlap) | 1474.4 | 1221.2 | 1.2074 ± 0.2% | llm-mini-infer ahead | overlap 1.2074, served 1.2141 | 0.2%, 0.1%, 0.3%, 0.4% | 0.0% |

**Ranks at 64 in flight: llm-mini-infer ahead** (`h3`, chat; means of each engine's 2 and 2 servers).

## Start-up

Family D: a cold start (the engine's cache roots emptied, the weights' pages advised out of the page cache, their residency not measured), then a warm restart; seconds from the process's start to its readiness path's 200 and to its first answer to one fixed request. Each row's engines ran on one host.

| host | model | engine | cold: ready (s) | cold: first answer (s) | warm: ready (s) | warm: first answer (s) | cache entries removed | weights advised out (GB) |
|---|---|---|---|---|---|---|---|---|
| h1 | Gemma 4 | llm-mini-infer | 25.80 | 25.87 | 19.77 | 19.83 | 4 | 34.3 |
| h1 | Gemma 4 | vLLM v0.34.0 | 203.27 | 204.56 | 66.62 | 66.69 | 8 | 34.3 |
| h3 | Qwen3.8 | llm-mini-infer | 32.57 | 32.67 | 26.05 | 26.15 | 4 | 30.9 |
| h3 | Qwen3.8 | vLLM v0.34.0 | 166.61 | 166.74 | 70.45 | 70.57 | 5 | 30.9 |

## Repeats

Indexes 0 to 49 again on an engine's second fresh server, with no warm-up, against its first server's answers to the same indexes: identical answers by content digest.

| host | model | engine | workload | identical | the first server's load | differing |
|---|---|---|---|---|---|---|
| h1 | Gemma 4 | llm-mini-infer | scene | 50/50 | `scene-c1` | - |
| h1 | Gemma 4 | llm-mini-infer | chat | 50/50 | `chat-c1-repeat` | - |
| h1 | Gemma 4 | vLLM v0.34.0 | scene | 50/50 | `scene-c1` | - |
| h1 | Gemma 4 | vLLM v0.34.0 | chat | 50/50 | `chat-c1-repeat` | - |
| h3 | Qwen3.8 | llm-mini-infer | scene | 50/50 | `scene-c1` | - |
| h3 | Qwen3.8 | llm-mini-infer | chat | 50/50 | `chat-c1` | - |
| h3 | Qwen3.8 | vLLM v0.34.0 | scene | 49/50 | `scene-c1` | index 0: 23 and 23 tokens |
| h3 | Qwen3.8 | vLLM v0.34.0 | chat | 50/50 | `chat-c1` | - |

## Who ran how many at once

The queue sampler read each server's running, waiting and preemption counters every 5 s; `queue/` holds its summary per load at 64 in flight (the sampler's pages are not published). A load marked no cell is the short chat load on `h1`'s second servers, which is history before the repeat.

| host | unit | load | samples | running, mean | running, max | waiting, mean | samples with any waiting | preemptions |
|---|---|---|---|---|---|---|---|---|
| h1 | gemma/A1/r1-ours-1 | scene-c64 | 34 | 58.6 | 64 | 0.1 | 12% | 0 |
| h1 | gemma/A1/r1-ours-2 | scene-c64 | 34 | 57.9 | 63 | 0.2 | 15% | 0 |
| h1 | gemma/A1/r1-ours-2 | chat-c64 (no cell) | 31 | 50.0 | 60 | 4.7 | 77% | 118 |
| h1 | gemma/A1/r1-vllm-1 | scene-c64 | 35 | 57.7 | 64 | 0.0 | 0% | 0 |
| h1 | gemma/A1/r1-vllm-2 | scene-c64 | 35 | 57.4 | 64 | 0.0 | 0% | 0 |
| h1 | gemma/A1/r1-vllm-2 | chat-c64 (no cell) | 31 | 45.5 | 51 | 9.4 | 77% | 20 |
| h2 | gemma/A1/r1-ours-1 | chat-c64 | 85 | 53.8 | 60 | 5.9 | 91% | 459 |
| h2 | gemma/A1/r1-ours-2 | chat-c64 | 85 | 54.0 | 60 | 5.8 | 91% | 474 |
| h2 | gemma/A1/r1-vllm-1 | chat-c64 | 85 | 48.5 | 51 | 11.3 | 93% | 67 |
| h2 | gemma/A1/r1-vllm-2 | chat-c64 | 85 | 48.6 | 51 | 11.4 | 93% | 70 |
| h3 | qwen/A1/r1-ours-1 | scene-c64 | 35 | 17.1 | 22 | 38.6 | 94% | 0 |
| h3 | qwen/A1/r1-ours-1 | chat-c64 | 42 | 56.3 | 64 | 4.4 | 88% | 0 |
| h3 | qwen/A1/r1-ours-2 | scene-c64 | 34 | 18.3 | 22 | 40.1 | 100% | 0 |
| h3 | qwen/A1/r1-ours-2 | chat-c64 | 43 | 54.1 | 63 | 4.3 | 88% | 0 |
| h3 | qwen/A1/r1-vllm-1 | scene-c64 | 36 | 48.5 | 56 | 1.9 | 69% | 0 |
| h3 | qwen/A1/r1-vllm-1 | chat-c64 | 43 | 59.1 | 64 | 0.0 | 0% | 0 |
| h3 | qwen/A1/r1-vllm-2 | scene-c64 | 41 | 48.7 | 55 | 2.1 | 63% | 0 |
| h3 | qwen/A1/r1-vllm-2 | chat-c64 | 44 | 58.1 | 64 | 0.0 | 0% | 0 |

## Clocks and GPU controls

Each load's median SM clock and power, from its manifest, and the clock's distance from the median of its host's loads of the same kind (the smoke units' five requests are left out of the median).

| host | kind | loads | median clock (MHz) | lowest | highest |
|---|---|---|---|---|---|
| h1 | 1 in flight | 10 | 2422 | 2422 | 2422 |
| h1 | 64 in flight | 6 | 2332 | 2317 | 2347 |
| h2 | 1 in flight | 12 | 2422 | 2377 | 2422 |
| h2 | 64 in flight | 4 | 2336 | 2325 | 2340 |
| h3 | 1 in flight | 12 | 2404 | 2370 | 2422 |
| h3 | 64 in flight | 8 | 2294 | 2265 | 2332 |
| h4 | 1 in flight | 9 | 2422 | 2385 | 2422 |
| h4 | 64 in flight | 9 | 2347 | 2272 | 2362 |
| q-vllm | 1 in flight | 1 | 2422 | 2422 | 2422 |
| q-vllm | 64 in flight | 1 | 2362 | 2362 | 2362 |

| host | unit | load | kind | clock (MHz) | against the median | power (W) | seconds |
|---|---|---|---|---|---|---|---|
| h1 | gemma/A1/r1-ours-1 | scene-c1 | 1 in flight | 2422 | +0.0% | 341 | 222 |
| h1 | gemma/A1/r1-ours-1 | scene-c64 | 64 in flight | 2325 | -0.3% | 591 | 170 |
| h1 | gemma/A1/r1-ours-1 | chat-c1-repeat | 1 in flight | 2422 | +0.0% | 339 | 224 |
| h1 | gemma/A1/r1-ours-2 | scene-c1 | 1 in flight | 2422 | +0.0% | 340 | 215 |
| h1 | gemma/A1/r1-ours-2 | scene-c64 | 64 in flight | 2325 | -0.3% | 589 | 170 |
| h1 | gemma/A1/r1-ours-2 | chat-c64 | 64 in flight | 2317 | -0.7% | 556 | 154 |
| h1 | gemma/A1/r1-ours-2 | scene-c1-repeat | 1 in flight | 2422 | +0.0% | 346 | 76 |
| h1 | gemma/A1/r1-ours-2 | chat-c1-repeat | 1 in flight | 2422 | +0.0% | 335 | 198 |
| h1 | gemma/A1/r1-vllm-1 | scene-c1 | 1 in flight | 2422 | +0.0% | 348 | 240 |
| h1 | gemma/A1/r1-vllm-1 | scene-c64 | 64 in flight | 2347 | +0.6% | 532 | 174 |
| h1 | gemma/A1/r1-vllm-1 | chat-c1-repeat | 1 in flight | 2422 | +0.0% | 340 | 244 |
| h1 | gemma/A1/r1-vllm-2 | scene-c1 | 1 in flight | 2422 | +0.0% | 345 | 233 |
| h1 | gemma/A1/r1-vllm-2 | scene-c64 | 64 in flight | 2347 | +0.6% | 531 | 174 |
| h1 | gemma/A1/r1-vllm-2 | chat-c64 | 64 in flight | 2340 | +0.3% | 549 | 156 |
| h1 | gemma/A1/r1-vllm-2 | scene-c1-repeat | 1 in flight | 2422 | +0.0% | 351 | 84 |
| h1 | gemma/A1/r1-vllm-2 | chat-c1-repeat | 1 in flight | 2422 | +0.0% | 337 | 215 |
| h1 | gemma/A1/smoke-ours | scene-c1 | 1 in flight | 2422 | +0.0% | 336 | 9 |
| h1 | gemma/A1/smoke-vllm | scene-c1 | 1 in flight | 2362 | -2.5% | 362 | 9 |
| h2 | gemma/A1/r1-ours-1 | chat-c1 | 1 in flight | 2385 | -1.5% | 362 | 650 |
| h2 | gemma/A1/r1-ours-1 | chat-c64 | 64 in flight | 2332 | -0.2% | 539 | 423 |
| h2 | gemma/A1/r1-ours-2 | chat-c1 | 1 in flight | 2422 | +0.0% | 335 | 644 |
| h2 | gemma/A1/r1-ours-2 | chat-c64 | 64 in flight | 2325 | -0.5% | 543 | 423 |
| h2 | gemma/A1/r1-vllm-1 | chat-c1 | 1 in flight | 2422 | +0.0% | 337 | 679 |
| h2 | gemma/A1/r1-vllm-1 | chat-c64 | 64 in flight | 2340 | +0.2% | 534 | 425 |
| h2 | gemma/A1/r1-vllm-2 | chat-c1 | 1 in flight | 2422 | +0.0% | 336 | 670 |
| h2 | gemma/A1/r1-vllm-2 | chat-c64 | 64 in flight | 2340 | +0.2% | 547 | 426 |
| h2 | gemma/A1/smoke-ours | scene-c1 | 1 in flight | 2347 | -3.1% | 352 | 9 |
| h2 | gemma/A1/smoke-vllm | scene-c1 | 1 in flight | 2340 | -3.4% | 348 | 9 |
| h2 | gemma/A1/x1-ours-1 | chat-c1 | 1 in flight | 2422 | +0.0% | 355 | 243 |
| h2 | gemma/A1/x1-ours-2 | chat-c1 | 1 in flight | 2377 | -1.9% | 362 | 251 |
| h2 | gemma/A1/x1-vllm-1 | chat-c1 | 1 in flight | 2415 | -0.3% | 360 | 246 |
| h2 | gemma/A1/x1-vllm-2 | chat-c1 | 1 in flight | 2385 | -1.5% | 362 | 265 |
| h2 | gemma/A1/x2-ours-1 | chat-c1 | 1 in flight | 2422 | +0.0% | 353 | 241 |
| h2 | gemma/A1/x2-ours-2 | chat-c1 | 1 in flight | 2422 | +0.0% | 335 | 230 |
| h2 | gemma/A1/x2-vllm-1 | chat-c1 | 1 in flight | 2422 | +0.0% | 344 | 250 |
| h2 | gemma/A1/x2-vllm-2 | chat-c1 | 1 in flight | 2422 | +0.0% | 350 | 229 |
| h3 | qwen/A1/r1-ours-1 | scene-c1 | 1 in flight | 2370 | -1.4% | 428 | 52 |
| h3 | qwen/A1/r1-ours-1 | chat-c1 | 1 in flight | 2422 | +0.8% | 333 | 356 |
| h3 | qwen/A1/r1-ours-1 | scene-c64 | 64 in flight | 2280 | -0.6% | 601 | 172 |
| h3 | qwen/A1/r1-ours-1 | chat-c64 | 64 in flight | 2302 | +0.3% | 597 | 214 |
| h3 | qwen/A1/r1-ours-2 | scene-c1 | 1 in flight | 2377 | -1.1% | 430 | 53 |
| h3 | qwen/A1/r1-ours-2 | chat-c1 | 1 in flight | 2422 | +0.8% | 321 | 386 |
| h3 | qwen/A1/r1-ours-2 | scene-c64 | 64 in flight | 2287 | -0.3% | 601 | 172 |
| h3 | qwen/A1/r1-ours-2 | chat-c64 | 64 in flight | 2302 | +0.3% | 597 | 214 |
| h3 | qwen/A1/r1-ours-2 | scene-c1-repeat | 1 in flight | 2377 | -1.1% | 432 | 17 |
| h3 | qwen/A1/r1-ours-2 | chat-c1-repeat | 1 in flight | 2422 | +0.8% | 323 | 112 |
| h3 | qwen/A1/r1-vllm-1 | scene-c1 | 1 in flight | 2370 | -1.4% | 403 | 74 |
| h3 | qwen/A1/r1-vllm-1 | chat-c1 | 1 in flight | 2422 | +0.8% | 321 | 443 |
| h3 | qwen/A1/r1-vllm-1 | scene-c64 | 64 in flight | 2265 | -1.3% | 599 | 182 |
| h3 | qwen/A1/r1-vllm-1 | chat-c64 | 64 in flight | 2332 | +1.6% | 564 | 217 |
| h3 | qwen/A1/r1-vllm-2 | scene-c1 | 1 in flight | 2385 | -0.8% | 401 | 81 |
| h3 | qwen/A1/r1-vllm-2 | chat-c1 | 1 in flight | 2422 | +0.8% | 321 | 464 |
| h3 | qwen/A1/r1-vllm-2 | scene-c64 | 64 in flight | 2265 | -1.3% | 600 | 204 |
| h3 | qwen/A1/r1-vllm-2 | chat-c64 | 64 in flight | 2332 | +1.6% | 565 | 218 |
| h3 | qwen/A1/r1-vllm-2 | scene-c1-repeat | 1 in flight | 2385 | -0.8% | 399 | 25 |
| h3 | qwen/A1/r1-vllm-2 | chat-c1-repeat | 1 in flight | 2422 | +0.8% | 321 | 143 |
| h3 | qwen/A1/smoke-ours | scene-c1 | 1 in flight | 2280 | -5.1% | 265 | 3 |
| h3 | qwen/A1/smoke-vllm | scene-c1 | 1 in flight | 2306 | -4.1% | 323 | 4 |
| h4 | gemma/A1/anchor-v033 | scene-c1 | 1 in flight | 2422 | +0.0% | 332 | 238 |
| h4 | gemma/A1/anchor-v033 | chat-c1 | 1 in flight | 2422 | +0.0% | 332 | 377 |
| h4 | gemma/A1/anchor-v033 | scene-c64 | 64 in flight | 2362 | +0.6% | 513 | 174 |
| h4 | gemma/A1/anchor-v033 | chat-c64 | 64 in flight | 2347 | +0.0% | 544 | 424 |
| h4 | gemma/A1/r1-vllm-1 | scene-c1 | 1 in flight | 2422 | +0.0% | 334 | 241 |
| h4 | gemma/A1/r1-vllm-1 | chat-c1 | 1 in flight | 2422 | +0.0% | 333 | 678 |
| h4 | gemma/A1/r1-vllm-1 | scene-c64 | 64 in flight | 2355 | +0.3% | 521 | 176 |
| h4 | gemma/A1/r1-vllm-1 | chat-c64 | 64 in flight | 2347 | +0.0% | 538 | 425 |
| h4 | gemma/A1/smoke-v033 | scene-c1 | 1 in flight | 2370 | -2.1% | 368 | 9 |
| h4 | gemma/B/vllm-k4 | scene-c1 | 1 in flight | 2422 | +0.0% | 332 | 182 |
| h4 | gemma/B/vllm-k4 | scene-c64 | 64 in flight | 2362 | +0.6% | 514 | 175 |
| h4 | qwen/A1/anchor-v033 | scene-c1 | 1 in flight | 2385 | -1.5% | 401 | 72 |
| h4 | qwen/A1/anchor-v033 | chat-c1 | 1 in flight | 2422 | +0.0% | 312 | 245 |
| h4 | qwen/A1/anchor-v033 | scene-c64 | 64 in flight | 2272 | -3.2% | 601 | 173 |
| h4 | qwen/A1/anchor-v033 | chat-c64 | 64 in flight | 2347 | +0.0% | 558 | 218 |
| h4 | qwen/A1/r1-vllm-1 | scene-c1 | 1 in flight | 2385 | -1.5% | 409 | 72 |
| h4 | qwen/A1/r1-vllm-1 | chat-c1 | 1 in flight | 2422 | +0.0% | 321 | 443 |
| h4 | qwen/A1/r1-vllm-1 | scene-c64 | 64 in flight | 2295 | -2.2% | 601 | 215 |
| h4 | qwen/A1/r1-vllm-1 | chat-c64 | 64 in flight | 2347 | +0.0% | 559 | 217 |
| h4 | qwen/A1/smoke-v033 | scene-c1 | 1 in flight | 2366 | -2.3% | 343 | 4 |
| q-vllm | gemma/Q/vllm | scene-c1 | 1 in flight | 2422 | +0.0% | 332 | 170 |
| q-vllm | gemma/Q/vllm | scene-c64 | 64 in flight | 2362 | +0.0% | 518 | 90 |

The GPU control measures a host's GPU alone (bf16 and fp8 matrix products, a copy), at the start and the end of a host's run, and at its middle where it ran one; each row against that host's start.

| host | label | bf16 (TFLOP/s) | against start | fp8 (TFLOP/s) | against start | copy (GB/s) | against start | clocks, bf16 / fp8 / copy (MHz) | power (W) |
|---|---|---|---|---|---|---|---|---|---|
| h1 | start | 406.6 | +0.0% | 770.1 | +0.0% | 1459.7 | +0.0% | 2182 / 2122 / 2422 | 600 / 600 / 271 |
| h1 | end | 404.9 | -0.4% | 768.1 | -0.3% | 1459.8 | +0.0% | 2167 / 2115 / 2422 | 600 / 600 / 272 |
| h2 | start | 407.3 | +0.0% | 780.7 | +0.0% | 1459.9 | +0.0% | 2205 / 2145 / 2422 | 600 / 600 / 263 |
| h2 | middle | 406.7 | -0.1% | 774.9 | -0.7% | 1460.3 | +0.0% | 2182 / 2130 / 2422 | 600 / 600 / 263 |
| h2 | end | 408.8 | +0.4% | 774.7 | -0.8% | 1459.8 | -0.0% | 2190 / 2130 / 2422 | 600 / 600 / 265 |
| h3 | start | 402.5 | +0.0% | 764.8 | +0.0% | 1459.8 | +0.0% | 2160 / 2100 / 2422 | 600 / 600 / 268 |
| h3 | end | 402.3 | -0.0% | 764.8 | +0.0% | 1459.9 | +0.0% | 2160 / 2107 / 2422 | 600 / 600 / 267 |
| h4 | start | 409.0 | +0.0% | 776.1 | +0.0% | 1460.0 | +0.0% | 2197 / 2137 / 2422 | 600 / 600 / 264 |
| h4 | middle | 403.9 | -1.2% | 772.9 | -0.4% | 1459.6 | -0.0% | 2167 / 2130 / 2422 | 600 / 600 / 267 |
| h4 | end | 404.7 | -1.1% | 773.4 | -0.3% | 1460.0 | +0.0% | 2175 / 2130 / 2422 | 600 / 600 / 267 |
| q-vllm | start | 409.2 | +0.0% | 776.4 | +0.0% | 1460.3 | +0.0% | 2197 / 2137 / 2422 | 600 / 600 / 265 |
| q-vllm | end | 404.8 | -1.1% | 773.1 | -0.4% | 1460.3 | +0.0% | 2175 / 2130 / 2422 | 600 / 600 / 266 |

## Resolved settings

What each server resolved, from the manifests (`resolved`, `k`, `versions`); one row for the units of a host that resolved alike. KV tokens are each engine's own count and are not matched (on Gemma 4, llm-mini-infer's counts a KV arena shared by window and full pages). A dash for the version is llm-mini-infer at the measured commit, or on `q-vllm` vLLM v0.34.0 in its own image, whose manifest records no package versions (`vendor-image.json`).

| host | model | engine | vllm version | attention backend | FP8 kernel | KV tokens | tokens a step | batch invariance active | draft count | context | units |
|---|---|---|---|---|---|---|---|---|---|---|---|
| h1 | Gemma 4 | llm-mini-infer | - | flashinfer | cutlass (11 shape rules) | 1,259,200 | 2,048 | true | 5 | 8,184 | A1/r1-ours-1, A1/r1-ours-2, A1/smoke-ours, D/ours |
| h1 | Gemma 4 | vLLM | 0.34.0 | TRITON_ATTN | DeepGemmFp8BlockScaledMMKernel | 56,699 | 8,192 | false | 5 | 8,184 | A1/r1-vllm-1, A1/r1-vllm-2, D/vllm |
| h1 | Gemma 4 | vLLM | 0.34.0 | TRITON_ATTN | DeepGemmFp8BlockScaledMMKernel | 55,960 | 8,192 | false | 5 | 8,184 | A1/smoke-vllm |
| h2 | Gemma 4 | llm-mini-infer | - | flashinfer | cutlass (11 shape rules) | 1,259,200 | 2,048 | true | 5 | 8,184 | A1/r1-ours-1, A1/r1-ours-2, A1/smoke-ours, A1/x1-ours-1, A1/x1-ours-2, A1/x2-ours-1, A1/x2-ours-2 |
| h2 | Gemma 4 | vLLM | 0.34.0 | TRITON_ATTN | DeepGemmFp8BlockScaledMMKernel | 56,699 | 8,192 | false | 5 | 8,184 | A1/r1-vllm-1, A1/r1-vllm-2, A1/x1-vllm-1, A1/x1-vllm-2, A1/x2-vllm-1, A1/x2-vllm-2 |
| h2 | Gemma 4 | vLLM | 0.34.0 | TRITON_ATTN | DeepGemmFp8BlockScaledMMKernel | 55,960 | 8,192 | false | 5 | 8,184 | A1/smoke-vllm |
| h3 | Qwen3.8 | llm-mini-infer | - | flashinfer | cutlass (11 shape rules) | 501,824 | 2,048 | true | 3 | 8,184 | A1/r1-ours-1, A1/r1-ours-2, A1/smoke-ours, D/ours |
| h3 | Qwen3.8 | vLLM | 0.34.0 | FLASH_ATTN | CutlassFp8BlockScaledMMKernel | 286,440 | 8,192 | false | 3 | 8,184 | A1/r1-vllm-1, A1/r1-vllm-2, A1/smoke-vllm, D/vllm |
| h4 | Gemma 4 | vLLM | 0.33.0 | TRITON_ATTN | DeepGemmFp8BlockScaledMMKernel | 59,025 | 8,192 | false | 5 | 8,184 | A1/anchor-v033 |
| h4 | Gemma 4 | vLLM | 0.34.0 | TRITON_ATTN | DeepGemmFp8BlockScaledMMKernel | 56,699 | 8,192 | false | 5 | 8,184 | A1/r1-vllm-1 |
| h4 | Gemma 4 | vLLM | 0.33.0 | TRITON_ATTN | DeepGemmFp8BlockScaledMMKernel | 57,227 | 8,192 | false | 5 | 8,184 | A1/smoke-v033 |
| h4 | Gemma 4 | vLLM | 0.34.0 | TRITON_ATTN | DeepGemmFp8BlockScaledMMKernel | 56,052 | 8,192 | false | 4 | 8,184 | B/vllm-k4 |
| h4 | Qwen3.8 | vLLM | 0.33.0 | FLASH_ATTN | CutlassFp8BlockScaledMMKernel | 289,655 | 8,192 | false | 3 | 8,184 | A1/anchor-v033, A1/smoke-v033 |
| h4 | Qwen3.8 | vLLM | 0.34.0 | FLASH_ATTN | CutlassFp8BlockScaledMMKernel | 286,440 | 8,192 | false | 3 | 8,184 | A1/r1-vllm-1 |
| q-vllm | Gemma 4 | vLLM | - | TRITON_ATTN | DeepGemmFp8BlockScaledMMKernel | 55,960 | 8,192 | false | 5 | 8,184 | Q/vllm |

## The validation (h4, q-vllm)

An earlier run on one machine: `h4` is the GPU tests' image with vLLM's venvs, `q-vllm` vLLM's own image on the same machine and GPU. These rows compare vLLM with vLLM.

### vLLM's own image against the venv

vLLM v0.34.0, Gemma 4 scene at 1 in flight, the indexes both served: A is the venv (`h4`, its first server), B the image (`q-vllm`). The host ratio is the mean of the bf16 and fp8 throughput ratios of the two start controls, `h4` over `q-vllm`; the deviation is A / (B / host ratio) - 1, and the check passes within 5%.

| venv TPOT, token-weighted (ms) | image | A / B [95%] | pairs | left out | host ratio | deviation | verdict | identical answers | KV tokens, venv / image |
|---|---|---|---|---|---|---|---|---|---|
| 7.0330 | 7.0367 | 0.9995 [0.9992, 0.9997] | 100 | 50 | 0.9996 | -0.1% | pass | 100/100 | 56,699 / 55,960 |

### vLLM v0.33.0 against vLLM v0.34.0

On `h4`, at 1 in flight, paired by index: A is vLLM v0.33.0 (the anchor unit), B vLLM v0.34.0's first server.

| model | cell | A | B | A / B [95%] | half-width | verdict | pairs | left out | prompt tokens differ | reply tokens, A / B | replies under 50 tokens, A / B | replies that parse, A / B |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Gemma 4 | scene TPOT, token-weighted (ms) | 6.970 | 7.001 | 0.9955 [0.9891, 1.0019] | ±0.6% | within ±1.1% | 150 | 0 | 0 | 192.9 / 194.7 | 30.7% / 30.0% | 100.0% / 100.0% |
| Gemma 4 | chat TPOT, mean (ms) | 16.247 | 16.131 | 1.0072 [0.9622, 1.0536] | ±4.6% | within ±5.4% | 80 | 70 | 0 | 256.0 / 256.0 | 0.0% / 0.0% | - / - |
| Qwen3.8 | scene TPOT, token-weighted (ms) | 9.893 | 9.339 | 1.0593 [1.0300, 1.0893] | ±3.0% | above 1 | 150 | 0 | 0 | 23.2 / 26.3 | 100.0% / 98.7% | 100.0% / 100.0% |
| Qwen3.8 | chat TPOT, mean (ms) | 10.552 | 10.381 | 1.0165 [0.9618, 1.0736] | ±5.7% | within ±7.4% | 80 | 70 | 0 | 256.0 / 256.0 | 0.0% / 0.0% | - / - |

### vLLM at its recipe's draft count

On `h4`, Gemma 4 scene: A is vLLM v0.34.0 at draft count 4 (its recipe's), B the same release at 5 (the count of the cells; its first server). At 64 in flight each side is one server: no band, no ranking.

| cell | A | B | A / B [95%] | half-width | verdict | pairs | left out | prompt tokens differ | reply tokens, A / B | replies under 50 tokens, A / B | replies that parse, A / B |
|---|---|---|---|---|---|---|---|---|---|---|---|
| scene TPOT, token-weighted (ms), 1 in flight | 7.642 | 7.033 | 1.0866 [1.0799, 1.0931] | ±0.7% | above 1 | 100 | 50 | 0 | 199.9 / 200.0 | 27.0% / 27.0% | 100.0% / 100.0% |

| draft count | server | requests/s: served | by end | overlap | Little | tokens/s: overlap | served | reply tokens |
|---|---|---|---|---|---|---|---|---|
| 4 | vllm-k4 | 6.983 | 6.983 | 7.019 | 7.023 | 1301.300 | 1290.990 | 184.9 |
| 5 | r1-vllm-1 | 7.175 | 7.175 | 7.217 | 7.196 | 1299.220 | 1290.590 | 179.9 |

### vLLM v0.34.0's answers across hosts

vLLM v0.34.0's answers at 1 in flight on a cell's host against `h4`'s for the same indexes (each host's first server), by content digest. The record holds no cause for a row that is not whole. llm-mini-infer ran each scene cell on one host only and has no such row. No ratio rests on these rows: each is taken inside one host.

| host | model | workload | indexes in common | identical | the same token count | the same finish |
|---|---|---|---|---|---|---|
| h1 | Gemma 4 | scene | 150 | 137/150 | 143/150 | 150/150 |
| h2 | Gemma 4 | chat | 150 | 150/150 | 150/150 | 150/150 |
| h3 | Qwen3.8 | scene | 150 | 150/150 | 150/150 | 150/150 |
| h3 | Qwen3.8 | chat | 150 | 150/150 | 150/150 | 150/150 |
