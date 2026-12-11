# A draft count per step: Gemma 4 on one GPU

This note measures `dev.speculative.adaptive`, a draft count per step chosen by the scheduler from the load and the acceptance it measures ([architecture.md](../../../docs/architecture.md#speculative-decoding)), against fixed counts, with family K of `bench/engines/drive.py`: at k = 5 over the counts 1, 2, 3 and 5, and at k = 7 over 1, 2, 3, 5 and 7 with `dev.speculative.adaptive_cap` at [24, 5] (no count above 5 past 24 decode rows). `bench/reports/check.py` checks this folder.

**What ran.** llm-mini-infer's GPU tests' image `sha256:c93f0837a92a5f95cd55a96351377b2b3bcaac228d80da7de29d0a9eb8cf2d46`, built from this change's code. On chat the adaptive arms ran again on the policy before this change: the merge base's Python package on the same image, which has no cap, so its k = 7 arm runs uncapped. `RedHatAI/gemma-4-31B-it-FP8-block` with `google/gemma-4-31B-it-assistant`, at the revisions the [v0.8.0 manifests](../v0.8.0/manifests/) record. Context 8,184, 64 sequences, batch invariance on (its default at this context), the image's configuration (structured output on, every step split into a forward graph and a sampling graph). One host: an NVIDIA RTX PRO 6000 Blackwell Server Edition at its 600 W power limit (read before and after every server), driver 595.112.07, CUDA 13.2, on an AMD EPYC 9355 host with 13.6 cores of CPU quota; the GPU control (`bench/engines/gpu_control.py`) gave 407.8 bf16 TFLOPS at the start and 408.0 at the end. Clients: `bench/load/run.py` on the same host over the loopback interface, streaming, temperature 0, seed 0.

**Loads.** Scene, the synthetic image workload with a strict JSON schema, at 1, 8, 16, 24, 32 and 64 in flight (150 requests at 1, 60 s each above); chat, 1,024-token prompts and 256-token replies under `ignore_eos`, at 1 (80 requests), 16 and 64; `mixed-c64`, 32 chat and 32 scene clients at once. Scene from 1 to 32 in flight ran on one server per arm through the loads in turn, the arms one after another; at 64 in flight each arm ran each load on a new server, three times, the arms' order rotated each pass; chat at 1 and 16 on one server per arm, once.

Output tokens per second (at 64 in flight the mean and range of three runs; the mixed load: both clients'):

| load | k = 3 | k = 5 | k = 7 | adaptive, k = 5 | adaptive, k = 7, capped |
|---|---|---|---|---|---|
| scene, 1 in flight | 132.9 | 163.0 | 175.8 | 162.7 | 175.4 |
| scene, 8 | 777.0 | 902.7 | 959.8 | 902.7 | 955.2 |
| scene, 16 | 1,240.4 | 1,366.6 | 1,366.6 | 1,367.0 | 1,366.6 |
| scene, 24 | 1,453.9 | 1,508.4 | 1,531.4 | 1,499.5 | 1,536.5 |
| scene, 32 | 1,635.8 | 1,724.3 | 1,646.0 | 1,724.3 | 1,710.6 |
| scene, 64 | 1,907.8 (1,906.1–1,911.2) | 1,862.1 (1,854.6–1,868.2) | 1,814.9 (1,803.0–1,820.8) | 1,905.8 (1,901.5–1,910.3) | 1,886.6 (1,877.5–1,900.7) |
| mixed, 64 | 1,221.1 (1,212.7–1,232.6) | 1,197.2 (1,192.4–1,206.2) | 1,130.2 (1,129.3–1,131.5) | 1,212.0 (1,201.5–1,218.0) | 1,206.4 (1,200.4–1,209.4) |

Per-request latency on scene, end to end, mean in ms:

| in flight | k = 3 | k = 5 | k = 7 | adaptive, k = 5 | adaptive, k = 7, capped |
|---|---|---|---|---|---|
| 1 | 1,716 | 1,399 | 1,296 | 1,400 | 1,298 |
| 8 | 2,364 | 2,065 | 1,960 | 2,065 | 1,958 |
| 16 | 3,039 | 2,755 | 2,750 | 2,740 | 2,749 |
| 24 | 3,602 | 3,486 | 3,414 | 3,481 | 3,407 |
| 64 | 8,010 | 8,138 | 8,356 | 8,021 | 8,030 |

Chat, output tokens per second, against the policy before this change (at 64 in flight three runs, k = 5 one):

| load | k = 5 | adaptive, k = 5 | before | adaptive, k = 7, capped | before, uncapped |
|---|---|---|---|---|---|
| chat, 1 in flight | | 67.1 | 67.1 | 65.5 | 65.5 |
| chat, 16 | | 529.1 | 529.1 | 524.8 | 524.8 |
| chat, 64 | 661.3 | 758.0 (750.9–763.7) | 763.7 (763.7–763.7) | 702.6 (699.7–704.0) | 691.2 (686.9–695.5) |

The counts each adaptive arm verified in the load's busiest row bucket (the step samples of `/debug/engine`: decode-only and mixed steps together, all runs):

| load | adaptive, k = 5 | adaptive, k = 7, capped |
|---|---|---|
| scene, 1 to 8 in flight | 5: 99% | 7: 99% |
| scene, 16 and 24 | 5: 98% | 7: 98% |
| scene, 32 | 5: 98% | 5: 98% |
| scene, 64 | 3: 67%, 5: 32% | 3: 64%, 5: 34% |
| mixed, 64 (scene's half) | 3: 96%, 5: 3% | 3: 95%, 5: 3% |
| chat, 16 | 3: 64%, 5: 35% | 3: 77%, 7: 21% |
| chat, 64 | 1: 61%, 3: 33% | 1: 92% |

**Start-up and memory** (each server's log; the median of its servers): k = 5 had 3,907 KV pages of 12.5 MiB, captured 112 CUDA graphs and was ready in 20.3 s; k = 7 3,855 pages, 112 graphs, 21.1 s; adaptive k = 5 3,871 pages, 472 graphs (each count's decode graphs and the token buckets' sampling graphs), 24.1 s; adaptive k = 7 with the cap 3,795 pages, 592 graphs, 26.4 s.

**Replies.** Greedy at temperature 0, compared by each answer's digest against k = 5's: from 1 to 32 in flight every reply of every arm is k = 5's. At 64 in flight k = 5's own runs differ: up to 2 of about 650 scene replies, and on the mixed load's scene half 117 of 305 agree between two of its runs. There the shared prefix's refined copy (`runner.cuda.fp8_cold_prefill: reuse`) reaches the ramp's first requests or not by step timing. Each arm's run agrees with one of k = 5's on all but up to 6 replies, except one run each of k = 7 and adaptive k = 5 that fell on the timing no k = 5 run did. On chat at 64 in flight, against k = 5's one run, adaptive k = 5 agrees on 900 of 912 replies and the capped arm on 818 of 892, as the policy before this change does (900 of 912, 810 of 878). This report's replies ran under `runner.cuda.fp8_cold_prefill: reuse`, since retired: every prompt is now computed and reused on the FP8 path, so no refined copy reaches some requests and not others.

**Reading.**
- k = 7 serves the low end: 7.4% lower latency than k = 5 at one request in flight and 5.1% at 8. It pays up to 24 in flight (+1.5% tokens per second on scene at 24) and loses from 32 (−4.5%): from 29 decode rows a step that carries one arrival's prefill (about 290 tokens) crosses from token bucket 512 to 640 at 7 and not at 5. The policy prices a count on decode-only steps, where 7 still wins at 32 rows; the cap keeps 7 out of those buckets. With it the k = 7 arm keeps k = 7's latency from 1 to 24 in flight (−7.2%, −5.2%, −0.2% and −2.2% against k = 5), comes within 0.8% of k = 5's tokens per second at 32 and is 1.3% above them at 64. At 32 in flight that is the table's server, carried through the lower loads as every arm's was; on two new servers the capped arm gave 1,688.0 and 1,692.7, its 32-row bucket on 3 for a fifth of its steps (k = 5 did not run on new servers there). A capped bucket drafts its count: drafting 7 there as well, so that a step moving to a bucket below the cap need not raise, gave 1,662.9 on both of two such new servers (−1.6%), for the drafter's two extra passes on every step.
- At 64 in flight both adaptive arms choose between 3 and 5 in the 64-row bucket. Their decode-only rates there lie within the policy's 3% hysteresis while k = 3 delivers 2.5% more than k = 5, so the bucket's count follows its history: it ran 3 on 50 to 88% of its 64-row steps from run to run, in both arms, and a run's generated tokens per busy second follow that share (the capped run at 88% matched k = 3's). Both arms land between k = 5 and k = 3: the capped arm is 1.1% behind k = 3 on scene and 1.2% on the mixed load (where k = 3's own runs spread ±0.8%), adaptive k = 5 0.1% and 0.7%. Their per-request latency on scene at 64 is within about 0.1% of each other and 0.3% of k = 3's.
- On chat under load the count per step gains 14.6% over k = 5 at 64 in flight (adaptive k = 5), and the capped k = 7 arm 6.2%. Against the policy before this change adaptive k = 5 is within its runs' spread on chat (−0.7% at 64 in flight) and the capped arm gains 1.6% on the uncapped one.

The setting stays off by default.

**Running it again.** On a host with this GPU, from the GPU tests' image of the commit (`tests/gpu-image.Dockerfile`), with the two models in its Hugging Face cache:

```bash
python3 bench/engines/drive.py --out results/engines --model gemma --family K --engines ours --arm ours-k3 --arm ours --arm ours-k7 --arm ours-adaptive --arm ours-k7-adaptive-cap
```

That commit had `dev.speculative.draft_overrides` off by default. From a tree where it is on, these arms draft from its table, and their numbers differ from the ones above.
