# Results of 2026-11-26

These are the measurements of [the benchmark](../../README.md) on four Android phones: one CPU core, one thread, the 6 FLORES-200 inputs. Only speed and memory are measured. The outputs are in `outputs.csv` next to the references; they are not scored.

## Setup

| phone | SoC | bench core | max frequency | CPU variant loaded |
| --- | --- | --- | --- | --- |
| Galaxy A34 (SM-A346N) | MediaTek MT6877 | CPU6 (largest capacity) | 2.60 GHz | armv8.2 (dotprod) |
| Galaxy Z Flip4 (SM-F721U) | Snapdragon 8+ Gen 1 (SM8475) | CPU4 (`devices.json`) | 2.75 GHz | armv8.6 (i8mm) |
| Pixel 10 | Google Tensor G5 | CPU7 (largest capacity) | 3.78 GHz | armv9.0 (SVE2) |
| Galaxy S24 (SM-S921U) | Snapdragon 8 Gen 3 (SM8650) | CPU7 (largest capacity) | 3.40 GHz | armv8.6 (i8mm) |

- **Phones.** Cloud phones of Android Device Streaming. Every session ran on a phone reserved for it, so the 24 sessions used 26 physical units: one Z Flip4 session needed three (see "Repeats"). The units are identified only by a hash (`sessions.csv`).
- **Sessions.** 6 plans x 4 phones = 24 sessions, with at most 3 at the same time.
  - Each session runs our engine and two competitors, interleaved.
  - Each runs 36 processes: 3 models x 6 inputs x 2 modes, each process with 2 warm-up calls and 6 measured calls.
  - That gives 864 cells and 5184 measured calls.
  - Plans p1 to p6 ran from 00:51 to 10:14 UTC. Plan p5 (NLLB) ran again from 10:20 to 11:07 UTC (see "Changes during the run").
- **Builds** (`build-info.json`). Both builds are from clean trees, with the same options and the same sources.
  - Commit `8308729d6`: plans p1 to p4 and p6.
  - Commit `f8f947324`: plan p5. It changes only `ort-runner`.
  - Apart from `ort-runner`, two libraries differ, `libggml-base.so` and `libllama-common.so`, because they embed the commit they were built from. Between the two commits, git shows changes only in this directory. Every other file pushed to the phones is byte-identical. Every pushed file was checked by SHA-256 on the phone (`asset-sha256.json`).
- **Harness.** `bench.py` ran at the commit of the build of its session. The third attempt of one session ran at `2845ae9b3`, which changes only how connection failures are classified (`sessions.json`). The tables were made by `report.py` at the commit of this directory.

## Main result

Wall time per request, competitor / voxnexus-mt, as the geometric mean over the 6 inputs (each input compared within the same session). Above 1, the competitor is slower.

| model | A34 | Z Flip4 | Pixel 10 | S24 | geomean |
| --- | ---: | ---: | ---: | ---: | ---: |
| NLLB-200-distilled-600M (ORT int4) | 0.91 | 0.83 | 1.01 | 0.87 | 0.90 * |
| NLLB-200-1.3B (ORT int4) | 2.27 | 1.90 | 2.35 | 2.07 | 2.14 * |
| PLaMo-3-Translate-0.8B | 2.73 | 3.09 | 2.95 | 3.03 | 2.95 |
| MiLMMT-46-1B-v1.0 | 3.32 | 2.85 | 3.26 | 3.02 | 3.11 |
| Gemma-3-1B-IT QAT | 4.86 | 5.06 | 6.78 | 5.20 | 5.43 |
| HY-MT2-1.8B (Q4_0) | 5.94 | 5.93 | 6.00 | 6.10 | 5.99 |
| Index-Translate-2B | 6.63 | 7.29 | 7.44 | 7.28 | 7.15 |
| Qwen3.5-2B | 7.10 | 7.72 | 7.80 | 7.77 | 7.59 |
| GemmaX2-28-2B-v0.2 | 9.18 | 9.65 | 9.21 | 9.47 | 9.37 |
| Tower-Plus-2B | 9.58 | 10.04 | 9.81 | 9.86 | 9.82 |
| PLaMo-3-Translate-2B | 9.56 | 10.53 | 9.91 | 10.10 | 10.02 |
| HY-MT2-1.8B 1.25-bit (STQ1_0) | 9.34 | 9.55 | 10.56 | 11.29 | 10.16 |

\* NLLB leaves out whole sentences of the multi-sentence inputs. Its output is 0.42 to 0.54 of the reference length on 3 of 6 inputs (600M) and 1 of 6 (1.3B), so those requests end sooner. Every other model, ours included, stays at 0.79 or more (`summary.md`, "Output length"). Generation rate and time to first token do not depend on the output length.

The other metrics, as geometric means over the 4 phones:

| model | generation rate, ours / model | conservative ** | time to first token, model / ours | peak PSS, model / ours |
| --- | ---: | ---: | ---: | ---: |
| NLLB-200-distilled-600M | 1.67 | 1.53 | 0.55 | 1.78 |
| NLLB-200-1.3B | 3.12 | 2.94 | 1.52 | 2.88 |
| PLaMo-3-Translate-0.8B | 3.26 | 3.16 | 2.27 | 1.29 |
| MiLMMT-46-1B-v1.0 | 3.82 | 3.69 | 2.39 | 1.56 |
| Gemma-3-1B-IT QAT | 7.27 | 7.06 | 2.69 | 2.10 |
| HY-MT2-1.8B (Q4_0) | 7.53 | 7.24 | 4.97 | 2.30 |
| Index-Translate-2B | 8.67 | 8.42 | 5.79 | 2.55 |
| Qwen3.5-2B | 8.74 | 8.50 | 5.79 | 2.55 |
| GemmaX2-28-2B-v0.2 | 11.64 | 11.32 | 6.02 | 3.42 |
| Tower-Plus-2B | 11.81 | 11.48 | 7.35 | 3.43 |
| PLaMo-3-Translate-2B | 10.35 | 10.07 | 8.99 | 3.45 |
| HY-MT2-1.8B 1.25-bit | 8.38 | 8.07 | 15.71 | 1.15 |

\*\* Conservative: our generation rate, which includes all the work per token (sampling, output), against the competitor's decoder step alone (`decode_tps` of its runner).

- **llama.cpp runner.** Outside the decoder step it spends 0.1% to 1.2% of a step, on llama.cpp's sampler chain; the most is HY-MT2 with its repetition penalty.
- **ONNX Runtime runner.** It spends 2% to 8% (NLLB-1.3B 2.0-4.5%, 600M 3.7-8.4%), on the argmax over the 256k logits of NLLB and the handling of the ONNX Runtime outputs.
- **Both ratios.** The generation rate divides the tokens after the first by the time after the first token, which also holds the step that produces the end-of-sequence token. `decode_tps` does not have this step.

The values per phone, the absolute generation rates and the peak PSS in MiB are in `summary.md`.

Absolute values of our engine on one thread:

| | A34 | Z Flip4 | Pixel 10 | S24 |
| --- | ---: | ---: | ---: | ---: |
| generation rate (tokens/s) | 60.2 | 60.5 | 130.3 | 130.5 |
| peak PSS (MiB) | 519 | 520 | 506 | 514 |

NLLB-200-distilled-600M is the only model with a shorter time to first token than ours. Its encoder is smaller than our 12-layer encoder.

## Model card table

The table of the [top-level README](../../../../../README.md#performance), of which the model card shows an extended version, averages these cells over the 4 phones and the 6 inputs:

| column | computed from |
| --- | --- |
| decode tok/s, first token ms, request ms, output tokens | `decode_tps`, `ttft_ms`, `wall_ms` and `output_tokens` of the speed cells with `used` = True (`cells.csv`), averaged |
| relative throughput | `decode_tps` of the model / that of voxnexus-mt in the same session, phone and input, geometric mean over the 24 pairs |
| mean peak PSS | the largest `pss_peak_kb` of the measured memory calls of each session (`runs.csv`, cells with `used` = True), averaged over the sessions |

- **`decode_tps`.** The speed each runner measures for its decoder steps: steps / decode time. For our engine the decode time comes from the library API and includes sampling; for the other runners it is the decoder step alone (see "Both ratios" above).
- **The 12 other rows** come from these files alone.
- **Our row** also averages 12 sessions run on 2026-11-26 and 2026-11-27 on the same four phones, with the same model file and protocol, whose other rows are not published: 36 sessions and 216 cells in all. The 24 sessions here give:

| | top-level README | these 24 sessions |
| --- | ---: | ---: |
| decode tok/s | 97.77 | 97.54 |
| first token ms | 489.1 | 490.3 |
| request ms | 1,570.7 | 1,572.5 |
| output tokens | 88.6 | 88.6 |
| mean peak PSS MiB | 515.4 | 515.7 |

## Thermal and frequency

- **Gate.** Every measured and warm-up speed call waited for thermal status 0 and a frequency cap of at least 95% of the core's maximum. All 2592 measured speed calls started at 95.5% of the cap or more, and no wait reached the 180 s limit. The gates waited 2.8 h inside the processes and 1.8 h between them.
- **Throttling inside a call.** A long call can still heat the core until the cap drops. The A34 never lowered its cap. On the other phones, 6% or fewer of our calls ended below 95%, against up to 58% for the competitors. The share per model and phone is in `summary.md`. This is part of the competitors' cost: a request of 30 to 110 s on one core heats the phone.
- **Anchor stability.** Our engine's wall time (geomean over the inputs) stayed within 4.1% of its phone's median in every session, so no session met the pre-registered rerun rule (`sessions.csv`).

## Cross-check with llama-bench

`crosscheck.py` ran the official `llama-bench -t 1 -p 64 -n 64 -r 3 --poll 0` on the bench core of each phone (`crosscheck.json`).

Decoding speed of this repository relative to unmodified upstream llama.cpp `af5c5834`, same model file:

| model | A34 | Z Flip4 | Pixel 10 | S24 | geomean |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3.5-2B | 1.006 | 1.027 | 0.993 | 1.011 | 1.009 |
| GemmaX2-28-2B-v0.2 | 0.936 | 1.069 | 1.003 | 1.001 | 1.001 |

This repository does not slow the competitors down on average. Single runs on the A34 and the Z Flip4 differ by up to 7% in both directions. These models only use code that this repository shares with upstream; its changes concern the T5Gemma 2 architecture, x86 AMX and an SVE path that is not taken here.

HY-MT2-1.8B, 1.25-bit on pull request 22836 / Q4_0 on this repository:

| | A34 | Z Flip4 | Pixel 10 | S24 |
| --- | ---: | ---: | ---: | ---: |
| prompt processing (64 tokens) | 0.37 | 0.30 | 0.26 | 0.27 |
| decoding (64 tokens) | 0.88 | 1.03 | 0.95 | 0.76 |

**Runners against llama-bench.**

- **Decoder step.** On the short inputs, the decoder step of the runners runs at 0.93 to 1.12 of the `llama-bench` decoding rate, within 3% for most model and phone pairs.
- **Generation rate.** Over all inputs, the generation rate is 0.85 to 1.07 of it, outside 0.9 for three pairs: HY-MT2 Q4_0 on the S24 and the 1.25-bit file on the Pixel 10 and the S24. The rate includes sampling, and the medium and long inputs make longer calls on longer contexts, during which the fast phones lower the cap (see "Thermal and frequency"). `llama-bench` decodes 64 tokens from an empty context and does not sample.
- **Pre-registered check.** It asked for 10%. 13 of 16 pairs meet it; the three exceptions are the ones above.

## Repeats

One session needed repeats: the Z Flip4 session of plan p3, with PLaMo-3-Translate-2B and Qwen3.5-2B, the slowest pair on the slowest phone.

- **Attempt 0.** It reached the 2-hour limit of a cloud phone session at 1 h 59 min, during the input `long-zh-en`. Its 6 open processes failed with connection errors (adb exit codes 255, then 1 with "device not found").
- **Attempt 1.** It ran the speed group of `long-zh-en` again on another unit.
- **Attempt 2.** It ran the memory group on a third unit. That attempt ran `bench.py` at `2845ae9b3`, because the earlier commit had not recognized exit code 1 as a connection failure. For the records of `8308729d6`, a connection failure is adb's exit code 255 or adb's own error message on stderr (column `error` in `cells.csv`).

Each group was run again for all three models, so every comparison stays within one attempt. The 6 replaced cells remain in `cells.csv` with `used` = False. No other process failed, and no cell is missing.

## Changes during the run

**1. Gate before every call.** A first run used the cool-down gate only before each process. It was stopped after 10 sessions, and its data is not used here.

- **What it showed.** On the Pixel 10, the Z Flip4 and the S24, the frequency cap of the bench core fell to 55% to 64% of its maximum during the competitor processes, while our short calls kept full speed. The A34 never throttled.
- **Effect.** On the Pixel 10, Tower-Plus-2B took 28.5 s for `long-en-zh` at a 2.07 GHz cap. With the gate before every call it takes 18.2 s at 3.78 GHz, and its wall ratio fell from 11.05 to 9.81.
- **Check on the A34.** The A34 ratios did not change (9.56 and 9.58 for Tower-Plus-2B).
- **Fix.** The gate before every call was added in `8308729d6`, and all 24 sessions were run again.

**2. Plan p5 run again.** After the 24 sessions, `ort-runner` was changed (`f8f947324`) to decode the partial output with SentencePiece only until it is visible, instead of after every token.

- **Why it was suspected.** It was suspected of the larger time outside the decoder step that NLLB shows.
- **Result.** Plan p5 ran again on all phones. The outputs are byte for byte the same, and the rates changed by less than 1%. The commit message of `f8f947324` overstates the effect.
- **Which data is used.** The results above use the second run of plan p5.

## Limits

- **Our engine.** Its rows were measured with a pre-release Q4_0 file of the model (SHA-256 `c20000d5...`, see `asset-sha256.json`). The published GGUF (SHA-256 `8e5bb023...`), which `prepare_models.py` now downloads, has the same tensor types and shapes, so the speed per generated token is the same; 14 of its 237 tensors differ, in the last two encoder and decoder layers. With the default settings of the library, 3 of the 6 inputs give the same translation with both files; the other 3 differ in wording, and their lengths change by -2% to +3% (536 against 529 output tokens over the 6 inputs, x86-64 host). Our engine alone was measured again with the published file on 2026-11-30 ([results](../2026-11-30/README.md)); the ratios to the competitors were not. Everything for the competitors can be reproduced as it was run: files, prompts, runtimes and the protocol.
- **Scope.** One thread on one core, which is not the fastest configuration of any engine. Only speed and memory; translation quality is not measured.
- **Inputs.** 6 inputs, translated in both directions between English and Chinese. Other languages and longer documents can give other ratios.
- **Runtimes.** NLLB runs on ONNX Runtime with 4-bit weights, because llama.cpp has no NLLB architecture. HY-MT2 1.25-bit runs on the unmerged pull request that its file needs.
- **Cloud phones.** Every session ran on another physical unit, of a fleet whose ambient conditions are unknown. The ratios compare models within one session, so the unit does not affect them. The absolute values can differ between units by a few percent.

## Files

| file | content |
| --- | --- |
| `summary.md` | all tables, per phone |
| `cells.csv` | one row per cell (phone, session, attempt, model, input, mode): medians, tokens, CPU variant, gate waits, frequency caps, acceptance |
| `runs.csv` | every measured call |
| `outputs.csv` | the output of every model for every input and phone, with the FLORES reference and the length ratio |
| `sessions.csv`, `sessions.json` | sessions, attempts, physical units (hashed), cores, harness commits, anchor stability |
| `crosscheck.json` | the llama-bench cross-check |
| `build-info.json`, `asset-sha256.json` | the two builds and their sessions, and the SHA-256 of every file pushed to the phones |
