# Mobile benchmark: voxnexus-mt and other translation models

This directory measures the speed and memory of `voxnexus-mt` and 12 other translation models (11 models, one of them in 2 formats) on Android phones. Every step is a script with pinned inputs:

- the model files
- the runtimes and their build options
- the inputs and the prompts
- the protocol and the acceptance rules

Anyone with the same phones can regenerate the same files (same SHA-256) and repeat the measurements. Results of our runs are in [results/](results/).

What is measured: wall time per request, time to the first generated token, generation rate and peak memory (PSS), on one CPU core with one thread. What is not measured: translation quality. The outputs are published next to the FLORES references for inspection, but they are not scored.

## Models

| id | model | file | runtime |
| --- | --- | --- | --- |
| `voxnexus-mt` | voxnexus-mt 0.6B (this repository) | published Q4_0 GGUF, all tensors Q4_0 | this repository |
| `plamo08b-q4` | PLaMo-3-Translate-0.8B | official Q4_0 GGUF | this repository |
| `plamo2b-q4` | PLaMo-3-Translate-2B | official Q4_0 GGUF | this repository |
| `gemma1b-qat` | Gemma-3-1B-IT | official QAT Q4_0 GGUF | this repository |
| `hymt125` | HY-MT2-1.8B | official 1.25-bit GGUF (STQ1_0) | llama.cpp pull request 22836 |
| `hymt18b-q4` | HY-MT2-1.8B | Q4_0, converted here | this repository |
| `index2b-q4` | Index-Translate-2B | Q4_0, converted here | this repository |
| `qwen2b-q4` | Qwen3.5-2B | Q4_0, converted here | this repository |
| `tower2b-q4` | Tower-Plus-2B | Q4_0, converted here | this repository |
| `gemmax2b-q4` | GemmaX2-28-2B-v0.2 | Q4_0, converted here | this repository |
| `milmmt1b-q4` | MiLMMT-46-1B-v1.0 | Q4_0, converted here | this repository |
| `nllb600m-int4` | NLLB-200-distilled-600M | ONNX, 4-bit weights | ONNX Runtime 1.29.0 |
| `nllb13b-int4` | NLLB-200-1.3B | ONNX, 4-bit weights | ONNX Runtime 1.29.0 |

Pinned revisions, files, licenses and expected checksums are in:

- [models.json](models.json) (sources, recipes, expected SHA-256 and tensor digests)
- [hf-files.json](hf-files.json) (every Hugging Face file with its revision, size and SHA-256)
- [pins.json](pins.json) (runtimes, NDK, CMake options, FLORES-200)

The model weights are not part of this repository. Their licenses are linked in `models.json`.

How the model files are made:

- **Official files.** They are used where the vendor publishes a 4-bit GGUF, and for our engine ([voxnexusai/VoxNexus-MT-0.6B-GGUF](https://huggingface.co/voxnexusai/VoxNexus-MT-0.6B-GGUF)).
- **Our own Q4_0.** Otherwise the Hugging Face checkpoint is converted with `convert_hf_to_gguf.py --outtype f16` and `llama-quantize Q4_0` of this repository. This is the default Q4_0 mix: the output or embedding matrix stays in Q6_K where llama.cpp chooses so. The summary lists the type per model.
- **NLLB.** llama.cpp has no NLLB architecture, so NLLB is exported with optimum. Its weights become 4-bit with ONNX Runtime's `MatMulNBits` and `GatherBlockQuantized`: block 32, symmetric, int8 activations, the analogue of Q4_0 with Q8_0 activations.

## Runtimes

| runtime | used for | source |
| --- | --- | --- |
| this repository | voxnexus-mt and every GGUF competitor except HY-MT2 1.25-bit | the commit of this directory |
| `stq1_0` | HY-MT2 1.25-bit | llama.cpp pull request 22836 at `f8b355a9` |
| `upstream` | the cross-check only | unmodified llama.cpp `af5c5834` |
| `ort` | NLLB | official `onnxruntime-android` 1.29.0 |

**This repository.** Every GGUF model except the 1.25-bit one runs on the same Android build of this repository, so differences between GGUF models come from the models, not from the runtime.

**`stq1_0`.** The official 1.25-bit file needs the STQ1_0 kernels of [pull request 22836](https://github.com/ggml-org/llama.cpp/pull/22836), which is not merged. The benchmark uses its revision `f8b355a9` (2026-06-05). That revision assigns `GGML_TYPE_STQ1_0 = 42`, the type id stored in the official file. Later revisions of the pull request moved the type to 43 and cannot load the file. If the commit is no longer available from the fork, `build.sh` applies [patches/pr22836-f8b355a9.diff](patches/pr22836-f8b355a9.diff) to upstream `7c158fbb` and checks that the result has the git tree id of `f8b355a9`.

**`upstream`.** It is used only by `crosscheck.py`, to show that this repository does not slow the competitors down.

**Build options.** Every llama.cpp tree is built with the same CMake options (`pins.json`): `GGML_BACKEND_DL=ON`, `GGML_CPU_ALL_VARIANTS=ON`, repacking on, KleidiAI off, OpenMP off. The phone loads the CPU variant that matches its features (dotprod, i8mm, SVE), and every run records which one. The runners in [runners/](runners/) are built against each tree with NDK r29 (`29.0.14206865`). They are not part of the main build.

## Inputs

There are 6 inputs from the FLORES-200 devtest split: short, medium and long, each translated English to Chinese and Chinese to English. [make_cases.py](make_cases.py) chooses them deterministically:

- long: the whole article closest to 120 English words
- medium: 2 consecutive sentences of another article, closest to 40 words
- short: 1 sentence of a third article, closest to 10 words

The chosen texts are stored in [cases/flores-6.json](cases/flores-6.json).

FLORES-200 is licensed under CC BY-SA 4.0 (NLLB Team et al., 2022, https://github.com/facebookresearch/flores). `cases/flores-6.json` and the prompts derived from it are under the same license.

Each model gets the prompt of its model card ([templates.json](templates.json)): its chat template, or the raw prompt where the card uses one. [make_prompts.py](make_prompts.py) renders it with the model's own tokenizer at the pinned revision. It stores the token ids, the end-of-sequence ids and the repetition penalty of the model's `generation_config.json` in [prompts/](prompts/).

The runner checks that the runtime tokenizer gives the same ids. The official Gemma-3-1B QAT file is the one exception: its tokenizer splits the chat template differently, so that runner takes the ids of the chat template directly (see `use_input_ids` in the prompt files).

## Protocol

**Per session.** One session runs our engine and two competitors (a plan in [plans.json](plans.json)) on one phone, interleaved.

**Execution settings:**

- one CPU core (the one with the largest `cpu_capacity`, or the override in [devices.json](devices.json)), 1 thread for both prompt processing and decoding. On the Galaxy A05s the kernel pauses idle big cores (core control), so that a single one cannot always be bound: there the thread is bound to the cluster of its four identical Cortex-A73 cores, which share one frequency policy, and may move between them
- idle threads sleep (`poll` 0)
- greedy decoding with the model's own repetition penalty; for our engine the default of the library, 1.05 up to v0.1.1 (the results of 2026-11-26 and 2026-11-30) and 1.0 since v0.1.2
- at most 512 output tokens
- 180 s per request

**Processes.**

- Each (model, input, mode) runs in its own process: 2 warm-up calls, then 6 measured calls.
- Speed and memory run in separate processes. The memory process samples `Rss`, `Pss` and `SwapPss` of `/proc/self/smaps_rollup` every 20 ms.
- For each input and mode, the models of the session run back to back in a rotated order.

**Thermal and frequency.** Phones throttle silently: the kernel lowers the frequency cap of a core (`scaling_max_freq`) while the Android thermal status still reads 0. A competitor call can take a minute on one core. Eight such calls back to back lower the cap of some phones to about 55% of the maximum, while our engine's calls of a few seconds do not. Without a gate, long calls would be measured on a slower core than short ones.

- **Cool-down gate.** A call starts only when the thermal status is 0 **and** the cap of the bench core is at least 95% of its hardware maximum (`cpuinfo_max_freq`). The gate waits at most 180 s.
  - The runner applies it before every call of a speed process, warm-up calls included (`cool_wait_ms`; `cool_capped` if the 180 s passed first).
  - [bench.py](bench.py) applies it before every process (`cool_wait_s`, `start_capped`).
  - Memory processes have no gate inside the process, because peak memory does not depend on the clock.
- **Recording.** Every call records the cap before and after it (`max_freq_khz`). A long call can still heat the core until the cap drops; this is part of that model's cost and is reported per cell (`calls_capped_at_end`, `lowest_cap_at_end`) and per model in the summary.

**Acceptance.** Every call is checked by `validate()` in [protocol.py](protocol.py):

- one thread on the bound core (or cluster), verified for every thread of the process
- the expected input
- status `ok`: stopped at the end-of-sequence token, non-empty valid UTF-8, no control tokens in the text
- the same output in every call
- plausible timings
- memory samples present in memory runs

**Pre-registered rules:**

- A process that fails validation or hits the 512-token limit is reported as failed. It is not dropped and not replaced by another input.
- A process is repeated only after a connection failure, and only if the calls it returned are valid (`retryable()` in [protocol.py](protocol.py)). A connection failure means that the shell did not report the runner's exit code: bench.py prints it after the runner (`BENCH_EXIT`), or the host timed out. A cloud phone session that reaches its time limit is one example.
  - A connection failure ends the attempt.
  - The next attempt on the same output directory runs the open inputs and modes again for all models of the session, so each comparison stays within one attempt.
  - Every attempt is kept (`attempt`, `used`, `transport_error` in `cells.csv`).
- A session is repeated once if the geometric mean of our engine's wall time over the 6 inputs is more than 10% away from the median of all sessions on that phone (`sessions.csv`, column `rerun`).

**Metrics.** Every runner computes them the same way:

| metric | definition |
| --- | --- |
| wall time | from the call until the last token |
| time to first token | from the call until the first generated token |
| generation rate | (output tokens - 1) / (wall time - time to first token) |
| peak PSS | in the memory process |

Each cell is the median of the 6 measured calls. A competitor's ratio to our engine is the geometric mean over the 6 inputs of the per-input ratios within the same session.

The runners also record their own model timings: `prefill_ms`, `decode_ms` and `decode_tps` (decoder steps / `decode_ms`). For our engine `decode_ms` comes from the public API and includes sampling; for the other runners it does not. The decode speed of the [top-level README](../../../README.md#performance) and of the model card is `decode_tps`, see [how that table is computed](results/2026-11-26/README.md#model-card-table).

## Reproduce

Requirements:

- Linux x86-64, CMake, git, Python 3.13
- the Android NDK `29.0.14206865`
- adb and a phone with USB debugging (or any device adb can reach)

```sh
B=tools/voxnexus-mt/mobile-bench
WORK=/path/to/work

python3 -m venv $WORK/venv && $WORK/venv/bin/pip install --extra-index-url https://download.pytorch.org/whl/cpu -r $B/requirements.txt
python3 -m venv $WORK/venv-nllb && $WORK/venv-nllb/bin/pip install --extra-index-url https://download.pytorch.org/whl/cpu -r $B/requirements-nllb.txt

ANDROID_NDK=/path/to/ndk/29.0.14206865 $B/build.sh $WORK          # runtimes, runners, host tools
cd $B
$WORK/venv/bin/python prepare_models.py $WORK --nllb-python $WORK/venv-nllb/bin/python
$WORK/venv/bin/python make_prompts.py $WORK --check                # prompts/ reproduced byte for byte

$WORK/venv/bin/python bench.py $WORK --serial SERIAL --plan p1 --out $WORK/runs/PHONE/p1    # p1 ... p6
$WORK/venv/bin/python crosscheck.py $WORK --serial SERIAL --out $WORK/crosscheck/PHONE
$WORK/venv/bin/python report.py $WORK $WORK/report $WORK/runs/*/*
```

Notes on the steps:

- **Model files.** `prepare_models.py` downloads the pinned files from Hugging Face and checks every SHA-256.
  - The gated repositories (Gemma and VoxNexus-MT) need `HF_TOKEN` of an account that accepted their licenses on the model pages.
  - `--hf-mirror` and `--search` take local copies instead of downloading; they are checked the same way.
  - It stops when a produced file does not match `models.json`.
- **Reproducibility.** Conversions run with `PYTHONHASHSEED=0`, and the host `llama-quantize` is built with `GGML_NATIVE=OFF`, so the files do not depend on the build machine. [gguf_digest.py](gguf_digest.py) prints digests of the tensors and the metadata of a GGUF file, to locate a difference.
- **Our engine.** Its row uses the published GGUF. The results of 2026-11-26 were measured with a pre-release file of the model, see [their limits](results/2026-11-26/README.md#limits); our engine alone was measured with the published file on 2026-11-30 (`--plan voxnexus-mt`, [results](results/2026-11-30/README.md)).
- **Phones.** Our runs used cloud phones of Android Device Streaming. `bench.py` only needs an adb serial, so a phone on USB works the same way.

## Files

| file | content |
| --- | --- |
| `build.sh` | builds the runtimes, the runners and the host tools, writes `build-info.json` |
| `prepare_models.py`, `quantize_nllb.py`, `gguf_digest.py` | model files and their checks |
| `make_cases.py`, `make_prompts.py`, `templates.json` | inputs and prompts |
| `bench.py`, `protocol.py`, `crosscheck.py`, `report.py` | measurement, acceptance rules, cross-check, summary |
| `runners/` | `llama-runner` (llama.cpp), `voxnexus-runner` (this library), `ort-runner` (ONNX Runtime) and the shared `telemetry.hpp` |
| `results/` | our runs: tables, every measured call, the outputs, build and asset checksums |
