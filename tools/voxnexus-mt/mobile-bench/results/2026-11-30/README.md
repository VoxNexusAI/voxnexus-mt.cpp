# Results of 2026-11-30: voxnexus-mt with the published model file

These are measurements of our engine alone, with the published Q4_0 file, on four Android phones: one CPU core, one thread, the 6 FLORES-200 inputs of [the benchmark](../../README.md). There are no competitors in these runs. The table of the [top-level README](../../../../../README.md#performance), of which the model card shows an extended version, compares our engine with 12 other deployments on other phones, with a pre-release model file: see [the results of 2026-11-26](../2026-11-26/README.md#model-card-table).

## Setup

| phone | SoC | Android | bench core | max frequency | CPU variant loaded |
| --- | --- | --- | --- | --- | --- |
| Galaxy S25 Ultra (SM-S938U1) | Snapdragon 8 Elite (SM8750) | 15 | CPU6 (largest capacity) | 4.47 GHz | armv8.6 (i8mm) |
| Pixel 10 | Google Tensor G5 | 16 | CPU7 (largest capacity) | 3.78 GHz | armv9.0 (SVE2) |
| Galaxy A34 (SM-A346N) | MediaTek MT6877 | 16 | CPU6 (largest capacity) | 2.60 GHz | armv8.2 (dotprod) |
| Galaxy A05s (SM-A057G) | Snapdragon 680 (SM6225) | 15 | CPU4-7 (`devices.json`) | 2.40 GHz | armv8.0 |

- **Model.** `VoxNexus-MT-0.6B-Q4_0.gguf` of [voxnexusai/VoxNexus-MT-0.6B-GGUF](https://huggingface.co/voxnexusai/VoxNexus-MT-0.6B-GGUF) at revision `9d18dba1`, SHA-256 `8e5bb023...` (`asset-sha256.json`). The file is identical to the one at the current revision `e5c0ab2c` (same SHA-256), which `models.json` pins; `9d18dba1` is from the repository history before the public release and no longer resolves on Hugging Face.
- **Build and harness** (`build-info.json`, `sessions.json`). One build from a clean tree at commit `50d6c6538` for all four phones; `bench.py` ran at the same commit.
- **Command.** `bench.py WORK --plan voxnexus-mt --serial SERIAL --out DIR` with the defaults: 2 warm-up and 6 measured calls per process, one process per input and mode, the cool-down gate before every speed call.
- **Phones.** Cloud phones of Android Device Streaming, one session per phone, from 17:57 to 18:24 UTC. All 48 processes (4 phones x 6 inputs x 2 modes) were accepted on the first attempt, and no measured speed call ended with the frequency cap below 95% of the maximum.
- **Galaxy A05s.** Its kernel pauses idle Cortex-A73 cores (core control): which of CPU4-7 can be bound changes from one moment to the next. The runner binds its one thread to the four Cortex-A73 cores, which share one frequency policy, and the thread may move between them.

## Main result

| phone | generation rate, median over the inputs | 6 requests, sum of the median wall times | peak PSS, largest over the inputs |
| --- | ---: | ---: | ---: |
| Galaxy S25 Ultra | 199.9 tok/s | 3915 ms | 517 MiB |
| Pixel 10 | 131.2 tok/s | 5845 ms | 506 MiB |
| Galaxy A34 | 60.1 tok/s | 13440 ms | 519 MiB |
| Galaxy A05s | 12.2 tok/s | 88406 ms | 439 MiB |

Median wall time per input (ms):

| phone | short-en-zh | short-zh-en | medium-en-zh | medium-zh-en | long-en-zh | long-zh-en |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Galaxy S25 Ultra | 147 | 164 | 398 | 370 | 1348 | 1489 |
| Pixel 10 | 221 | 249 | 593 | 549 | 2029 | 2204 |
| Galaxy A34 | 530 | 585 | 1382 | 1324 | 4629 | 4989 |
| Galaxy A05s | 3423 | 3737 | 9274 | 9280 | 30419 | 32273 |

The generation rate is (output tokens - 1) / (wall time - time to first token), see [the benchmark](../../README.md). Every value of every call is in `runs.csv`, the medians in `cells.csv`, the translations next to the FLORES references in `outputs.csv`.

## Notes

- **Outputs.** The two short inputs and `medium-zh-en` give the same translation on all four phones. The other three differ between CPU variants, which round differently: 536 output tokens in all on the S25 Ultra and the A34 (same translations), 538 on the Pixel 10 and the A05s.
- **Repeat.** A first round on other units of the S25 Ultra, the Pixel 10 and the A34, with a build of commit `51ca7e4d4` (same engine sources; the runners bound one core the same way), gave 187.9, 131.6 and 60.1 tok/s. The 6% between the two S25 Ultra units is in the range of the differences between cloud units of one phone model.
- **Engine versions.** The table "first port -> this version" of [tools/voxnexus-mt/README.md](../../../README.md#performance) was measured on 2026-11-24 and 2026-11-25 with a pre-release model file and 6 other requests. Its generation rates are close to these; its times for 6 requests are not comparable.
