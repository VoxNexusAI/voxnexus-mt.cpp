# Competitor evaluation

Use this guide to reconstruct the technical report's competitor tables from the published direction scores, or to evaluate new translations with the same datasets and metrics.

## Recompute the report tables

From `evaluation/`, run:

```bash
python3 report_benchmarks.py
python3 report_benchmarks.py --list
```

The first command recomputes the competitor table entries and quantization differences from [the published direction scores](competitor-direction-scores.csv.gz). It checks agreement at the report's printed precision. The second lists the model IDs, matched coverage, runtimes, and Hugging Face revisions. These commands require only Python and the files in this checkout.

## Models and coverage

| Model | `--competitor` | Matched coverage | Inference runtime |
|---|---|---|---|
| [Tower-Plus-2B](https://huggingface.co/Unbabel/Tower-Plus-2B/tree/4d779ca939174189c0677d4a75642d36d6a33b66) | `tower-plus-2b` | C15 | Transformers |
| [GemmaX2-28-2B-v0.2](https://huggingface.co/xiaomi-research/GemmaX2-28-2B-v0.2/tree/a38074603ec50dbf2624b9b74c5ce358c4f28bfb) | `gemmax2-28-2b` | C27 | Transformers |
| [MiLMMT-46-1B-v1.0](https://huggingface.co/xiaomi-research/MiLMMT-46-1B-v1.0/tree/4fc480b6c58dec29c159dcdf9fde0f6d5c354995) | `milmmt-46-1b` | C28-M | Transformers |
| [PLaMo-3-Translate-0.8B](https://huggingface.co/pfnet/plamo-3-translate-0.8b/tree/c5a33c561bc6a4fbac38c3460bbb384e15c0b231) | `plamo-3-0.8b` | C28-P | Transformers |
| [PLaMo-3-Translate-2B](https://huggingface.co/pfnet/plamo-3-translate-2b/tree/1df825232e862b1e338c24f46be51921d415d787) | `plamo-3-2b` | C28-P | Transformers |
| [NLLB-200-Distilled-600M](https://huggingface.co/facebook/nllb-200-distilled-600M/tree/f8d333a098d19b4fd9a8b18f94170487ad3f821d) | `nllb-600m` | C32 | Transformers (FP32) |
| [NLLB-200-1.3B](https://huggingface.co/facebook/nllb-200-1.3B/tree/b0de46b488af0cf31749cd8da5ed3171e11b2309) | `nllb-1.3b` | C32 | Transformers (FP32) |
| [Gemma-3-1B-IT](https://huggingface.co/google/gemma-3-1b-it/tree/dcc83ea841ab6100d6b47a070329e1ba4cf78752) | `gemma-3-1b` | C32 | Transformers (gated weights) |
| [Hy-MT2-1.8B BF16](https://huggingface.co/tencent/Hy-MT2-1.8B/tree/9a341cd1b679d3efd23b46e847b01745a71ed792) | `hy-mt2-1.8b` | C32 | Transformers |
| [Index-Translate-2B BF16](https://huggingface.co/IndexTeam/Index-Translate-2B/tree/9bc08445315723eb9b77d1b93505915eb03c3f01) | `index-translate-2b` | C32 | Transformers |
| [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B/tree/15852e8c16360a2fea060d615a32b45270f8a8fc) | `qwen3.5-2b` | C32 | Transformers |
| [TranslateGemma-4B](https://huggingface.co/google/translategemma-4b-it/tree/10042cb0e6e7fdce748996a71dc3dc432a4e0c89) | `translategemma-4b` | C32 | Transformers (gated weights) |
| [Hy-MT2-1.8B 1.25bit](https://huggingface.co/tencent/Hy-MT2-1.8B-1.25Bit-GGUF/tree/9df5c824a00a744fb0512a29c640466f4d97dfb0) | `hy-mt2-1.8b-1.25bit` | C32 | STQ1 llama-server (CPU) |
| [Hy-MT3-1.8B BF16](https://huggingface.co/tencent/Hy-MT3-1.8B/tree/57bf8ed7fc31768b33da091fdfe0bd018d94567e) | `hy-mt3-1.8b` | C32 | Transformers |
| [Hy-MT3-1.8B Q4_K_M](https://huggingface.co/tencent/Hy-MT3-1.8B-GGUF/tree/4c4370b31f13ccac4ac71133e3a0967c88cc792c) | `hy-mt3-1.8b-q4km` | C32 | llama-server |
| [Index-Translate-2B Q4_K_S](https://huggingface.co/IndexTeam/Index-Translate-2B-GGUF/tree/3a0eca6ce931d88d00614d427ab3ed8ff0743902) | `index-translate-2b-q4ks` | C32 | llama-server |
| [Hy-MT2-1.8B 2bit](https://huggingface.co/tencent/Hy-MT2-1.8B-2Bit-GGUF/tree/b630487d19ab7f336664a15b07c638d0d1071471) | `hy-mt2-1.8b-2bit` | C32 | STQ2 llama-server (CPU) |
| [PLaMo-3-Translate-0.8B Q2_K](https://huggingface.co/pfnet/plamo-3-translate-0.8b-GGUF/tree/7de4409f84a9d70e3a5e87b81e84883d49f77b58) | `plamo-3-0.8b-q2k` | C28-P | llama-server |
| [PLaMo-3-Translate-0.8B Q4_0](https://huggingface.co/pfnet/plamo-3-translate-0.8b-GGUF/tree/7de4409f84a9d70e3a5e87b81e84883d49f77b58) | `plamo-3-0.8b-q40` | C28-P | llama-server |
| [PLaMo-3-Translate-2B Q2_K](https://huggingface.co/pfnet/plamo-3-translate-2b-GGUF/tree/caf0267797e8a4ae418e7d8c480746be2ea6040c) | `plamo-3-2b-q2k` | C28-P | llama-server |
| [PLaMo-3-Translate-2B Q4_0](https://huggingface.co/pfnet/plamo-3-translate-2b-GGUF/tree/caf0267797e8a4ae418e7d8c480746be2ea6040c) | `plamo-3-2b-q40` | C28-P | llama-server |

[Model and coverage definitions](report-baselines.json) specify the files and checksums, decoding settings, and direction lists. The coverage listed for each model is its largest report subset. Some models also appear in smaller shared subsets.

| Coverage | FLORES-200 directions | WMT24++ directions |
|---|---:|---:|
| C15 | 210 | 14 |
| C27 | 702 | 22 |
| C28-M | 756 | 23 |
| C28-P | 756 | 23 |
| C32 | 992 | 27 |

C28-M and C28-P contain different languages. All five sets exclude Traditional Chinese. The FLORES English and Simplified Chinese panels include both translation directions. To compare a competitor with VoxNexus, pass the same `--coverage` to both runs.

## Generate and score with the evaluator

Install the [evaluation environments](README.md#set-up-the-evaluation-environment). The evaluator downloads the pinned weights and runs the prompts and decoding settings for all competitors listed with a Transformers runtime. For gated models, accept the terms on the model page and sign in with `.venv-generate/bin/hf auth login`. Use `--model-path` to point to a local copy of the pinned snapshot. The example scores both complete English-to-German directions. For a short check, add `--limit 2 --metrics lexical` to `evaluate.py` and skip the comparison command. For full matched coverage, omit both `--direction` filters and compare the report tables without `--directions-only`.

```bash
model=index-translate-2b
device=cuda

.venv-generate/bin/python evaluate.py \
  --competitor "$model" --benchmark both --device "$device" --score-device cuda \
  --direction eng_Latn__deu_Latn --direction en-de_DE \
  --score-python .venv-score/bin/python --score-batch-size 32 \
  --metricx-batch-size 64 --output "./runs/$model-en-de"

python3 report_benchmarks.py --model "$model" \
  --directions-only --scores "./runs/$model-en-de/directions.csv"
```

### Low-bit Hy-MT2 runtime setup

For a low-bit Hy-MT2 model, set `model` to its ID and `device=cpu` in the example above. Build its CPU runtime before running `evaluate.py`:

```bash
.venv-generate/bin/python hy_mt2.py --build "$model"
```

The helper fetches and compiles the runtime recommended for the selected Tencent GGUF. It requires Git, CMake, and a C++ toolchain. Use the same `--cache` for the helper and evaluator if you change the default location. Set `--cpu-threads` to control generation threads.

For 1.25bit, the evaluator checks the downloaded GGUF and caches a copy with metadata IDs compatible with the selected runtime. It preserves the tokenizer and packed weight bytes. The 2bit model loads directly.

## Score translations from another runtime

Use `--predictions` to score your own translations for any competitor. For GGUF models without built-in generation, generate translations with the runtime in the model table. Use the linked model card and [model definitions](report-baselines.json) to select weights, format prompts, and set decoding options. The download stage can fetch the pinned model, benchmark data, and scorer assets into `./eval-cache` before generation.

```bash
.venv-generate/bin/python evaluate.py \
  --stage download --competitor index-translate-2b-q4ks --benchmark both \
  --output ./runs/index-translate-q4ks-assets
```

Generate translations in benchmark order and write one file per direction. For example, use `flores--eng_Latn__deu_Latn.json` and `wmt24pp--en-de_DE.json`. The evaluator accepts a JSON array, a JSON object with a `rows` array, or a JSONL file with the same stem. Each row must include `sentence_id` and `hypothesis`. For FLORES, use the zero-based line position. For WMT24++, use the original `segment_id` of each retained row. If you include `source_text` or `reference_text`, the evaluator checks it against the benchmark.

```bash
.venv-generate/bin/python evaluate.py \
  --competitor index-translate-2b-q4ks --predictions ./predictions/index-translate-2b-q4ks \
  --benchmark both --score-device cuda --score-python .venv-score/bin/python \
  --score-batch-size 32 --metricx-batch-size 64 \
  --output ./runs/index-translate-2b-q4ks

python3 report_benchmarks.py --model index-translate-2b-q4ks \
  --scores ./runs/index-translate-2b-q4ks/directions.csv
```

Pass `--direction` to score only selected files and `--directions-only` to compare complete individual directions. To recompute table entries from new scores, include all directions in the matching panels. The table check reports differences and exits with a nonzero status when values differ at the report's printed precision. For a quantization delta, a CSV with a `model` column may supply both variants using the exact report labels. If it includes only the quantized variant, the script uses the bundled BF16 scores for the delta.

The bundled scores reconstruct the reported table values. Scores from newly generated translations can vary with the sampling implementation, backend, and numerical precision.
