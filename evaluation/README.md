# Evaluate VoxNexus-MT-0.6B

Use `evaluate.py` to download the published weights and benchmark data, generate translations, and score them. The [BF16 model](https://huggingface.co/cybernexusai/VoxNexus-MT-0.6B) runs with Transformers. The [Q4_0 GGUF model](https://huggingface.co/cybernexusai/VoxNexus-MT-0.6B-GGUF) loads directly in `voxnexus-mt-cli`.

For other models and the shared language sets used in the technical report, see [Competitor evaluation](COMPETITORS.md).

## Set up the evaluation environment

From the root of this checkout, enter `evaluation/`. The examples use Python 3.11 and a Bash-compatible shell. Run the remaining commands in this directory unless indicated otherwise.

```bash
cd evaluation
python3 -m venv .venv-generate
.venv-generate/bin/python -m pip install -r requirements-generate.txt
python3 -m venv .venv-score
.venv-score/bin/python -m pip install -r requirements-score.txt
```

To use a specific PyTorch build, such as CPU-only wheels, install it in each environment before installing the corresponding requirements. See the [PyTorch installation guide](https://pytorch.org/get-started/locally/). Generation and neural scoring use separate environments because their Transformers requirements differ. For a lexical-only run, the generation environment is sufficient.

Both VoxNexus-MT repositories are gated: accept the license on the [BF16](https://huggingface.co/cybernexusai/VoxNexus-MT-0.6B) and [GGUF](https://huggingface.co/cybernexusai/VoxNexus-MT-0.6B-GGUF) model pages and run `.venv-generate/bin/hf auth login` before the first run.

For neural scoring, request access to [COMETKiwi-XXL](https://huggingface.co/Unbabel/wmt23-cometkiwi-da-xxl) and [XCOMET-XXL](https://huggingface.co/Unbabel/XCOMET-XXL), then run `.venv-generate/bin/hf auth login` with the same account. Allow about 100 GB of disk space for scoring checkpoints. A CUDA GPU is recommended for neural scoring.

## Try a small CPU run

Generate two examples for each benchmark and score them with spBLEU and chrF++.

```bash
.venv-generate/bin/python evaluate.py \
  --model bf16 --benchmark both --device cpu --metrics lexical \
  --direction eng_Latn__deu_Latn --direction en-de_DE --limit 2 \
  --output ./runs/bf16-en-de-smoke
```

Remove `--limit` to score every sentence in the selected directions. Remove both `--direction` options to evaluate all supported directions.

## Run the full BF16 evaluation

```bash
.venv-generate/bin/python evaluate.py \
  --model bf16 --benchmark both --device cuda --batch-size 256 \
  --score-device cuda --score-python .venv-score/bin/python \
  --score-batch-size 32 --metricx-batch-size 64 \
  --output ./runs/bf16-full
```

This command computes all six metrics. Reduce the batch sizes if needed for your GPU. BF16 generation uses BF16 autocast on CUDA.

## Run the full Q4_0 evaluation

Build the CLI with CMake and a C++ toolchain. For platform requirements, see the [build guide](../docs/build.md).

```bash
cmake -S .. -B ../build -DCMAKE_BUILD_TYPE=Release
cmake --build ../build --target voxnexus-mt-cli --parallel

.venv-generate/bin/python evaluate.py \
  --model gguf --benchmark both --device cpu --cpu-threads 8 \
  --score-device cuda --score-python .venv-score/bin/python \
  --score-batch-size 32 --metricx-batch-size 64 \
  --output ./runs/q4-full
```

To generate on CUDA, configure a separate build with `cmake -S .. -B ../build-cuda -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON` and build the same target. Use `--engine ../build-cuda/bin/voxnexus-mt-cli --device cuda` in the evaluation command. The evaluator uses the full output vocabulary on both backends. For a CPU-only run, use `--score-device cpu` or choose `--metrics lexical`.

Both VoxNexus variants use greedy decoding with a default limit of 512 new tokens. CUDA neural scoring uses FP32 weights with FP16 autocast. CPU neural scoring uses FP32. Hardware, batch size, and inference backend can affect scores.

## Select coverage and split the workflow

- Use `--benchmark flores` or `--benchmark wmt24pp` for one benchmark. Use `--exclude-hant` to omit directions involving Traditional Chinese, or select a [shared direction set](COMPETITORS.md#models-and-coverage) with `--coverage`.
- Use `--stage download` to fetch the model, data, and selected scorer assets. Use `--stage generate` to save translations and `--stage score` with the same `--output` to score them later. Pass the scoring options shown above to the score stage.
- Downloads are stored in `./eval-cache` by default. Use `--cache` to change the location and `--offline` to evaluate with assets already available. Use a distinct `--output` for each model and generation configuration. Rerunning a command with the same inputs and settings reuses completed translations and scores.
- Run `.venv-generate/bin/python evaluate.py --help` for individual metric selection, local path overrides, and other options.

## Benchmarks, metrics, and outputs

| Benchmark | Evaluation data | Full VoxNexus coverage |
|---|---|---:|
| [FLORES-200](https://github.com/facebookresearch/flores/tree/main/flores200) | Official devtest split, aligned by sentence position | 1,056 directions, 1,012 sentences each |
| [WMT24++](https://huggingface.co/datasets/google/wmt24pp) | Human-edited `target` field after filtering bad-source and canary rows | 28 English-to-target directions, 960 sentences each |

The evaluator reports FLORES-200-tokenized spBLEU, chrF++, COMETKiwi-XXL, [XCOMET-XXL](https://huggingface.co/Unbabel/XCOMET-XXL) with and without references, and reference-based [MetricX-24 Hybrid XL](https://huggingface.co/google/metricx-24-hybrid-xl-v2p6). It scales COMET-family means by 100. Lower is better for MetricX-24. Aggregate scores weight each direction equally.

| Output | Contents |
|---|---|
| `run.json` | Dataset and model identifiers, file hashes, selected directions, and generation settings |
| `translations/` | Source text, references, and hypotheses for each direction |
| `scores/` | Neural scores for each segment and input hashes |
| `directions.csv` | Scores and sample counts by direction |
| `results.json` | Aggregate scores, coverage, and scoring settings |
