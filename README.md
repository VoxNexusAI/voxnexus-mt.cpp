# voxnexus-mt.cpp

On-device machine translation with the VoxNexus translation model `voxnexus-mt`, in C/C++, based on [llama.cpp](https://github.com/ggml-org/llama.cpp).

- **Model**: `voxnexus-mt` 0.6B, an encoder-decoder model of the T5Gemma 2 architecture (12 encoder and 6 decoder layers, 33 languages, Q4_0 quantization-aware trained, 378 MB). Weights on Hugging Face: [cybernexusai/VoxNexus-MT-0.6B-GGUF](https://huggingface.co/cybernexusai/VoxNexus-MT-0.6B-GGUF) (Q4_0 GGUF for this engine) and [cybernexusai/VoxNexus-MT-0.6B](https://huggingface.co/cybernexusai/VoxNexus-MT-0.6B) (BF16 checkpoint for Transformers).
- **Library**: `libvoxnexus-mt`, a small C API (load once, translate, stream, cancel), see [tools/voxnexus-mt/voxnexus-mt.h](tools/voxnexus-mt/voxnexus-mt.h).
- **Tools**: `voxnexus-mt-cli` (translate text, files or stdin), `voxnexus-mt-bench` (latency and memory benchmark), `voxnexus-mt-simple` (minimal C example).
- **Platforms**: Linux x86-64 and Android arm64-v8a are tested; one Android build selects the CPU code for the phone (NEON, dotprod, i8mm, SVE) at run time. GPU backends of llama.cpp (CUDA tested) can be used with `--n-gpu-layers -1`.
- **Converter**: `convert_hf_to_gguf.py` converts `T5Gemma2ForConditionalGeneration` checkpoints to GGUF.

Status: version 0.1.0, not released yet.

## Model

| Hugging Face repository | files | use with |
| --- | --- | --- |
| [cybernexusai/VoxNexus-MT-0.6B-GGUF](https://huggingface.co/cybernexusai/VoxNexus-MT-0.6B-GGUF) | `VoxNexus-MT-0.6B-Q4_0.gguf` (Q4_0) | this engine: `voxnexus-mt-cli`, `libvoxnexus-mt`, `voxnexus-mt-bench`, the Android build |
| [cybernexusai/VoxNexus-MT-0.6B](https://huggingface.co/cybernexusai/VoxNexus-MT-0.6B) | BF16 checkpoint (`model.safetensors`, config and tokenizer files) | Transformers, the quality [evaluation](evaluation/README.md) |

How to download, pin and check the files: [tools/voxnexus-mt/README.md](tools/voxnexus-mt/README.md#model-files). The weights are distributed under the Gemma Terms of Use, see [License](#license) and the model cards.

## Quick start

```sh
git clone <this repository> voxnexus-mt.cpp
cd voxnexus-mt.cpp
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j --target voxnexus-mt-cli

# download the model (Hugging Face CLI: pip install -U huggingface_hub)
hf download cybernexusai/VoxNexus-MT-0.6B-GGUF VoxNexus-MT-0.6B-Q4_0.gguf --local-dir .

./build/bin/voxnexus-mt-cli --model ./VoxNexus-MT-0.6B-Q4_0.gguf --source zh --target en --text "请问最近的地铁站在哪里？"
# Where is the nearest subway station?
```

Without the `hf` tool, download the file with `curl -L -O https://huggingface.co/cybernexusai/VoxNexus-MT-0.6B-GGUF/resolve/main/VoxNexus-MT-0.6B-Q4_0.gguf`.

To convert a Hugging Face checkpoint instead of downloading a GGUF:

```sh
pip install -r requirements/requirements-convert_hf_to_gguf.txt
python convert_hf_to_gguf.py ./voxnexus-mt-hf --outtype f32 --outfile voxnexus-mt-0.6b-F32.gguf
cmake --build build -j --target llama-quantize
./build/bin/llama-quantize --pure voxnexus-mt-0.6b-F32.gguf voxnexus-mt-0.6b-Q4_0.gguf Q4_0
```

The C API, the languages, the Android build, the error codes and the benchmark are documented in [tools/voxnexus-mt/README.md](tools/voxnexus-mt/README.md).

Run translation quality benchmarks with [evaluation](evaluation/README.md).

## Performance

One thread on one big core of each phone, Q4_0, 6 requests (English <-> Chinese, short, medium and long), medians of 6 rounds after 2 warm-up calls per request (5 rounds on the A05s):

| phone | decode | 6 requests | peak PSS |
| --- | --- | --- | --- |
| Galaxy S25 Ultra (Snapdragon 8 Elite) | 175 tok/s | 3208 ms | 520 MiB |
| Pixel 10 (Tensor G5) | 131 tok/s | 4207 ms | 507 MiB |
| Galaxy A34 (Dimensity 1080) | 62 tok/s | 9806 ms | 563 MiB |
| Galaxy A05s (Snapdragon 680) | 12.4 tok/s | 64691 ms | 431 MiB |

Desktop and GPU numbers, the setup and the effect of each optimization are in [tools/voxnexus-mt/README.md](tools/voxnexus-mt/README.md#performance).

## Relationship to llama.cpp

This repository is a downstream version of [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp), based on upstream commit `af5c583` (b12670 + 9 commits). It is not affiliated with or endorsed by the llama.cpp project. It adds:

- the T5Gemma 2 architecture: `src/models/t5gemma2.cpp`, the GGUF names in `src/llama-arch.*` and `gguf-py`, the converter in `conversion/t5gemma2.py`
- encoder-decoder support in `src/llama-context.cpp` and `src/llama-graph.cpp`: the encoder output keys/values are computed once per request and the decoder graph is reused between steps
- CPU and loading changes: a padded copy of the output matrix for the tiled CPU kernels, file pages of repacked weights released during loading, AMX Q4_0 prefetching and conversion threads, the per-row flash attention kernel in SVE builds
- the `voxnexus-mt` library and tools in `tools/voxnexus-mt/`

Everything else is llama.cpp as of that commit and works as documented upstream (see the [upstream README](https://github.com/ggml-org/llama.cpp/blob/af5c58347fdbc2cd19e65b278e81c8f528f8a175/README.md) and [docs/](docs/)). How upstream releases are merged is described in [docs/upstream-sync.md](docs/upstream-sync.md). Problems that also occur with upstream llama.cpp should be reported there.

## Contributing and security

See [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md).

## License

The code is MIT licensed (see [LICENSE](LICENSE)), like llama.cpp.

The model weights are not part of this repository and not covered by this license. `voxnexus-mt` is derived from Google's T5Gemma 2 weights and is distributed under the Gemma Terms of Use: Gemma is provided under and subject to the Gemma Terms of Use found at https://ai.google.dev/gemma/terms.
