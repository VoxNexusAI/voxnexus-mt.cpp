# voxnexus-mt.cpp

On-device machine translation with the VoxNexus translation model `voxnexus-mt`, in C/C++, based on [llama.cpp](https://github.com/ggml-org/llama.cpp).

- **Model**: `voxnexus-mt` 0.6B, an encoder-decoder model of the T5Gemma 2 architecture (12 encoder and 6 decoder layers, 33 languages and script variants, Q4_0 quantization-aware trained, 346 MiB). Weights on Hugging Face: [cybernexusai/VoxNexus-MT-0.6B-GGUF](https://huggingface.co/cybernexusai/VoxNexus-MT-0.6B-GGUF) (Q4_0 GGUF for this engine) and [cybernexusai/VoxNexus-MT-0.6B](https://huggingface.co/cybernexusai/VoxNexus-MT-0.6B) (BF16 checkpoint for Transformers).
- **Library**: `libvoxnexus-mt`, a small C API (load once, translate, stream, cancel), see [tools/voxnexus-mt/voxnexus-mt.h](tools/voxnexus-mt/voxnexus-mt.h).
- **Tools**: `voxnexus-mt-cli` (translate text, files or stdin), `voxnexus-mt-bench` (latency and memory benchmark), `voxnexus-mt-simple` (minimal C example).
- **Platforms**: Linux x86-64 and Android arm64-v8a are tested; one Android build selects the CPU code for the phone (NEON, dotprod, i8mm, SVE) at run time. GPU backends of llama.cpp (CUDA tested) can be used with `--n-gpu-layers -1`.
- **Converter**: `convert_hf_to_gguf.py` converts `T5Gemma2ForConditionalGeneration` checkpoints to GGUF.

Status: version 0.1.0. Prebuilt packages for Linux x86-64 and Android arm64-v8a are attached to the [releases](../../releases) of this repository, see [Prebuilt packages](#prebuilt-packages).

## Model

| Hugging Face repository | files | use with |
| --- | --- | --- |
| [cybernexusai/VoxNexus-MT-0.6B-GGUF](https://huggingface.co/cybernexusai/VoxNexus-MT-0.6B-GGUF) | `VoxNexus-MT-0.6B-Q4_0.gguf` (Q4_0) | this engine: `voxnexus-mt-cli`, `libvoxnexus-mt`, `voxnexus-mt-bench`, the Android build |
| [cybernexusai/VoxNexus-MT-0.6B](https://huggingface.co/cybernexusai/VoxNexus-MT-0.6B) | BF16 checkpoint (`model.safetensors`, config and tokenizer files) | Transformers, the quality [evaluation](evaluation/README.md) |

Both repositories are gated: sign in to Hugging Face and accept the license in the form on the model page (access is granted at once), then log in with `hf auth login`. How to download, pin and check the files: [tools/voxnexus-mt/README.md](tools/voxnexus-mt/README.md#model-files). The weights are licensed under the VoxNexus MT Community License 1.0 and the Gemma Terms of Use, see [License](#license) and the model cards.

## Prebuilt packages

Each release on the [Releases](../../releases) page of this repository has two packages and a `SHA256SUMS` file. The model is not included, download it as described in [Model](#model).

| package | runs on | contents |
| --- | --- | --- |
| `voxnexus-mt-<version>-linux-x64.tar.gz` | Linux x86-64 with glibc 2.34 or newer (Ubuntu 22.04 or newer) and the OpenMP runtime `libgomp.so.1` | `bin/voxnexus-mt-cli`, `bin/llama-quantize`, the CPU backend modules `bin/libggml-cpu-*.so` (one per x86-64 CPU generation, chosen at run time), `lib/libvoxnexus-mt.so` with the llama.cpp libraries, the headers in `include/` (`voxnexus-mt.h`) |
| `voxnexus-mt-<version>-android-arm64-v8a.tar.gz` | Android 9 (API 28) or newer, arm64-v8a | the same for Android, plus `lib/libc++_shared.so`; the CPU backend modules cover ARMv8.0 to ARMv9.2 (NEON, dotprod, i8mm, SVE) |

Linux:

```sh
sudo apt install libgomp1   # the OpenMP runtime, if it is not installed yet (Debian, Ubuntu)
sha256sum -c SHA256SUMS --ignore-missing
tar xzf voxnexus-mt-v0.1.0-linux-x64.tar.gz
./voxnexus-mt-v0.1.0-linux-x64/bin/voxnexus-mt-cli --model ./VoxNexus-MT-0.6B-Q4_0.gguf --source zh --target en --text "请问最近的地铁站在哪里？"
```

Android (from a computer with `adb`; the tools find their libraries through `LD_LIBRARY_PATH`):

```sh
tar xzf voxnexus-mt-v0.1.0-android-arm64-v8a.tar.gz
adb push voxnexus-mt-v0.1.0-android-arm64-v8a /data/local/tmp/voxnexus-mt
adb push VoxNexus-MT-0.6B-Q4_0.gguf /data/local/tmp/voxnexus-mt/
adb shell 'cd /data/local/tmp/voxnexus-mt && LD_LIBRARY_PATH=lib ./bin/voxnexus-mt-cli -m VoxNexus-MT-0.6B-Q4_0.gguf -s en -t zh --text "Where is the nearest subway station?"'
```

To use the library in a program, compile against `include/` and link `lib/libvoxnexus-mt.so`, with the `lib/` directory as run path (or in `LD_LIBRARY_PATH`): `cc app.c -I$PKG/include -L$PKG/lib -lvoxnexus-mt -Wl,-rpath,$PKG/lib`, where `PKG` is the absolute path of the unpacked package. The library finds the CPU backend modules in the `bin/` directory of the package; in an Android app, put the modules with the other native libraries, see [the Android notes](tools/voxnexus-mt/README.md#quick-start).

## Quick start (build from source)

```sh
git clone <this repository> voxnexus-mt.cpp
cd voxnexus-mt.cpp
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j --target voxnexus-mt-cli

# download the model (Hugging Face CLI: pip install -U huggingface_hub), after accepting the license on the model page
hf auth login
hf download cybernexusai/VoxNexus-MT-0.6B-GGUF VoxNexus-MT-0.6B-Q4_0.gguf --local-dir .

./build/bin/voxnexus-mt-cli --model ./VoxNexus-MT-0.6B-Q4_0.gguf --source zh --target en --text "请问最近的地铁站在哪里？"
# Where is the nearest subway station?
```

Without the `hf` tool, download the file with an [access token](https://huggingface.co/settings/tokens): `curl -L -H "Authorization: Bearer $HF_TOKEN" -O https://huggingface.co/cybernexusai/VoxNexus-MT-0.6B-GGUF/resolve/main/VoxNexus-MT-0.6B-Q4_0.gguf`.

To convert a Hugging Face checkpoint of this architecture instead of downloading a GGUF:

```sh
pip install -r requirements/requirements-convert_hf_to_gguf.txt
python convert_hf_to_gguf.py ./voxnexus-mt-hf --outtype f32 --outfile voxnexus-mt-0.6b-F32.gguf
cmake --build build -j --target llama-quantize
./build/bin/llama-quantize --pure voxnexus-mt-0.6b-F32.gguf voxnexus-mt-0.6b-Q4_0.gguf Q4_0
```

The published BF16 checkpoint converted this way does not give the published Q4_0 file, see [Models and conversion](tools/voxnexus-mt/README.md#models-and-conversion). Use the published GGUF with this engine.

The C API, the languages, the Android build, the error codes and the benchmark are documented in [tools/voxnexus-mt/README.md](tools/voxnexus-mt/README.md).

Run translation quality benchmarks with [evaluation](evaluation/README.md).

## Performance

The published Q4_0 file, one thread on one big core of each phone (on the A05s on its four identical Cortex-A73 cores), the 6 FLORES-200 inputs of the [phone benchmark](tools/voxnexus-mt/mobile-bench/README.md) (English <-> Chinese, short, medium and long, 536 to 538 output tokens in all), 2 warm-up and 6 measured calls per input:

| phone | decode | 6 requests | peak PSS |
| --- | --- | --- | --- |
| Galaxy S25 Ultra (Snapdragon 8 Elite) | 200 tok/s | 3915 ms | 517 MiB |
| Pixel 10 (Tensor G5) | 131 tok/s | 5845 ms | 506 MiB |
| Galaxy A34 (Dimensity 1080) | 60 tok/s | 13440 ms | 519 MiB |
| Galaxy A05s (Snapdragon 680) | 12.2 tok/s | 88406 ms | 439 MiB |

Decode is the generation rate, (output tokens - 1) / (wall time - time to first token), median over the inputs; 6 requests is the sum of the median wall times of the inputs; peak PSS is the largest over the inputs, measured in separate runs. Setup, per-input times and the data: [results of 2026-11-30](tools/voxnexus-mt/mobile-bench/results/2026-11-30/README.md).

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

The model weights are not part of this repository and not covered by this license. They are licensed under the VoxNexus MT Community License 1.0, see the LICENSE and NOTICE files of the [model repositories](#model): free for evaluation, research and non-commercial use; commercial use is free after registration for organizations with an annual revenue (including affiliates) of up to USD 1,000,000, larger organizations need an enterprise license. Read the license before you use or redistribute the weights. `voxnexus-mt` is derived from Google's T5Gemma 2 weights and is also subject to the Gemma Terms of Use: Gemma is provided under and subject to the Gemma Terms of Use found at https://ai.google.dev/gemma/terms.
