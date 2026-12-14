# voxnexus-mt.cpp

On-device machine translation with the VoxNexus translation model `voxnexus-mt`, in C/C++, based on [llama.cpp](https://github.com/ggml-org/llama.cpp).

- **Model**: `voxnexus-mt` 0.6B, an encoder-decoder model of the T5Gemma 2 architecture (12 encoder and 6 decoder layers, 33 languages and script variants, Q4_0 quantization-aware trained, 346 MiB). Weights on Hugging Face: [voxnexusai/VoxNexus-MT-0.6B-GGUF](https://huggingface.co/voxnexusai/VoxNexus-MT-0.6B-GGUF) (Q4_0 GGUF for this engine) and [voxnexusai/VoxNexus-MT-0.6B](https://huggingface.co/voxnexusai/VoxNexus-MT-0.6B) (BF16 checkpoint for Transformers).
- **Library**: `libvoxnexus-mt`, a small C API (load once, translate, stream, cancel), see [tools/voxnexus-mt/voxnexus-mt.h](tools/voxnexus-mt/voxnexus-mt.h).
- **Tools**: `voxnexus-mt-cli` (translate text, files or stdin), `voxnexus-mt-bench` (latency and memory benchmark), `voxnexus-mt-simple` (minimal C example).
- **Platforms**: Linux x86-64, Android arm64-v8a and 32-bit Android (armeabi-v7a) are tested; one arm64 Android build selects the CPU code for the phone (NEON, dotprod, i8mm, SVE) at run time, the 32-bit build needs NEON and VFPv4 and uses the SDOT instruction when the CPU has it. GPU backends of llama.cpp (CUDA tested) can be used with `--n-gpu-layers -1`.
- **Converter**: `convert_hf_to_gguf.py` converts `T5Gemma2ForConditionalGeneration` checkpoints to GGUF.
- **Demos**: try the model in the browser on [Hugging Face Spaces](https://huggingface.co/spaces/voxnexusai/voxnexus-mt-0.6b-demo), or on your phone with [VoxNexus MT for Android](https://github.com/VoxNexusAI/voxnexus-mt-android), an offline translation app built on this engine (APK on its [releases](https://github.com/VoxNexusAI/voxnexus-mt-android/releases) page).

Status: version 0.1.3. Prebuilt packages for Linux x86-64, Android arm64-v8a and Android armeabi-v7a are attached to the [releases](../../releases) of this repository, see [Prebuilt packages](#prebuilt-packages).

## Model

| Hugging Face repository | files | use with |
| --- | --- | --- |
| [voxnexusai/VoxNexus-MT-0.6B-GGUF](https://huggingface.co/voxnexusai/VoxNexus-MT-0.6B-GGUF) | `VoxNexus-MT-0.6B-Q4_0.gguf` (Q4_0) | this engine: `voxnexus-mt-cli`, `libvoxnexus-mt`, `voxnexus-mt-bench`, the Android build |
| [voxnexusai/VoxNexus-MT-0.6B](https://huggingface.co/voxnexusai/VoxNexus-MT-0.6B) | BF16 checkpoint (`model.safetensors`, config and tokenizer files) | Transformers, the quality [evaluation](evaluation/README.md) |

Both repositories are gated: sign in to Hugging Face and accept the license in the form on the model page (access is granted at once), then log in with `hf auth login`. How to download, pin and check the files: [tools/voxnexus-mt/README.md](tools/voxnexus-mt/README.md#model-files). The weights are licensed under the VoxNexus MT Community License 1.0 and the Gemma Terms of Use, see [License](#license) and the model cards.

## Prebuilt packages

Each release on the [Releases](../../releases) page of this repository has three packages and a `SHA256SUMS` file. The model is not included, download it as described in [Model](#model).

| package | runs on | contents |
| --- | --- | --- |
| `voxnexus-mt-<version>-linux-x64.tar.gz` | Linux x86-64 with glibc 2.34 or newer (Ubuntu 22.04 or newer) and the OpenMP runtime `libgomp.so.1` | `bin/voxnexus-mt-cli`, `bin/llama-quantize`, the CPU backend modules `bin/libggml-cpu-*.so` (one per x86-64 CPU generation, chosen at run time), `lib/libvoxnexus-mt.so` with the llama.cpp libraries, the headers in `include/` (`voxnexus-mt.h`) |
| `voxnexus-mt-<version>-android-arm64-v8a.tar.gz` | Android 9 (API 28) or newer, arm64-v8a | the same for Android, plus `lib/libc++_shared.so`; the CPU backend modules cover ARMv8.0 to ARMv9.2 (NEON, dotprod, i8mm, SVE) |
| `voxnexus-mt-<version>-android-armeabi-v7a.tar.gz` | Android 9 (API 28) or newer, armeabi-v7a (32-bit) with NEON and VFPv4 (Cortex-A7, Cortex-A53 and later) | the same tools, libraries and headers, plus `lib/libc++_shared.so`; one CPU backend, `lib/libggml-cpu.so`, and no modules in `bin/` |

Linux:

```sh
sudo apt install libgomp1   # the OpenMP runtime, if it is not installed yet (Debian, Ubuntu)
sha256sum -c SHA256SUMS --ignore-missing
tar xzf voxnexus-mt-v0.1.3-linux-x64.tar.gz
./voxnexus-mt-v0.1.3-linux-x64/bin/voxnexus-mt-cli --model ./VoxNexus-MT-0.6B-Q4_0.gguf --source zh --target en --text "请问最近的地铁站在哪里？"
```

Android (from a computer with `adb`; the tools find their libraries through `LD_LIBRARY_PATH`). `adb shell getprop ro.product.cpu.abi` prints the ABI of the phone; on a 32-bit phone use the `android-armeabi-v7a` package in the same way:

```sh
tar xzf voxnexus-mt-v0.1.3-android-arm64-v8a.tar.gz
adb push voxnexus-mt-v0.1.3-android-arm64-v8a /data/local/tmp/voxnexus-mt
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
hf download voxnexusai/VoxNexus-MT-0.6B-GGUF VoxNexus-MT-0.6B-Q4_0.gguf --local-dir .

./build/bin/voxnexus-mt-cli --model ./VoxNexus-MT-0.6B-Q4_0.gguf --source zh --target en --text "请问最近的地铁站在哪里？"
# Where is the nearest subway station?
```

Without the `hf` tool, download the file with an [access token](https://huggingface.co/settings/tokens): `curl -L -H "Authorization: Bearer $HF_TOKEN" -O https://huggingface.co/voxnexusai/VoxNexus-MT-0.6B-GGUF/resolve/main/VoxNexus-MT-0.6B-Q4_0.gguf`.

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

voxnexus-mt and 12 other translation deployments on four Android phones (Galaxy S24, Galaxy Z Flip4, Pixel 10, Galaxy A34), with one CPU thread for prefill and decoding, on the 6 English <-> Chinese FLORES-200 inputs of the [phone benchmark](tools/voxnexus-mt/mobile-bench/README.md). The values are means over the phones and the inputs; an extended version of this comparison is on the [model card](https://huggingface.co/voxnexusai/VoxNexus-MT-0.6B-GGUF).

| model | format | file source | decode tok/s | relative throughput | first token ms | request ms | output tokens | mean peak PSS MiB |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| VoxNexus-MT-0.6B | Q4_0 | ours (GGUF) | 97.77 | 1.00x | 489.1 | 1,570.7 | 88.6 | 515.4 |
| NLLB-200-Distilled-600M | ORT int4 | converted ONNX | 62.36 | 0.639x | 264.1 | 1,405.9 | 56.9 | 932.8 |
| NLLB-200-1.3B | ORT int4 | converted ONNX | 32.20 | 0.332x | 754.6 | 3,251.4 | 65.2 | 1,527.7 |
| PLaMo-3-Translate-0.8B | Q4_0 | official GGUF | 30.14 | 0.309x | 1,029.1 | 4,751.9 | 92.7 | 668.6 |
| MiLMMT-46-1B-v1.0 | Q4_0 | converted GGUF | 25.84 | 0.264x | 1,072.1 | 4,731.5 | 79.6 | 807.4 |
| Gemma-3-1B-IT QAT | Q4_0 | official GGUF | 13.11 | 0.138x | 1,163.0 | 8,012.6 | 80.7 | 1,065.2 |
| Hy-MT2-1.8B | Q4_0 | converted GGUF | 13.06 | 0.135x | 2,202.4 | 9,017.8 | 75.6 | 1,163.5 |
| Hy-MT2-1.8B | 1.25bit | official GGUF | 11.61 | 0.121x | 6,753.3 | 14,474.4 | 77.3 | 584.4 |
| Index-Translate-2B | Q4_0 | converted GGUF | 11.14 | 0.116x | 2,454.5 | 10,542.1 | 79.0 | 1,302.9 |
| Qwen3.5-2B | Q4_0 | converted GGUF | 10.99 | 0.115x | 2,451.8 | 11,143.7 | 83.1 | 1,304.5 |
| PLaMo-3-Translate-2B | Q4_0 | official GGUF | 9.41 | 0.097x | 4,115.5 | 15,799.7 | 91.3 | 1,801.8 |
| GemmaX2-28-2B-v0.2 | Q4_0 | converted GGUF | 8.48 | 0.086x | 2,811.5 | 14,687.6 | 84.4 | 1,753.2 |
| Tower-Plus-2B | Q4_0 | converted GGUF | 8.33 | 0.085x | 3,152.5 | 14,738.1 | 80.1 | 1,753.3 |

- **Columns.** Decode tok/s is the speed each runner measures for its decoder steps (`decode_tps`, steps / decode time); for voxnexus-mt the decode time comes from the library API and includes sampling, for the others it is the decoder step alone. Relative throughput is the decode speed over that of voxnexus-mt on the same phone, input and session, as the geometric mean over these pairs. First token and request are the times from the call to the first and to the last generated token. Output tokens are counted with each model's own tokenizer. Mean peak PSS is the largest PSS of each session, measured in separate runs, averaged over the sessions.
- **Data.** Each cell (one phone, input and session) is the median of 6 measured calls after 2 warm-up calls, with a cool-down gate before every call. The cells of the 12 other deployments and 24 sessions of voxnexus-mt are in the [results of 2026-11-26](tools/voxnexus-mt/mobile-bench/results/2026-11-26/README.md#model-card-table), with the wall-time ratios per phone. The voxnexus-mt row also averages 12 later sessions on the same phones with the same model file and protocol, whose other rows are not published; the 24 published sessions alone give 97.54 tok/s, 490.3 ms, 1,572.5 ms, 88.6 tokens and 515.7 MiB.
- **Phones.** The speed depends mostly on the phone: voxnexus-mt decodes at about 62 tok/s on the A34 and the Z Flip4 and about 133 tok/s on the Pixel 10 and the S24, so the means are not the speed of any one phone.
- **Decoding.** Greedy, with each model's own repetition penalty; voxnexus-mt ran with 1.05, the default of the library up to v0.1.1 (1.0 since v0.1.2).
- **Model file.** These runs used a pre-release Q4_0 file of the model, with the same tensor types and shapes as the published one. The published file was measured on its own on 2026-11-30, per phone: [results of 2026-11-30](tools/voxnexus-mt/mobile-bench/results/2026-11-30/README.md).
- **Version.** The table was measured before v0.1.3. On 2026-12-14 the build of the table and v0.1.3 ran in the same sessions on these four phones, with the same model file and protocol: the mean peak PSS went from 515.7 to 442.2 MiB (436 - 447 MiB per phone), the decode speed from 98.9 to 99.9 tok/s (only the A34 changes, 61.6 to 64.9 tok/s) and the request time from 1,554 to 1,542 ms; the time to the first token is the same.

Desktop and GPU numbers, the setup and the effect of each optimization are in [tools/voxnexus-mt/README.md](tools/voxnexus-mt/README.md#performance).

### Entry-level phones

v0.1.3 is faster on phones without the i8mm instructions and runs on 32-bit Android. The table has voxnexus-mt alone, with the build of the table above and with v0.1.3, with one CPU thread on one core and the same 6 inputs, model file and decoding settings as above; each phone ran both builds in the same sessions on 2026-12-14. The values are means over the 6 inputs, the peak PSS is the largest of the 6.

| phone | build | decode tok/s | first token s | request s | peak PSS MiB |
| --- | --- | ---: | ---: | ---: | ---: |
| moto g05 (Helio G81, Cortex-A75, 4 GB, arm64-v8a) | build of the table above | 22.5 | 2.76 | 6.78 | 516 |
| | v0.1.3 | 29.2 | 2.72 | 5.84 | 445 |
| TECNO POP 7 (Unisoc SC9863A, Cortex-A55, 2 GB, armeabi-v7a) | the same code built for 32-bit | 2.2 | 42.9 | 84.7 | 409 |
| | v0.1.3 | 11.0 | 5.24 | 13.8 | 419 |

On the POP 7 a short sentence (23 input tokens) takes 3.2 s and a paragraph of about 190 input tokens 30 s. The sessions of this section and of the version note above are not part of the published results.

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

The model weights are not part of this repository and not covered by this license. They are licensed under the VoxNexus MT Community License 1.0, see the LICENSE and NOTICE files of the [model repositories](#model): free for evaluation, research and non-commercial use; commercial use is free after registration for organizations with an annual revenue (including affiliates) of up to USD 1,000,000, larger organizations need an enterprise license. Read the license before you use or redistribute the weights. `voxnexus-mt` is derived from Google's T5Gemma 2 weights and is also subject to the Gemma Terms of Use: Gemma is provided under and subject to the Gemma Terms of Use found at [gemma.ai/resources/terms](https://gemma.ai/resources/terms).

VoxNexus is a trademark of CYBERNEXUS TECHNOLOGY PTE. LTD.
