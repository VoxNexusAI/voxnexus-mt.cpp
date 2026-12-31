# voxnexus-mt

On-device machine translation with the VoxNexus translation model `voxnexus-mt`, on top of llama.cpp. `voxnexus-mt` is an encoder-decoder model of the T5Gemma 2 architecture (0.6B parameters, 12 encoder and 6 decoder layers); the engine runs any GGUF of this architecture that has the language tokens described in [Models and conversion](#models-and-conversion).

It provides:

- `libvoxnexus-mt`: a small C library, see [voxnexus-mt.h](voxnexus-mt.h)
- `voxnexus-mt-cli`: a command line tool that uses the library
- `voxnexus-mt-simple`: a minimal C program that uses the library ([example/simple.c](example/simple.c))
- `voxnexus-mt-bench`: a latency benchmark ([voxnexus-mt-bench.cpp](voxnexus-mt-bench.cpp))

The model is not part of this repository. Download the Q4_0 GGUF of `voxnexus-mt` from Hugging Face, [voxnexusai/VoxNexus-MT-0.6B-GGUF](https://huggingface.co/voxnexusai/VoxNexus-MT-0.6B-GGUF) (see [Model files](#model-files)), or convert a checkpoint yourself (see [Models and conversion](#models-and-conversion)).

## Quick start

Prebuilt packages for Linux x86-64 and Android arm64-v8a are attached to the releases of this repository, see [Prebuilt packages](../../README.md#prebuilt-packages). To build from source:

Requirements: CMake 3.14+, a C/C++17 compiler (tested: GCC 14.2 on Linux x86-64).

```sh
git clone <this repository> voxnexus-mt.cpp
cd voxnexus-mt.cpp
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j --target voxnexus-mt-cli voxnexus-mt-simple

# download the model (Hugging Face CLI: pip install -U huggingface_hub)
hf download voxnexusai/VoxNexus-MT-0.6B-GGUF VoxNexus-MT-0.6B-Q4_0.gguf --local-dir .
mv VoxNexus-MT-0.6B-Q4_0.gguf model.gguf

./build/bin/voxnexus-mt-cli --model ./model.gguf --source zh --target en --text "请问最近的地铁站在哪里？"
```

Output (stdout):

```
Where is the nearest subway station?
```

The translation is written to stdout, diagnostics and errors to stderr. Without `--text`, every line of stdin (or of `--file PATH`) is translated and written as one output line:

```sh
printf 'Where is the nearest subway station?\nThe museum is closed on Mondays.\n' | \
    ./build/bin/voxnexus-mt-cli -m ./model.gguf -s en -t zh
```

Exit status: `0` success, `1` translation or model error, `2` invalid command line. Run `voxnexus-mt-cli --help` for all options.

The default build uses the CPU and the instruction set of the build machine (`GGML_NATIVE=ON`). GPU backends are enabled with the usual llama.cpp options (e.g. `-DGGML_CUDA=ON`, see [docs/build.md](../../docs/build.md)) and selected at run time with `--n-gpu-layers -1`.

On iOS devices, a generic arm64 build (`GGML_NATIVE=OFF`, `GGML_CPU_REPACK=ON`, no `GGML_CPU_ARM_ARCH` override) checks for DotProd at run time. The Q4_0 4x4 matrix and vector kernels use SDOT when supported and fall back to NEON if the feature is absent or the check fails. Both paths use the same GGUF and repacked weights.

Android (arm64-v8a, NDK r29): one build runs on all phones, the CPU code for the instruction set of the phone (NEON, dotprod, i8mm, SVE) is chosen at run time:

```sh
cmake -B build-android -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK/build/cmake/android.toolchain.cmake" \
    -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-28 -DANDROID_STL=c++_shared \
    -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF -DGGML_LLAMAFILE=OFF -DLLAMA_OPENSSL=OFF \
    -DBUILD_SHARED_LIBS=ON -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON \
    -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_EXAMPLES=OFF
cmake --build build-android -j --target voxnexus-mt-cli \
    ggml-cpu-android_armv8.0_1 ggml-cpu-android_armv8.2_1 ggml-cpu-android_armv8.2_2 ggml-cpu-android_armv8.6_1 \
    ggml-cpu-android_armv9.0_1 ggml-cpu-android_armv9.2_1 ggml-cpu-android_armv9.2_2
```

Copy the libraries of `build-android/bin` (the `libggml-cpu-android_*.so` variants next to the executable) and `libc++_shared.so` of the NDK to the device, and run with `LD_LIBRARY_PATH` set to that directory.

32-bit Android (armeabi-v7a) has one CPU backend, linked into the library, and no run-time variants. It needs NEON and VFPv4 (Cortex-A7, Cortex-A53 and later):

```sh
cmake -B build-android-v7 -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK/build/cmake/android.toolchain.cmake" \
    -DANDROID_ABI=armeabi-v7a -DANDROID_PLATFORM=android-28 -DANDROID_STL=c++_shared \
    -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF -DGGML_LLAMAFILE=OFF -DLLAMA_OPENSSL=OFF \
    -DBUILD_SHARED_LIBS=ON -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_EXAMPLES=OFF
cmake --build build-android-v7 -j --target voxnexus-mt-cli
```

Without DotProd (this 32-bit build and the ARMv8.0 variant of the arm64 build) the Q4_0 weights use the same repacked layout as with DotProd, with NEON kernels that give the same results bit for bit. The 32-bit build checks at run time whether the CPU has the SDOT instruction (Cortex-A55 and later cores also run 32-bit code) and then uses kernels written with it; they give the same results too.

With `GGML_BACKEND_DL=ON` (this Android build and the release packages) the CPU backend is not linked into the library: it is one of the `libggml-cpu-*.so` modules, chosen for the CPU when the first model is loaded. `voxnexus_mt_init()` looks for them next to the executable, in the current directory, next to `libvoxnexus-mt` and in the `bin/` directory beside the `lib/` directory of `libvoxnexus-mt` (the layout of `cmake --install` and of the release packages). In an Android app, put them with the other native libraries and let the installer extract them (`jniLibs { useLegacyPackaging = true }`), because they are opened from the file system; without extraction, call `ggml_backend_load_all_from_path()` with a directory that holds them before `voxnexus_mt_init()`.

[VoxNexus MT for Android](https://github.com/VoxNexusAI/voxnexus-mt-android) is a complete app on top of this library: Gradle builds the engine from source with all CPU variants for arm64, and the app imports the model file with the system file picker.

## Languages

The languages are read from the model: every `<src=xxx_Xxxx>` / `<tgt=xxx_Xxxx>` token pair of the vocabulary is one language. Use the short code, an alias or the model tag; case and `-`/`_` do not matter:

| input | language |
| --- | --- |
| `zh`, `zh-Hans`, `zh-CN`, `zho_Hans` | Chinese (simplified) |
| `zh-Hant`, `zh-TW`, `zh-HK`, `zho_Hant` | Chinese (traditional) |
| `en`, `eng_Latn` | English |
| `ja`, `ko`, `de`, `fr`, `es`, ... | see `--list-languages` |

```sh
./build/bin/voxnexus-mt-cli -m ./model.gguf --list-languages
```

An unknown code fails with the list of the codes the model supports.

## C API

```c
#include "voxnexus-mt.h"
#include <stdio.h>

int main(void) {
    voxnexus_mt_context * ctx = NULL;
    if (voxnexus_mt_init("model.gguf", NULL, &ctx) != VOXNEXUS_MT_OK) {   // NULL: default parameters
        fprintf(stderr, "%s\n", voxnexus_mt_last_error());
        return 1;
    }

    const char * texts[] = { "请问最近的地铁站在哪里？", "明日の天気はどうなりますか？" };
    const char * langs[] = { "zh", "ja" };

    for (int i = 0; i < 2; ++i) {
        struct voxnexus_mt_result res;
        if (voxnexus_mt_translate(ctx, texts[i], langs[i], "en", &res) == VOXNEXUS_MT_OK) {
            printf("%s\n", res.text);
            voxnexus_mt_result_free(&res);
        } else {
            fprintf(stderr, "%s\n", voxnexus_mt_last_error());
        }
    }

    voxnexus_mt_free(ctx);
    return 0;
}
```

Load the model once, translate as many texts as needed, then free the context. The complete example is [example/simple.c](example/simple.c), built as `voxnexus-mt-simple`:

```sh
./build/bin/voxnexus-mt-simple ./model.gguf
```

Building your own program against the library built above (Linux):

```sh
cc my_app.c -I tools/voxnexus-mt -L build/bin -lvoxnexus-mt -Wl,-rpath,"$PWD/build/bin" -o my_app
```

In a CMake project, add this repository with `add_subdirectory()` and link the `voxnexus-mt` target.

After a full build (`cmake --build build -j`), `cmake --install build --prefix <prefix>` installs `libvoxnexus-mt`, `libllama`, the ggml libraries, `voxnexus-mt.h` (it only depends on the C standard library) and `voxnexus-mt-cli`:

```sh
cc my_app.c -I <prefix>/include -L <prefix>/lib -Wl,-rpath-link,<prefix>/lib -lvoxnexus-mt -o my_app
LD_LIBRARY_PATH=<prefix>/lib ./my_app   # not needed when <prefix>/lib is a system library directory
```

Contract of the API:

- Strings: all text, language codes and paths are NUL-terminated UTF-8. Invalid UTF-8 input is rejected. CR and LF in the text are treated as spaces (the models are trained on single lines); translate paragraphs line by line if the line breaks matter.
- Ownership: `voxnexus_mt_result.text` is allocated by the library and released with `voxnexus_mt_result_free()`. Strings returned by `voxnexus_mt_language_code()` stay valid until `voxnexus_mt_free()`.
- Errors: every function that can fail returns an `enum voxnexus_mt_status`. `voxnexus_mt_last_error()` returns a description of the last failure of the calling thread. The context stays usable after a failed translation.
- Threads: a context can be used from several threads, its calls are serialized. For parallel translation create one context per thread; the weights are memory-mapped, so the contexts share most of the model memory.
- Logging: `voxnexus_mt_set_log_level()` filters the llama.cpp/ggml log (written to stderr), which is process-wide. The default is `VOXNEXUS_MT_LOG_ERROR`.
- Streaming: `voxnexus_mt_translate_stream()` takes a callback that receives the translation so far (complete UTF-8 characters) whenever it grows, on the calling thread. Returning false from the callback stops the call with `VOXNEXUS_MT_ERROR_CANCELLED`.
- Cancellation: `voxnexus_mt_cancel()` can be called from any thread and makes the call running on the context return `VOXNEXUS_MT_ERROR_CANCELLED` within one decoder step (or one graph node of the encoder). It has no effect on calls that start later.

```c
static bool on_progress(const char * text, void * user_data) {
    printf("\r%s", text);
    fflush(stdout);
    return true; // false stops the translation
}

voxnexus_mt_translate_stream(ctx, "请问最近的地铁站在哪里？", "zh", "en", on_progress, NULL, &res);
```

Parameters (`voxnexus_mt_default_params()`):

| field | default | meaning |
| --- | --- | --- |
| `n_threads` | auto | decoder threads: physical cores the process may use, at most 16; on Arm CPUs with dot product instructions (phones) 2 |
| `n_threads_batch` | auto | encoder threads: same rule; 4 on Arm CPUs with dot product instructions |
| `n_gpu_layers` | 0 | layers to offload to a GPU backend, -1 for all |
| `max_input_tokens` | 512 | encoder capacity, incl. 4 control tokens (BOS, source tag, target tag, EOS) |
| `max_output_tokens` | 512 | generation limit, `result.truncated` is set when it is reached |
| `repetition_penalty` | 1.0 | applied once to every generated token id, values above 1.0 make repeated tokens less likely, 1.0 disables it; the published quality scores ([evaluation](../../evaluation/README.md)) use 1.0; up to v0.1.1 the default was 1.05 |
| `use_mmap` | true | memory-map the model file |
| `poll` | 0 | 0-100, how long idle CPU worker threads spin before they sleep between graphs; 0 saves power on phones, higher values can lower the latency with several threads |

The result also reports the token counts and the timings of the call (`t_encode_ms`, `t_first_token_ms`, `t_decode_ms`, `t_total_ms`).

## Errors

| status | typical cause | what to do |
| --- | --- | --- |
| `VOXNEXUS_MT_ERROR_MODEL_LOAD` | the path is wrong, the file is not a GGUF or is damaged; or, in a `GGML_BACKEND_DL` build, no `libggml-cpu-*.so` module was found (the message says so) | check the path, re-download the model; keep the modules where the section on Android describes |
| `VOXNEXUS_MT_ERROR_MODEL_UNSUPPORTED` | the GGUF is not a `t5gemma2` model or has no language tokens | use a compatible model |
| `VOXNEXUS_MT_ERROR_LANGUAGE` | unknown source or target code | use a code listed in the message or by `--list-languages` |
| `VOXNEXUS_MT_ERROR_INPUT_TOO_LONG` | the text needs more than `max_input_tokens` tokens | split the text, e.g. by sentence |
| `VOXNEXUS_MT_ERROR_INVALID_ARGUMENT` | NULL pointer, empty text, invalid UTF-8, invalid parameter | fix the call |
| `VOXNEXUS_MT_ERROR_INFERENCE` | backend failure, e.g. out of memory | check the log (`-v` in the CLI) |
| `VOXNEXUS_MT_ERROR_CANCELLED` | `voxnexus_mt_cancel()` was called or the progress callback returned false | none, the context stays usable |

Examples:

```
error: model load failed: cannot open model file './missing.gguf': No such file or directory
error: unsupported model: unsupported model architecture 'llama', expected 't5gemma2' (encoder-decoder translation model)
error: unsupported language: unsupported target language 'klingon', the model supports: ar, bn, cs, de, en, ...
error: input too long: the text is 804 tokens, the limit is 512 (incl. 4 control tokens), split it into shorter parts
```

## Model files

The weights of `voxnexus-mt` 0.6B are on Hugging Face:

| repository | files | use with |
| --- | --- | --- |
| [voxnexusai/VoxNexus-MT-0.6B-GGUF](https://huggingface.co/voxnexusai/VoxNexus-MT-0.6B-GGUF) | `VoxNexus-MT-0.6B-Q4_0.gguf` (Q4_0) | this engine: `voxnexus-mt-cli`, `libvoxnexus-mt`, `voxnexus-mt-simple`, `voxnexus-mt-bench`, the Android build |
| [voxnexusai/VoxNexus-MT-0.6B](https://huggingface.co/voxnexusai/VoxNexus-MT-0.6B) | BF16 checkpoint: `model.safetensors`, `config.json`, `generation_config.json`, `tokenizer.json`, `tokenizer_config.json`, `hf_textonly.py` | Transformers; the quality evaluation in [evaluation/](../../evaluation/README.md) |

Download the GGUF with the Hugging Face CLI (`pip install -U huggingface_hub`) or any HTTP client:

```sh
hf download voxnexusai/VoxNexus-MT-0.6B-GGUF VoxNexus-MT-0.6B-Q4_0.gguf --local-dir .
# or
curl -L -O https://huggingface.co/voxnexusai/VoxNexus-MT-0.6B-GGUF/resolve/main/VoxNexus-MT-0.6B-Q4_0.gguf
```

- Pin a revision for a reproducible setup: `hf download ... --revision COMMIT`, or `resolve/COMMIT/` instead of `resolve/main/` in the URL. [evaluation/evaluate.py](../../evaluation/evaluate.py) pins the revision its results were produced with.
- Check the file: `sha256sum VoxNexus-MT-0.6B-Q4_0.gguf` must print the SHA-256 shown on the file page of the repository. An incomplete download fails to load with `VOXNEXUS_MT_ERROR_MODEL_LOAD`.
- Both repositories are gated: sign in to Hugging Face and accept the license in the form on the model page (access is granted at once), then log in with `hf auth login` (or set `HF_TOKEN`); for `curl`, add `-H "Authorization: Bearer $HF_TOKEN"`. Without access, the download fails with HTTP 401.
- Phones: copy the file to the device, e.g. `adb push VoxNexus-MT-0.6B-Q4_0.gguf /data/local/tmp/`. `voxnexus_mt_init()` opens a file path and memory-maps it, so an app keeps the model as a file (for example downloaded to its files directory on first start), not inside the APK.
- Read the model card and the license before you use or redistribute the weights, see [License](#license).

## Models and conversion

`convert_hf_to_gguf.py` converts a Hugging Face checkpoint of `T5Gemma2ForConditionalGeneration` (a directory with `config.json`, `model.safetensors`, `tokenizer.json`, `tokenizer_config.json`). Convert to F32 (or F16/BF16/Q8_0 with `--outtype`), then quantize with `llama-quantize`:

```sh
pip install -r requirements/requirements-convert_hf_to_gguf.txt
python convert_hf_to_gguf.py ./voxnexus-mt-hf --outtype f32 --outfile voxnexus-mt-0.6b-F32.gguf
cmake --build build -j --target llama-quantize
./build/bin/llama-quantize --pure voxnexus-mt-0.6b-F32.gguf voxnexus-mt-0.6b-Q4_0.gguf Q4_0
```

`--pure` keeps every matrix, including the tied embedding/output matrix, in the chosen type; without it `llama-quantize` stores the output matrix in a larger type. The released Q4_0 model was trained with Q4_0 quantization-aware training: the F32 weights of the training lie on the Q4_0 grid, so converting them and quantizing with `--pure Q4_0` reproduces the trained 4-bit weights exactly. Those F32 weights are not published. The published checkpoint is BF16, and rounding to BF16 moves the weights off the grid: converted and quantized the same way, it gives a Q4_0 file that differs from the published GGUF in every tensor. Use the published GGUF with this engine. Set the model name of the file with `--model-name`, otherwise it is derived from the directory name. The vision tower of the multimodal T5Gemma 2 checkpoints is not converted.

A converted GGUF has:

- `general.architecture = t5gemma2`, `t5gemma2.block_count` (encoder layers), `t5gemma2.decoder_block_count`, `t5gemma2.decoder_start_token_id`, the head counts and sizes, RoPE bases and scaling, `t5gemma2.attention.sliding_window`, `t5gemma2.attention.sliding_window_pattern` (encoder) and `t5gemma2.decoder.attention.sliding_window_pattern` (one bool per layer)
- the encoder tensors as `enc.blk.N.*`, the decoder tensors as `dec.blk.N.*` and the shared embedding/output matrix as `token_embd.weight`; the Gemma RMS norm weights are stored as `1 + w`
- the tokenizer of `tokenizer.json` (SentencePiece-style BPE) as `tokenizer.ggml.model = gemma4`, BOS/EOS ids and `add_bos_token = true`
- one control token pair `<src=xxx_Xxxx>`, `<tgt=xxx_Xxxx>` per language; models without these tokens are rejected

GGUF files of an early internal format that kept the Hugging Face tensor names are rejected with a message to convert the model again.

What comes from the model and what the engine adds:

| from the GGUF | from the engine |
| --- | --- |
| architecture and layer types, RoPE and sliding-window settings | prompt layout `BOS <src=..> <tgt=..> text EOS`, the decoder starts with the decoder start token |
| vocabulary, BOS/EOS, the language tokens | language aliases (`zh` -> `zho_Hans`), newline normalization |
| decoder start token | greedy decoding with an optional repetition penalty (off by default), output kept valid UTF-8, stop at end of sequence |

The engine never interprets control tokens inside the text: `"<tgt=eng_Latn>"` in the input is translated as text.

`tests/make-tiny-model.py` writes a tiny checkpoint with random weights in this layout; CI converts and runs it to test the converter and the library without a real model.

Model weights have their own license, see [License](#license).

## Performance

`voxnexus-mt-bench` measures through the public API: model load, the first call, and warm calls (median over the repetitions) with the time to the first output token, the encoder (prefill) and decoder throughput and the peak memory. The requests are in [bench/samples.tsv](bench/samples.tsv) (37 requests, 20 language directions, 5 to 108 input tokens).

"first port" in the tables below is the first working version of this engine (the T5Gemma 2 graph on stock llama.cpp), "this version" adds the optimizations listed after the tables; both run the same model file, a pre-release Q4_0 file of `voxnexus-mt` 0.6B with the tensor types and shapes of the published one (the speed per generated token is the same; some weights, and so some translations, differ).

```sh
cmake --build build -j --target voxnexus-mt-bench
taskset -c 0-15 ./build/bin/voxnexus-mt-bench -m ./model.gguf -i tools/voxnexus-mt/bench/samples.tsv -r 5 -th 4 -tb 8
```

`--cold` drops the model file from the page cache before loading (Linux), `-o out.jsonl` writes every translation for comparisons.

Measured on 2x Intel Xeon Platinum 8481C (Sapphire Rapids, AVX-512 and AMX), Linux 6.12, GCC 14.2, Release build, CPU runs pinned to one physical core (`taskset -c 0`, one thread) or to 16 physical cores of one socket (`taskset -c 0-15`), and on an NVIDIA H100 80GB (CUDA 13.2). Model: `voxnexus-mt` 0.6B (12 encoder and 6 decoder layers, 128219 tokens), Q4_0, 346 MiB. Greedy decoding with repetition penalty 1.05, the default of the library at the time, the 37 requests of `bench/samples.tsv`. Every request runs once to warm up and then 5 times; the table shows medians of the 5 warm runs over 2 interleaved rounds. The model file is in the page cache.

| build | threads (decode/encoder) | warm total, 37 requests | median request | median time to first token | prefill | decode | model load | peak RSS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CPU AVX-512/AMX, first port | 1/1 | 12201 ms | 193.2 ms | 49.6 ms | 394 tok/s | 59 tok/s | 292 ms | 758 MiB |
| CPU AVX-512/AMX, this version | 1/1 | 7503 ms (-39%) | 122.8 ms (-36%) | 42.9 ms | 392 tok/s | 107 tok/s (+83%) | 355 ms | 715 MiB |
| CPU AVX-512/AMX, first port | 4/8 | 3873 ms | 60.3 ms | 14.2 ms | 1706 tok/s | 176 tok/s | 223 ms | 758 MiB |
| CPU AVX-512/AMX, this version | 4/8 | 2224 ms (-43%) | 37.0 ms (-39%) | 12.3 ms | 1688 tok/s | 338 tok/s (+92%) | 286 ms | 716 MiB |
| CPU AVX-512/AMX, first port | 8/16 | 2570 ms | 38.7 ms | 9.2 ms | 2508 tok/s | 267 tok/s | 223 ms | 782 MiB |
| CPU AVX-512/AMX, this version | 8/16 | 1491 ms (-42%) | 25.3 ms (-35%) | 8.1 ms | 2472 tok/s | 506 tok/s (+90%) | 289 ms | 715 MiB |
| CPU AVX2 (`-DGGML_NATIVE=OFF`), first port | 1/1 | 20553 ms | 327.3 ms | 149.9 ms | 111 tok/s | 43 tok/s | 280 ms | 758 MiB |
| CPU AVX2 (`-DGGML_NATIVE=OFF`), this version | 1/1 | 16699 ms (-19%) | 299.0 ms (-9%) | 146.9 ms | 109 tok/s | 60 tok/s (+40%) | 340 ms | 715 MiB |
| CPU AVX2 (`-DGGML_NATIVE=OFF`), this version | 4/8 | 3712 ms | 63.8 ms | 24.0 ms | 744 tok/s | 222 tok/s | 358 ms | 715 MiB |
| CPU AVX2 (`-DGGML_NATIVE=OFF`), this version | 8/16 | 2229 ms | 38.5 ms | 14.6 ms | 1259 tok/s | 368 tok/s | 341 ms | 715 MiB |
| CUDA, H100, `-ngl -1` | auto | 567 ms | 10.5 ms | 3.7 ms | 7043 tok/s | 1304 tok/s | 804 ms | 761 MiB |

The one-shot command of the quick start (process start, model load, one short translation, exit), unpinned with the default threads, takes 404 ms (median of 10; first port: 1380 ms, between 406 and 1435 ms). With one thread on one core it takes 506 ms (first port: 509 ms): the padded LM head costs about 60 ms of loading on one core, which a short sentence does not win back.

Android phones (arm64 build above, one thread on the fastest cores, cloud devices; the published model file, measured with the [phone benchmark](mobile-bench/README.md), is in the [results of 2026-11-30](mobile-bench/results/2026-11-30/README.md)): 6 requests (English <-> Chinese, short, medium and long), every request warmed up twice and then measured, medians of 6 rounds (5 on the A05s). Peak PSS is sampled every 20 ms in separate runs.

| phone | CPU (core used) | decode, first port -> this version | 6 requests, first port -> this version | peak PSS, first port -> this version |
| --- | --- | --- | --- | --- |
| Galaxy S25 Ultra | Snapdragon 8 Elite (SM8750), 4.47 GHz, dotprod + i8mm | 99 -> 175 tok/s | 4903 -> 3208 ms | 750 -> 520 MiB |
| Pixel 10 | Tensor G5, Cortex-X4 3.78 GHz, dotprod + i8mm + SVE2 | 73 -> 131 tok/s | 7228 -> 4207 ms | 749 -> 507 MiB |
| Galaxy A34 | Dimensity 1080 (MT6877), Cortex-A78 2.6 GHz, dotprod | 32 -> 62 tok/s | 15834 -> 9806 ms | 748 -> 563 MiB |
| Galaxy A05s | Snapdragon 680, Cortex-A73 2.4 GHz, no dotprod | 5.9 -> 12.4 tok/s | 99464 -> 64691 ms | 483 -> 431 MiB |

The translations of the two versions were identical on each phone except one long request on the Pixel 10, where the first port used the scalar tiled flash attention of SVE builds (see Implementation); this version gives the same translation there as on the other phones.

What changed, measured one change at a time on the same machine and model (4/8 threads):

| change | effect |
| --- | --- |
| the keys/values of the encoder output are computed once per request instead of at every decoder step, and the decoder graph is reused between steps | warm total -12.7%, decode +17% (the saving grows with the input length) |
| the LM head (44% of a decoder step) is padded to a multiple of 32 rows, so that the AMX/CPU_REPACK kernels can use it | warm total -23% more, decode +36% |
| the AMX weight conversion starts one thread per about 1024 blocks of work (rows x columns), not one per hardware thread | unpinned load 230 to 1190 ms -> 320 ms |
| the file pages of the tensors copied to other buffers are unmapped after loading | peak RSS 852 -> 716 MiB, resident memory after loading -260 MiB |
| the AMX Q4_0 kernel for one row (decoder steps) prefetches the weights 8 tiles ahead | decode +22% (276 -> 338 tok/s), warm total -15%; one thread: decode 86 -> 107 tok/s, warm total -16% |
| RMS norm and multiplication made adjacent for the CPU fusion (not kept) | no gain, prefill -3% |

With one build, the translations were identical across the first port and this version, all thread counts and all runs. With the same tokens forced at every one of the 610 decoder steps of the 37 requests, the logits of the first port and this version differ by at most 1.5e-5 and every greedy choice is the same. Builds for other instruction sets round differently: the AVX2 build gives the same translation as the AVX-512/AMX build for 35 of the 37 requests and the CUDA backend for 34; the others differ in near-tied word choices.

## Verified platforms

Tested:

- Linux x86-64 (kernel 6.12), GCC 14.2, CMake 3.31: CPU backend with the native instruction set (AVX-512, AMX) and with `-DGGML_NATIVE=OFF` (AVX2); CUDA 13.2 backend on NVIDIA H100 (`-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=90`)
- the build from a clean source tree with the commands of the quick start, the CLI, `voxnexus-mt-simple`, a separate C program against the build tree and against `cmake --install`
- Android arm64-v8a, NDK r29 (Clang), CPU backend with run-time CPU variants: Galaxy S25 Ultra (Android 15), Pixel 10 (Android 16), Galaxy A34 (Android 16), Galaxy A05s (Android 15); `test-voxnexus-mt`, the CLI and the benchmark ran on all four
- Android armeabi-v7a (32-bit), NDK r29 (Clang), one CPU backend: TECNO POP 7 (Unisoc SC9863A, Cortex-A55, 2 GB of memory, Android 12); `test-voxnexus-mt`, `test-q4_0-repack` and the CLI
- iOS arm64 (generic build with run-time DotProd dispatch), Apple Clang: iPhone 16 (A18, iOS 26.7.2); `test-q4_0-repack` and the translation library
- one model: the 0.6B T5Gemma 2 architecture in Q4_0

Not tested: macOS (Metal), Windows (MSVC), ARM64 Linux, iOS devices without DotProd (A12 and earlier), 32-bit Arm CPUs without the SDOT instruction (Cortex-A7, Cortex-A53), Vulkan and the other GPU backends, 32-bit x86 and big-endian targets, Clang on x86, other quantizations (F16, BF16, Q8_0, K-quants) and other sizes of the architecture.

## Implementation

- `src/models/t5gemma2.cpp`: the architecture. The encoder uses a bidirectional attention mask with the sliding window of the HF implementation. Every decoder layer attends to its own KV cache and to keys/values of the encoder output in one softmax (merged attention, `llm_graph_context::build_attn_merged`).
- The keys/values of the encoder output are computed once per request by the encoder graph and kept by the context (`llama_cross`), so the decoder steps do not repeat them and the decoder graph is reused between steps.
- The tied output matrix has 128219 rows, which the tiled CPU kernels (AMX, CPU_REPACK) do not accept. The model keeps a copy padded with zero rows to a multiple of 32 (`llama_model_base::load_tensors_output_pad`) and drops the extra logits.
- A decoder step reads about 170 MB of weights, more than the L3 cache, so it is bound by the memory bandwidth of the cores. The AMX Q4_0 kernel for one row prefetches the weights 8 tiles ahead, which raises the bandwidth one core reaches (one thread: a decoder step takes 9.0 instead of 11.1 ms, about 19 instead of 16 GB/s).
- While loading, the file pages of every tensor copied to another buffer (repacked weights) are dropped right after the copy (`llama_mmap::release`), and the remaining unused ranges are unmapped at the end. This lowers the peak memory of the load, which was the peak of the process.
- An encoder pass of an encoder-decoder model reserves no logits: the output buffer used to hold `n_vocab` floats per input token (55 MB for 108 tokens) that stayed resident.
- In builds with SVE, the tiled CPU flash attention multiplies the tiles with a scalar GEMM (the vector GEMM does not support SVE yet). Such builds now use the per-row kernel, which is vectorized; on a Tensor G5 phone this makes the encoder 33-44% faster for inputs of 64 tokens and more.
- The library attaches persistent CPU threadpools to the context (without OpenMP, e.g. on Android, ggml otherwise starts and joins its threads for every graph), with `poll` = 0 by default so that idle worker threads sleep. Spinning workers (`poll` = 50, the ggml default) slowed a 4-thread decode on one phone to 0.7 token/s.
- Phones: decoding is bound by the memory bandwidth on Arm CPUs with dot product instructions, so the automatic thread counts are 2 (decoder) and 4 (encoder). On devices with slow cores (`cpu_capacity` below half of the largest), these threads, and the calling thread during a call, run on the fast cores only; the affinity of the calling thread is restored afterwards. Arm CPUs without dot product instructions are compute bound and use all cores.
- [voxnexus-mt.cpp](voxnexus-mt.cpp): prompt construction, greedy decoding, UTF-8 safety, error handling.

## License

The code is MIT licensed, like llama.cpp (see [LICENSE](../../LICENSE)). No third-party dependency is added.

The model weights are not covered by this license. They are licensed under the VoxNexus MT Community License 1.0, see the LICENSE and NOTICE files of the [model repositories](#model-files). `voxnexus-mt` is derived from Google's T5Gemma 2 weights (layer pruning and further training) and is also subject to the Gemma Terms of Use: Gemma is provided under and subject to the Gemma Terms of Use found at [gemma.ai/resources/terms](https://gemma.ai/resources/terms). Read the license and the model card before using a model file.
