# Contributing

## What this repository is

voxnexus-mt.cpp is a downstream fork of [llama.cpp](https://github.com/ggml-org/llama.cpp). It is the on-device inference engine for the VoxNexus translation model voxnexus-mt, an encoder-decoder model of the T5Gemma 2 architecture. It keeps the full llama.cpp tree and adds:

- the T5Gemma2 architecture in `src/` (`src/models/t5gemma2.cpp` and the related changes)
- the voxnexus-mt C library and its tools in `tools/voxnexus-mt/`
- GGUF conversion for T5Gemma 2 checkpoints in `conversion/` and `gguf-py/`

New llama.cpp releases are merged in from time to time, see [docs/upstream-sync.md](docs/upstream-sync.md).

## Which changes are welcome

- fixes and performance work for the T5Gemma2 architecture
- the voxnexus-mt library, CLI, example and benchmark
- the converter for voxnexus-mt and T5Gemma 2 checkpoints
- build and runtime fixes for platforms we target (Android, Linux, macOS, Windows, iOS)
- tests and documentation for the above

General llama.cpp changes (ggml ops and backends, other model architectures, the server, `common/`, the chat UI) belong upstream: please send them to llama.cpp, and we get them with the next upstream merge. Every change to upstream files makes future merges harder, so keep such changes small and send them upstream too when they are useful there.

For a large change or a new public API, open an issue first.

## Developer Certificate of Origin

Every commit must be signed off under the [Developer Certificate of Origin](https://developercertificate.org/) (DCO). The sign-off certifies that you wrote the change or otherwise have the right to submit it under the license of this repository. Add it with:

```sh
git commit -s
```

This adds a line `Signed-off-by: Your Name <your email>` to the commit message. To add a missing sign-off to the commits of your branch: `git rebase --signoff master`.

## AI-assisted contributions

AI-assisted contributions are allowed, with two conditions:

- Disclose in the pull request how AI was used (the pull request template has a field for this). Trivial autocomplete needs no disclosure.
- You must understand every line you submit and be able to explain it to a reviewer without AI help. You are responsible for the change, however it was produced.

Changes that you send to upstream llama.cpp follow the stricter llama.cpp AI policy, see [AGENTS.md](AGENTS.md).

## Coding style

Keep the llama.cpp style, so that the code reads like the rest of the tree and upstream merges stay easy:

- C++17 (C for the public headers). Avoid fancy modern STL constructs and templates, keep it simple.
- 4 spaces for indentation, braces on the same line, `void * ptr`, `int & a`, no trailing whitespace.
- `snake_case` for functions, variables and types. Names optimize for a common prefix (`number_small`, not `small_number`). Enum values are upper case and prefixed with the enum name. Functions follow `<class>_<action>_<noun>`. The public C API uses sized integer types (`int32_t`) and the `voxnexus_mt_` prefix.
- No new third-party dependencies.
- ASCII only in code and docs (`-` not an em-dash, `->` not an arrow).
- Short comments (1-2 lines) in simple English, only where the code is not clear on its own. Do not hard-wrap comments to a column width.
- C/C++ file names are lowercase with dashes, Python file names lowercase with underscores.
- When unsure about formatting, use `clang-format` with the repository's `.clang-format`. Python code must pass `flake8` with the repository's `.flake8`.

The full llama.cpp rules are in the [llama.cpp CONTRIBUTING.md](https://github.com/ggml-org/llama.cpp/blob/master/CONTRIBUTING.md#coding-guidelines).

## Tests to run before a pull request

```sh
cmake -B build -DCMAKE_BUILD_TYPE=Release -DLLAMA_FATAL_WARNINGS=ON
cmake --build build -j
ctest --test-dir build -L main --output-on-failure
```

`-L main` includes `test-voxnexus-mt` and the `test-llama-archs` checks. Depending on the change, also:

- library or CLI changes: run `test-voxnexus-mt` with a real model file and try `voxnexus-mt-cli` on a few sentences, see [tools/voxnexus-mt/README.md](tools/voxnexus-mt/README.md)
- performance changes: compare `voxnexus-mt-bench` before and after on the same machine
- converter changes: `flake8 convert_hf_to_gguf.py conversion gguf-py`, convert a checkpoint and translate with the result
- platform fixes: build for that platform (the Android cross build is in [.github/workflows/ci.yml](.github/workflows/ci.yml)) and say in the pull request on which device you tested
- bug fixes: add a regression test where possible

Write in the pull request which tests you ran and on which platform.
