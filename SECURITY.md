# Security Policy

## Reporting a vulnerability

Please do not report security vulnerabilities in public issues, pull requests or discussions.

Report them privately through GitHub's private vulnerability reporting: open the **Security** tab of this repository and click **Report a vulnerability**.

Please include:

- the affected release tag or commit
- the platform (OS, CPU or device) and build flags
- steps to reproduce, with a proof of concept (input text, a GGUF file or a script that creates it, the command or API calls)
- the impact you expect (crash, memory corruption, code execution, information leak, ...)

This project is maintained on a reasonable-effort basis. Please give us up to 90 days to release a fix before you disclose the issue publicly.

## Scope

In scope is the code that this repository adds to or changes in llama.cpp:

- the T5Gemma2 architecture support in `src/` (for example `src/models/t5gemma2.cpp`)
- the voxnexus-mt library and tools in `tools/voxnexus-mt/`
- the GGUF converter changes in `conversion/` and `gguf-py/`
- the release packages built by the workflows in `.github/workflows/`

This repository contains the full llama.cpp source tree. If a vulnerability also affects upstream llama.cpp (for example in the GGUF parser, ggml or a backend), report it to us as above and additionally to llama.cpp as described in their [security policy](https://github.com/ggml-org/llama.cpp/blob/master/SECURITY.md). Upstream components that this repository does not change and does not ship in its release packages (for example `llama-server`, the RPC backend and the chat UI) are out of scope here: please report them upstream only. Fixes from upstream reach this repository when we merge a new upstream release (see [docs/upstream-sync.md](docs/upstream-sync.md)).

## Untrusted input

GGUF files and models from untrusted sources are untrusted input. A GGUF file contains metadata that the loader parses and tensor data that the engine reads directly, so a malformed or malicious file can trigger bugs in that code.

- Load only model files from sources you trust, and check the SHA-256 checksum of files you download against the value published with the model.
- If your application must load model files of unknown origin, load them in a sandbox (a separate process, a container or an app sandbox with minimal permissions).
- Text that your users or the network send to the translation functions is untrusted too. Limit its length, and treat the translated output as untrusted text (for example, escape it before you insert it into HTML).
