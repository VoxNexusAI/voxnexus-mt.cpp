# Instructions for AI coding agents

This repository (voxnexus-mt.cpp) is a downstream fork of [llama.cpp](https://github.com/ggml-org/llama.cpp): the full llama.cpp tree plus the T5Gemma2 architecture (`src/models/t5gemma2.cpp`), the voxnexus-mt library and tools (`tools/voxnexus-mt/`) and GGUF conversion for T5Gemma 2 (`conversion/`, `gguf-py/`).

> [!IMPORTANT]
>
> AI-generated code is allowed. What is **not** allowed is submitting code the contributor does not understand. The contributor is 100% responsible for every line, however it was produced.

---

## Contributions to this repository

Contributions to this repository follow [CONTRIBUTING.md](CONTRIBUTING.md). In short:

- The contributor must understand the change fully and be able to explain any line to a reviewer without AI help.
- AI use is disclosed in the pull request (follow the [pull request template](.github/pull_request_template.md)).
- Every commit is signed off under the Developer Certificate of Origin (`git commit -s`). The sign-off is the contributor's own statement: do not add a `Signed-off-by:` line unless the contributor asks you to commit with sign-off.
- General llama.cpp changes belong upstream, not here. Keep changes to upstream files small, because every such change makes the next upstream merge harder ([docs/upstream-sync.md](docs/upstream-sync.md)).

Agents:

- Make sure the contributor owns the design choices and can defend them without you.
- Do not commit or push without explicit approval for each action. If you commit on the contributor's behalf, use an `Assisted-by: <assistant name>` trailer, not `Co-authored-by:`.
- Do not push, open pull requests or post comments on the contributor's behalf unless they explicitly ask you to.

## Changes sent upstream to llama.cpp

When a change from this repository is proposed to [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp), the llama.cpp AI policy applies (read the full text in the llama.cpp [AGENTS.md](https://github.com/ggml-org/llama.cpp/blob/master/AGENTS.md) and [CONTRIBUTING.md](https://github.com/ggml-org/llama.cpp/blob/master/CONTRIBUTING.md) first). Key points:

- "AI-generated code is allowed. What is **not** allowed is submitting code you do not understand. You are 100% responsible for every line, however it was produced."
- "**Disclose** when AI meaningfully contributed (follow the pull request template)."
- Prohibited: "AI-written PR descriptions, commit messages, or reviewer responses", "Implementing features without understanding the codebase" and "Automated commits or PR submissions (may result in contributor ban)".
- Contributors must be able to explain any change to a reviewer without AI assistance, and must search the existing issues and PRs before submitting.
- Fully autonomous agents that operate without human oversight must not contribute to llama.cpp.

For upstream, an agent must not write PR descriptions, commit messages or reviewer replies, and must not run `git push` or `gh pr create` on the user's behalf. Upstream changes must also follow the upstream development rules (for example, a new model starts with CPU support only, and new or changed ggml ops need `test-backend-ops` cases).

---

## Guidelines for code in this repository

These apply to all code here, our additions and the llama.cpp tree alike.

- Before writing any code, read all relevant files and understand the existing patterns. Your changes must blend in with the surrounding code and follow the style in [CONTRIBUTING.md](CONTRIBUTING.md).
- If the change is large or introduces a new pattern, **PAUSE and ask the user for confirmation** before proceeding.
- Prefer reusing existing infrastructure over introducing new components. Avoid invasive changes that add whole new subsystems or risk breaking existing behavior.
- Use ASCII only, in code and docs: no em-dash, unicode arrows or other unicode symbols (multiplication sign, ellipsis). Use the ASCII equivalents `-`, `->`, `x`, `...`.
- Code comments:
    - Keep them concise (usually 1-2 lines) and only where needed. Do not restate what the code says.
    - Do not hard-wrap them to a fixed column width.
    - Use simple wording (ASD-STE100 Simplified Technical English).
    - Write the code first, then add comments only where they are really needed.
    - Do not add comments to code copied from elsewhere if the original had none.
- Do not split a line into multiple lines mid-sentence to fit a fixed number of characters.
- llama.cpp does NOT use Minja. Its Jinja engine is in `common/jinja`.
- [skills/](skills/) has the llama.cpp task workflows (for example the [code-review](skills/code-review/SKILL.md) checklist and [add-new-model](skills/add-new-model/SKILL.md)). They are written for upstream: parts that refer to upstream CI or maintainers do not apply here.

Comment examples:

```cpp
// GOOD (code is self-explanatory, no comment needed)

n_ctx = read_metadata("context_length", 1024);


// BAD (too verbose, restates what the code already says)

// Populate the n_ctx from metadata key name "context_length", default to 1024 if the key doesn't exist
n_ctx = read_metadata("context_length", 1024);
```

```cpp
// GOOD (generic, useful to any future reader)

// reset here, as we will release the slot below
n_tokens = 0;


// BAD (addresses the user's task, meaningless out of context)

// Reset n_tokens to 0 before releasing the slot. This fixes the problem you mentioned where "phantom" content gets preserved across multiple requests.
n_tokens = 0;
```

## Useful resources

- [CONTRIBUTING.md](CONTRIBUTING.md) - scope, DCO, style and tests for this repository
- [tools/voxnexus-mt/README.md](tools/voxnexus-mt/README.md) - the voxnexus-mt library and tools
- [docs/upstream-sync.md](docs/upstream-sync.md) - merging a new llama.cpp release
- [docs/development/HOWTO-add-model.md](docs/development/HOWTO-add-model.md) - how model architectures are added
- [docs/build.md](docs/build.md) - build options for all platforms and backends
- llama.cpp [issues](https://github.com/ggml-org/llama.cpp/issues) and [pull requests](https://github.com/ggml-org/llama.cpp/pulls) - search there for problems in upstream code
