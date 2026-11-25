# Merging a new upstream llama.cpp release

This repository is the llama.cpp tree plus our additions (T5Gemma2 in `src/`, `tools/voxnexus-mt/`, the converter changes). To get upstream fixes and features, we merge a new llama.cpp release from time to time. The upstream base (release tag and commit) of the current version is recorded in the [README](../README.md).

## Setup (once)

```sh
git remote add upstream https://github.com/ggml-org/llama.cpp.git
git config remote.upstream.tagOpt --no-tags
```

Do not fetch or push upstream tags. llama.cpp also has `v*` tags (for example `v1.0.0`), and pushing one to this repository would start our release workflow. Push only our own tags (`git push origin v0.2.0`), never `git push --tags` or `git push --mirror`.

## 1. Merge

Pick an upstream release (`bNNNN`) on the [llama.cpp releases page](https://github.com/ggml-org/llama.cpp/releases) and find its commit:

```sh
git fetch upstream master
git ls-remote upstream refs/tags/bNNNN    # prints <commit> refs/tags/bNNNN
```

Merge it on a new branch:

```sh
git switch -c upstream-bNNNN master
git merge --no-ff -m "Merge llama.cpp bNNNN (<short commit>)" <commit>
```

Always merge, never rebase: once this repository is public, a rebase onto upstream rewrites published history and breaks every clone and fork. For the same reason, merge the pull request of the sync branch with a merge commit (not squash or rebase), so that the next upstream merge only brings new commits.

## 2. Resolve conflicts

This repository deletes or replaces several upstream files. When upstream changed them since the last merge, they conflict. Always keep our version:

| Files | Conflict | Resolution |
| --- | --- | --- |
| upstream workflows in `.github/workflows/`, `.github/actions/`, `.github/labeler.yml`, `CODEOWNERS`, upstream issue templates in `.github/ISSUE_TEMPLATE/` | "deleted by us" | keep deleted (`git rm`) |
| `.github/workflows/release.yml` (upstream has a file with the same name) | "both modified" | keep ours |
| `CONTRIBUTING.md`, `SECURITY.md`, `AGENTS.md`, `LICENSE`, `README.md`, `.github/pull_request_template.md`, `.github/ISSUE_TEMPLATE/config.yml` | "both modified" | keep ours, then read the upstream change and port what matters (for example a new copyright year in `LICENSE`, or a change of the upstream AI policy that `AGENTS.md` quotes) |

Workflows, actions and issue templates that upstream *added* since the last merge do not conflict: git adds them silently, and they would run in this repository. Delete them too. These commands do all of the above:

```sh
# our versions of the replaced files (only the ones that conflict are needed)
git checkout --ours -- .github/workflows/release.yml CONTRIBUTING.md SECURITY.md AGENTS.md LICENSE README.md \
    .github/pull_request_template.md .github/ISSUE_TEMPLATE/config.yml
git add .github/workflows/release.yml CONTRIBUTING.md SECURITY.md AGENTS.md LICENSE README.md \
    .github/pull_request_template.md .github/ISSUE_TEMPLATE/config.yml

# delete every upstream workflow, action and issue template, changed or new
git ls-files .github/workflows .github/actions .github/ISSUE_TEMPLATE .github/labeler.yml CODEOWNERS | sort -u | \
    grep -v -x -e .github/workflows/ci.yml -e .github/workflows/release.yml \
        -e .github/ISSUE_TEMPLATE/010-bug-report.yml -e .github/ISSUE_TEMPLATE/020-feature-request.yml \
        -e .github/ISSUE_TEMPLATE/config.yml | \
    xargs -r git rm -q -f --
```

`CLAUDE.md` is the upstream file: take upstream's version. Other upstream docs that mention the deleted workflows (for example `docs/build.md` and `docs/release.md`) stay as upstream has them, so that they do not conflict in the next merge.

Conflicts in source code (usually `src/llama-arch.*`, `src/llama-model.*`, `src/models/models.h`, `src/llama-graph.*`, `convert_hf_to_gguf.py`, `gguf-py/gguf/constants.py`) need a manual merge that keeps both the upstream change and our T5Gemma2 code. Then check that `LLM_ARCH_T5GEMMA2` still has a case in every switch over `LLM_ARCH_` values that upstream changed (`test-llama-archs` fails when one is missing).

Check that no conflict is left (`git diff --name-only --diff-filter=U` prints nothing), then commit the merge.

## 3. Verify

Rebuild from scratch and run the tests:

```sh
rm -rf build
cmake -B build -DCMAKE_BUILD_TYPE=Release -DLLAMA_FATAL_WARNINGS=ON
cmake --build build -j
ctest --test-dir build -L main --output-on-failure
```

`-L main` includes `test-llama-archs` and `test-voxnexus-mt`. Then:

- Run `test-voxnexus-mt` with a real model file and translate the benchmark samples in `tools/voxnexus-mt/bench/` with `voxnexus-mt-cli` (see [tools/voxnexus-mt/README.md](../tools/voxnexus-mt/README.md)). Compare the output with the previous base: changes in upstream kernels can change the output a little, but a large change is a bug.
- Compare the speed with `voxnexus-mt-bench` on the same machine, before and after the merge.
- If upstream changed `convert_hf_to_gguf.py`, `conversion/` or `gguf-py/`, convert a checkpoint again and check that the new GGUF file loads and translates like the old one. Also check that the old GGUF files still load.
- Build for Android as in the `android-arm64` job of [.github/workflows/ci.yml](../.github/workflows/ci.yml), and run the CLI on a device if you can.
- Push the branch and open a pull request, so that CI runs on all platforms.

## 4. Record the new base

- In the README, update the upstream base to the new release tag and commit.
- A tag push (`git push origin vX.Y.Z`) makes the release workflow build the packages and create a draft release. Before you publish it, add to its notes: "Based on llama.cpp bNNNN (<commit>)" and the upstream changes that matter for users (fixes, performance, new platforms).
