#!/usr/bin/env bash
# Builds everything the phone benchmark runs, with one set of CMake options (pins.json) for every llama.cpp tree:
#   voxnexus  this repository: libvoxnexus-mt, llama.cpp and the runners for our engine and the GGUF competitors
#   stq1_0    llama.cpp pull request 22836 at the pinned commit, for HY-MT2 1.25-bit
#   upstream  unmodified upstream llama.cpp at the base of this repository, for the cross-check only
#   ort       ONNX Runtime (official Android package) and SentencePiece, for NLLB
# and a host build of this repository (llama-quantize, runners) for model preparation and checks.
# Output: WORK/stage/<runtime>/ (files pushed to the phone) and WORK/build-info.json.
#
# usage: ANDROID_NDK=/path/to/ndk/29.0.14206865 ./build.sh WORK_DIR
# env:   LLAMA_CPP_MIRROR  optional local clone of llama.cpp to clone the upstream commits from (saves the download)
#        JOBS              parallel build jobs (default: nproc)

set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd "$here/../../.." && pwd)
work=${1:?usage: build.sh WORK_DIR}
mkdir -p "$work"
work=$(cd "$work" && pwd)
jobs=${JOBS:-$(nproc)}
ndk=${ANDROID_NDK:?set ANDROID_NDK to the Android NDK directory}

pin() { python3 -c "import json, sys; d = json.load(open('$here/pins.json')); print(eval('d' + sys.argv[1]))" "$1"; }

ndk_version=$(sed -n 's/^Pkg.Revision *= *//p' "$ndk/source.properties")
if [ "$ndk_version" != "$(pin "['android_ndk']")" ]; then
    echo "error: NDK $ndk_version, the benchmark pins $(pin "['android_ndk']")" >&2
    exit 1
fi
mapfile -t options < <(pin "['cmake_options']" | python3 -c "import ast, sys; print('\n'.join(ast.literal_eval(sys.stdin.read())))")
android=(-DCMAKE_TOOLCHAIN_FILE="$ndk/build/cmake/android.toolchain.cmake" -DANDROID_ABI=arm64-v8a
         -DANDROID_PLATFORM="$(pin "['android_platform']")" -DANDROID_STL=c++_shared)
variants=(ggml-cpu-android_armv8.0_1 ggml-cpu-android_armv8.2_1 ggml-cpu-android_armv8.2_2 ggml-cpu-android_armv8.6_1
          ggml-cpu-android_armv9.0_1 ggml-cpu-android_armv9.2_1 ggml-cpu-android_armv9.2_2)
libcxx="$ndk/toolchains/llvm/prebuilt/linux-x86_64/sysroot/usr/lib/aarch64-linux-android/libc++_shared.so"

# clone of llama.cpp at a commit, from the mirror if given; extra repo (e.g. a fork) to fetch the commit from
checkout() { # dir commit [repo]
    local dir=$1 commit=$2 repo_url=${3:-https://github.com/ggml-org/llama.cpp}
    if [ ! -d "$dir/.git" ]; then
        git clone -q --no-checkout "${LLAMA_CPP_MIRROR:-https://github.com/ggml-org/llama.cpp}" "$dir"
    fi
    if ! git -C "$dir" cat-file -e "$commit^{commit}" 2>/dev/null; then
        git -C "$dir" fetch -q "$repo_url" "$commit" || return 1
    fi
    git -C "$dir" checkout -q --detach "$commit"
}

# PR 22836 at the pinned commit, or its base plus the stored patch; the git tree id must match either way
checkout_stq() {
    local dir=$work/src/llama-stq1_0
    local commit tree base
    commit=$(pin "['runtimes']['stq1_0']['commit']")
    tree=$(pin "['runtimes']['stq1_0']['tree']")
    base=$(pin "['runtimes']['stq1_0']['fallback_base_commit']")
    if ! checkout "$dir" "$commit" "$(pin "['runtimes']['stq1_0']['repo']")"; then
        echo "note: commit $commit not available, applying the stored patch to $base" >&2
        checkout "$dir" "$base"
        git -C "$dir" apply --index "$here/$(pin "['runtimes']['stq1_0']['fallback_patch']")"
    fi
    if [ "$(git -C "$dir" write-tree)" != "$tree" ]; then
        echo "error: source tree of the STQ1_0 runtime is not $tree" >&2
        exit 1
    fi
}

build_llama() { # name source extra-targets...
    local name=$1 src=$2
    shift 2
    cmake -S "$src" -B "$work/build/$name" "${options[@]}" "${android[@]}" > "$work/build/$name.configure.log"
    cmake --build "$work/build/$name" -j "$jobs" --target llama ggml ggml-base "${variants[@]}" "$@" > "$work/build/$name.build.log"
}

build_runner() { # name runner llama-source llama-lib [extra cmake args]
    local name=$1 runner=$2 src=$3 lib=$4
    shift 4
    cmake -S "$here/runners" -B "$work/build/runner-$name" -DCMAKE_BUILD_TYPE=Release "${android[@]}" \
          -DBENCH_RUNNER="$runner" -DLLAMA_SRC="$src" -DLLAMA_LIB="$lib" "$@" > "$work/build/runner-$name.configure.log"
    cmake --build "$work/build/runner-$name" -j "$jobs" > "$work/build/runner-$name.build.log"
}

stage() { # name files...
    local dir=$work/stage/$1
    shift
    rm -rf "$dir"
    mkdir -p "$dir"
    cp "$@" "$libcxx" "$dir/"
}

mkdir -p "$work/src" "$work/build" "$work/dl"

echo "== voxnexus (this repository)"
build_llama voxnexus "$repo" voxnexus-mt voxnexus-mt-bench llama-bench
b=$work/build/voxnexus/bin
build_runner voxnexus voxnexus "$repo" "$b"
build_runner voxnexus-llama llama "$repo" "$b"
stage voxnexus "$b"/lib*.so "$b/llama-bench" "$b/voxnexus-mt-bench" \
      "$work/build/runner-voxnexus/voxnexus-runner" "$work/build/runner-voxnexus-llama/llama-runner"

echo "== stq1_0 (llama.cpp pull request 22836)"
checkout_stq
build_llama stq1_0 "$work/src/llama-stq1_0" llama-bench
b=$work/build/stq1_0/bin
build_runner stq1_0 llama "$work/src/llama-stq1_0" "$b" -DBENCH_OLD_BATCH_API=ON
stage stq1_0 "$b"/lib*.so "$b/llama-bench" "$work/build/runner-stq1_0/llama-runner"

echo "== upstream llama.cpp (cross-check)"
checkout "$work/src/llama-upstream" "$(pin "['runtimes']['upstream']['commit']")"
build_llama upstream "$work/src/llama-upstream" llama-bench
b=$work/build/upstream/bin
build_runner upstream llama "$work/src/llama-upstream" "$b"
stage upstream "$b"/lib*.so "$b/llama-bench" "$work/build/runner-upstream/llama-runner"

echo "== ONNX Runtime and SentencePiece"
aar=$work/dl/onnxruntime-android-$(pin "['runtimes']['onnxruntime']['version']").aar
[ -f "$aar" ] || curl -sSfL --retry 3 -o "$aar" "$(pin "['runtimes']['onnxruntime']['url']")"
echo "$(pin "['runtimes']['onnxruntime']['sha256']")  $aar" | sha256sum -c --quiet
ort=$work/build/ort
rm -rf "$ort"
mkdir -p "$ort/include" "$ort/lib"
unzip -q -o "$aar" 'headers/*' 'jni/arm64-v8a/*' -d "$ort/aar"
cp "$ort"/aar/headers/* "$ort/include/"
cp "$ort/aar/jni/arm64-v8a/libonnxruntime.so" "$ort/lib/"
spm=$work/src/sentencepiece
spm_commit=$(pin "['sentencepiece']['commit']")
[ -d "$spm/.git" ] || git clone -q "$(pin "['sentencepiece']['repo']")" "$spm"
git -C "$spm" checkout -q --detach "$spm_commit"
cmake -S "$spm" -B "$work/build/sentencepiece" -DCMAKE_BUILD_TYPE=Release "${android[@]}" \
      -DSPM_ENABLE_SHARED=OFF -DSPM_ENABLE_TCMALLOC=OFF > "$work/build/sentencepiece.configure.log"
cmake --build "$work/build/sentencepiece" -j "$jobs" --target sentencepiece-static > "$work/build/sentencepiece.build.log"
build_runner ort ort "$repo" "$repo" -DORT_DIR="$ort" -DSPM_SRC="$spm" -DSPM_LIB="$work/build/sentencepiece/src/libsentencepiece.a"
stage ort "$ort/lib/libonnxruntime.so" "$work/build/runner-ort/ort-runner"

echo "== host build (model preparation and checks)"
cmake -S "$repo" -B "$work/build/host" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DGGML_NATIVE=OFF \
      -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_OPENSSL=OFF > "$work/build/host.configure.log"
cmake --build "$work/build/host" -j "$jobs" --target llama-quantize llama ggml ggml-base ggml-cpu voxnexus-mt voxnexus-mt-bench > "$work/build/host.build.log"
for runner in llama voxnexus; do
    cmake -S "$here/runners" -B "$work/build/host-runner-$runner" -DCMAKE_BUILD_TYPE=Release -DBENCH_RUNNER=$runner \
          -DLLAMA_SRC="$repo" -DLLAMA_LIB="$work/build/host/bin" > "$work/build/host-runner-$runner.configure.log"
    cmake --build "$work/build/host-runner-$runner" -j "$jobs" > "$work/build/host-runner-$runner.build.log"
done

echo "== build-info.json"
python3 - "$work" "$repo" "$here" "$ndk_version" "${options[@]}" <<'EOF'
import hashlib, json, pathlib, subprocess, sys

work, repo, here = (pathlib.Path(a) for a in sys.argv[1:4])
ndk = sys.argv[4]
options = sys.argv[5:]


def git(path, *args):
    return subprocess.run(['git', '-C', str(path), *args], capture_output=True, text=True, check=True).stdout.strip()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


info = {
    'harness_commit': git(repo, 'rev-parse', 'HEAD'),
    'harness_clean': git(repo, 'status', '--porcelain', '--', str(here)) == '',
    'android_ndk': ndk,
    'cmake_options': options,
    'trees': {
        'voxnexus': git(repo, 'rev-parse', 'HEAD'),
        'stq1_0': git(work / 'src/llama-stq1_0', 'rev-parse', 'HEAD'),
        'upstream': git(work / 'src/llama-upstream', 'rev-parse', 'HEAD'),
        'sentencepiece': git(work / 'src/sentencepiece', 'rev-parse', 'HEAD'),
    },
    'stage': {d.name: {f.name: sha(f) for f in sorted(d.iterdir())} for d in sorted((work / 'stage').iterdir())},
}
(work / 'build-info.json').write_text(json.dumps(info, indent=1) + '\n')
EOF
echo "done: $work/stage, $work/build-info.json"
