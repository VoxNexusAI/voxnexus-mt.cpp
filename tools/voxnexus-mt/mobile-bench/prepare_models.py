#!/usr/bin/env python3
# Produces every model file of the benchmark in WORK/models/<id>/ and checks it against models.json:
#   official  download of the vendor's GGUF at the pinned revision
#   convert   Hugging Face checkpoint (files pinned in hf-files.json) -> convert_hf_to_gguf.py -> llama-quantize (this repository)
#   onnx-int4 Hugging Face checkpoint -> optimum ONNX export -> 4-bit weights (quantize_nllb.py)
# Needs the host build of build.sh (llama-quantize) and the Python packages of requirements.txt.
# usage: prepare_models.py WORK [--only ID,...] [--hf-mirror DIR] [--search DIR] [--voxnexus-hf DIR] [--nllb-python PY]
#                          [--update-expected]
import argparse
import hashlib
import json
import logging
import os
import pathlib
import shutil
import subprocess
import sys
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / 'gguf-py'))
import gguf  # noqa: E402
from gguf_digest import digests  # noqa: E402

VOXNEXUS_FILES = ('config.json', 'generation_config.json', 'model.safetensors', 'tokenizer.json', 'tokenizer_config.json')
log = logging.getLogger('prepare_models')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while block := f.read(1 << 23):
            h.update(block)
    return h.hexdigest()


def download(url, dest, size, digest):
    headers = {'User-Agent': 'voxnexus-mt-mobile-bench'}
    if os.environ.get('HF_TOKEN'):
        headers['Authorization'] = 'Bearer ' + os.environ['HF_TOKEN']
    part = dest.with_name(dest.name + '.partial')
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120) as r, open(part, 'wb') as f:
        shutil.copyfileobj(r, f, 1 << 23)
    check(part, size, digest)
    part.replace(dest)


def check(path, size, digest):
    if size is not None and path.stat().st_size != size:
        raise SystemExit(f'{path}: {path.stat().st_size} bytes, expected {size}')
    got = sha256(path)
    if got != digest:
        raise SystemExit(f'{path}: sha256 {got}, expected {digest}')


def fetch(dest, size, digest, url, candidates):
    """dest with the given size and sha256: kept if present, else copied from a candidate file, else downloaded"""
    if dest.exists() and dest.stat().st_size == size and sha256(dest) == digest:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    for c in candidates:
        if c.is_file() and c.stat().st_size == size:
            part = dest.with_name(dest.name + '.partial')
            shutil.copyfile(c, part)
            if sha256(part) == digest:
                part.replace(dest)
                log.info('copied %s', dest.name)
                return
            part.unlink()
    log.info('downloading %s', url)
    download(url, dest, size, digest)


def hf_snapshot(work, repo, lock, mirror, tokenizer_only=False):
    """directory WORK/hf/<org>/<name> with the pinned files of repo (without the weights if tokenizer_only)"""
    entry = lock[repo]
    rev = entry['revision']
    dest = work / 'hf' / repo
    for f in entry['files']:
        if tokenizer_only and f['path'].endswith(('.safetensors', '.bin', '.pt')):
            continue
        candidates = [mirror / repo / rev / f['path']] if mirror else []
        fetch(dest / f['path'], f['size'], f['sha256'], f'https://huggingface.co/{repo}/resolve/{rev}/{f["path"]}', candidates)
    extra = sorted(str(p.relative_to(dest)) for p in dest.rglob('*') if p.is_file()) if dest.exists() else []
    unpinned = set(extra) - {f['path'] for f in entry['files']}
    if unpinned:
        raise SystemExit(f'{dest}: files not in hf-files.json: {sorted(unpinned)}')
    return dest


def tower_tokenizer_model(dest, donor):
    """Tower-Plus-2B has no tokenizer.model; the GemmaX2 one is used when both tokenizer.json files agree"""
    keys = ('model', 'normalizer', 'pre_tokenizer', 'decoder', 'added_tokens')
    a = json.loads((dest / 'tokenizer.json').read_text())
    b = json.loads((donor / 'tokenizer.json').read_text())
    if any(a.get(k) != b.get(k) for k in keys):
        raise SystemExit('the tokenizers of Tower-Plus-2B and GemmaX2 differ, tokenizer.model cannot be reused')
    tmp = dest.parent / (dest.name + '+tokenizer')
    if tmp.exists():
        shutil.rmtree(tmp)
    shutil.copytree(dest, tmp)
    shutil.copyfile(donor / 'tokenizer.model', tmp / 'tokenizer.model')
    # the converter takes the model name parts from the directory name
    final = tmp.parent / 'conv' / dest.name
    if final.exists():
        shutil.rmtree(final)
    final.parent.mkdir(parents=True, exist_ok=True)
    tmp.rename(final)
    return final


def run(cmd, log_path):
    log.info('$ %s', ' '.join(str(c) for c in cmd))
    # a fixed hash seed makes the PyTorch ONNX export name its tensors the same way in every run
    env = dict(os.environ, PYTHONHASHSEED='0')
    with open(log_path, 'w') as f:
        r = subprocess.run([str(c) for c in cmd], stdout=f, stderr=subprocess.STDOUT, env=env)
    if r.returncode:
        raise SystemExit(f'failed ({r.returncode}), see {log_path}')


def convert(work, m, src_dir, out_dir):
    s = m['source']
    f_gguf = out_dir / f'{m["id"]}-{s["outtype"]}.gguf'
    model = out_dir / 'model.gguf'
    run([sys.executable, REPO / 'convert_hf_to_gguf.py', src_dir, '--outtype', s['outtype'], '--model-name', s['model_name'],
         '--outfile', f_gguf, *s.get('convert_args', [])], out_dir / 'convert.log')
    quantize = work / 'build' / 'host' / 'bin' / 'llama-quantize'
    run([quantize, *s['quantize'], f_gguf, model, s['type']], out_dir / 'quantize.log')
    f_gguf.unlink()
    return model


def onnx_int4(m, src_dir, out_dir, python):
    export = out_dir / 'fp32'
    if export.exists():
        shutil.rmtree(export)
    run([python, '-m', 'optimum.commands.optimum_cli', 'export', 'onnx', '--model', src_dir, '--task', 'text2text-generation-with-past', '--no-post-process',
         '--device', 'cpu', export], out_dir / 'export.log')
    run([python, HERE / 'quantize_nllb.py', export, src_dir, out_dir], out_dir / 'quantize.log')
    shutil.rmtree(export)


def describe(path):
    reader = gguf.GGUFReader(str(path))
    types = {}
    for t in reader.tensors:
        types[t.tensor_type.name] = types.get(t.tensor_type.name, 0) + 1
    head = [t for t in reader.tensors if t.name in ('output.weight', 'token_embd.weight')]
    return {'tensor_types': dict(sorted(types.items())), 'lm_head': {t.name: t.tensor_type.name for t in head}}


def produce(work, m, lock, args):
    s = m['source']
    out_dir = work / 'models' / m['id']
    out_dir.mkdir(parents=True, exist_ok=True)
    got = {}
    if s['kind'] == 'official':
        model = out_dir / 'model.gguf'
        search = [d / s['file'] for d in args.search]
        fetch(model, s['size'], m['expected']['sha256'], f'https://huggingface.co/{s["repo"]}/resolve/{s["revision"]}/{s["file"]}', search)
        got['sha256'] = m['expected']['sha256']
        if m['runtime'] != 'stq1_0':  # gguf-py cannot read the STQ1_0 type
            got.update(describe(model))
    elif s['kind'] == 'convert':
        if s['hf'] == 'local':
            if not args.voxnexus_hf:
                raise SystemExit(f'{m["id"]}: --voxnexus-hf is required until the checkpoint is published')
            src = work / 'hf' / 'local' / m['id']
            src.mkdir(parents=True, exist_ok=True)
            for name in VOXNEXUS_FILES:
                shutil.copyfile(args.voxnexus_hf / name, src / name)
        else:
            src = hf_snapshot(work, s['hf'], lock, args.hf_mirror)
            if 'tokenizer_model_from' in s:
                src = tower_tokenizer_model(src, hf_snapshot(work, s['tokenizer_model_from'], lock, args.hf_mirror))
        model = convert(work, m, src, out_dir)
        got['sha256'] = sha256(model)
        got.update(digests(model))
        got.update(describe(model))
    elif s['kind'] == 'onnx-int4':
        onnx_int4(m, hf_snapshot(work, s['hf'], lock, args.hf_mirror), out_dir, args.nllb_python)
        q = json.loads((out_dir / 'quantization.json').read_text())
        got['files'] = {k: v['sha256'] for k, v in q['files'].items()}
        got['weights'] = q['weights_digest']
    got['bytes'] = sum(p.stat().st_size for p in out_dir.iterdir() if p.suffix in ('.gguf', '.onnx'))
    return got


def compare(m, got):
    exp = m['expected']
    keys = [k for k in ('sha256', 'files', 'weights') if k in exp]
    bad = [k for k in keys if exp[k] != got.get(k)]
    if not keys:
        return 'no expected value'
    return 'MISMATCH ' + ', '.join(bad) if bad else 'ok'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('work', type=pathlib.Path)
    ap.add_argument('--only', default='', help='comma-separated model ids')
    ap.add_argument('--hf-mirror', type=pathlib.Path, help='local copies as DIR/<org>/<name>/<revision>/<file>')
    ap.add_argument('--search', type=pathlib.Path, action='append', default=[], help='directory with official GGUF files')
    ap.add_argument('--voxnexus-hf', type=pathlib.Path, help='Hugging Face checkpoint of voxnexus-mt')
    ap.add_argument('--nllb-python', type=pathlib.Path, default=pathlib.Path(sys.executable),
                    help='Python with requirements-nllb.txt for the NLLB export (default: this one)')
    ap.add_argument('--update-expected', action='store_true', help='write the produced values to models.json (maintainers)')
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    if pathlib.Path(gguf.__file__).resolve().parents[1] != (REPO / 'gguf-py').resolve():
        raise SystemExit('gguf must be imported from the gguf-py directory of this repository')

    registry = json.loads((HERE / 'models.json').read_text())
    lock = json.loads((HERE / 'hf-files.json').read_text())
    work = args.work.resolve()
    only = set(filter(None, args.only.split(',')))
    report = {}
    failed = False
    for m in registry['models']:
        if only and m['id'] not in only:
            continue
        log.info('== %s', m['id'])
        got = produce(work, m, lock, args)
        result = compare(m, got)
        failed |= result.startswith('MISMATCH')
        report[m['id']] = {'result': result, **got}
        log.info('%s: %s', m['id'], result)
        if args.update_expected:
            m['expected'] = {k: got[k] for k in ('sha256', 'files', 'weights') if k in got}
    out = work / 'models' / 'models-report.json'
    out.write_text(json.dumps(report, indent=1) + '\n')
    if args.update_expected:
        (HERE / 'models.json').write_text(json.dumps(registry, indent=1, ensure_ascii=False) + '\n')
    log.info('wrote %s', out)
    if failed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
