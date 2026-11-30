#!/usr/bin/env python3
# Cross-check on one phone with the official llama-bench, 1 thread on the bench core (-p 64 -n 64 -r 3):
#   - HY-MT2 1.25-bit (STQ1_0 runtime) and HY-MT2 Q4_0 (this repository), to compare with the runner numbers of bench.py
#   - two competitors on unmodified upstream llama.cpp and on this repository, to show that the runtime of this repository
#     does not slow the competitors down
# usage: crosscheck.py WORK --serial SERIAL --out DIR [--core N]
import argparse
import json
import logging
import pathlib
import shlex
import time

from bench import REMOTE, Device, bench_core, cool_down, identity, sha256, topology

HERE = pathlib.Path(__file__).resolve().parent
JOBS = [('voxnexus', 'hymt18b-q4'), ('stq1_0', 'hymt125'), ('voxnexus', 'qwen2b-q4'), ('upstream', 'qwen2b-q4'),
        ('voxnexus', 'gemmax2b-q4'), ('upstream', 'gemmax2b-q4')]
log = logging.getLogger('crosscheck')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('work', type=pathlib.Path)
    ap.add_argument('--serial', required=True)
    ap.add_argument('--out', type=pathlib.Path, required=True)
    ap.add_argument('--adb', default='adb')
    ap.add_argument('--core', type=int)
    ap.add_argument('--cool-wait', type=float, default=180)
    args = ap.parse_args()
    work, out = args.work.resolve(), args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s', datefmt='%H:%M:%S',
                        handlers=[logging.StreamHandler(), logging.FileHandler(out / 'host.log')])

    dev = Device(args.serial, args.adb)
    ident = identity(dev)
    cpus = topology(dev)
    core, last, source = bench_core(dev, ident, cpus, args.core)
    hw_max = next(c['max_freq_khz'] for c in cpus if c['id'] == core)
    rem = f'{REMOTE}/{out.name}'
    files = {}
    for runtime, mid in JOBS:
        for f in (work / 'stage' / runtime).iterdir():
            files[f'stage/{runtime}/{f.name}'] = f
        files[f'models/{mid}/model.gguf'] = work / 'models' / mid / 'model.gguf'
    dev.shell(f'rm -rf {rem}; mkdir -p ' + ' '.join(sorted({f'{rem}/{pathlib.PurePosixPath(k).parent}' for k in files})))
    for k, v in files.items():
        dev.push(v, f'{rem}/{k}')
    remote = dict(reversed(line.split()) for line in dev.shell(f'cd {rem} && find . -type f | xargs sha256sum', timeout=900).splitlines())
    bad = [k for k, v in files.items() if remote.get('./' + k) != sha256(v)]
    if bad:
        raise RuntimeError(f'files differ on the device: {bad[:5]}')
    dev.shell(f'chmod 755 {rem}/stage/*/llama-bench')

    results = []
    for runtime, mid in JOBS:
        waited, status, freq, capped = cool_down(dev, core, hw_max, args.cool_wait)
        cmd = (f'cd {rem}/stage/{runtime} && LD_LIBRARY_PATH=. taskset {sum(1 << c for c in range(core, last + 1)):x} ./llama-bench -m {rem}/models/{mid}/model.gguf '
               f'-t 1 -p 64 -n 64 -r 3 --poll 0 -o jsonl')
        text = dev.shell(cmd, timeout=1800, check=False)
        (out / f'{runtime}-{mid}.txt').write_text(text)
        rows = [json.loads(line) for line in text.splitlines() if line.startswith('{')]
        res = {'runtime': runtime, 'model': mid, 'cool_wait_s': waited, 'start_capped': capped, 'freq_after': dev.freq(core),
               'thermal_after': dev.thermal(), 'command': shlex.split(cmd)[-14:],
               'pp64_tps': next((r['avg_ts'] for r in rows if r.get('n_prompt') == 64), None),
               'tg64_tps': next((r['avg_ts'] for r in rows if r.get('n_gen') == 64), None)}
        results.append(res)
        log.info('%s %s: pp64 %s tok/s, tg64 %s tok/s', runtime, mid, res['pp64_tps'], res['tg64_tps'])
        time.sleep(15)
    dev.shell(f'rm -rf {rem}', timeout=300, check=False)
    (out / 'crosscheck.json').write_text(json.dumps({'identity': ident, 'core': core, 'core_last': last, 'core_source': source, 'results': results}, indent=1) + '\n')


if __name__ == '__main__':
    main()
