#!/usr/bin/env python3
# Runs one plan (our engine and two competitors, plans.json) on one Android phone over adb and records every call.
# Protocol: one bound CPU core (a cluster of identical cores on the phones of devices.json that need it), 1 thread, poll 0, greedy decoding, at most 512 output tokens, 180 s per request; one process
# per (model, input, mode) with 2 warm-up and ROUNDS measured calls; speed and memory (20 ms PSS sampling) in separate
# processes; the models of a plan run back to back in a rotated order for every input and mode. Cool-down gate: before each
# process, and in speed processes before every call, the thermal status must be 0 and the frequency cap of the core at least
# 95% of its maximum (at most --cool-wait s). A connection failure ends the attempt; the next attempt with the same OUT runs
# the open groups (input, mode) again for all models; every attempt is kept.
# Needs WORK from build.sh and prepare_models.py. Results: OUT/results.json, OUT/metadata.json, raw output in OUT/raw/.
# usage: bench.py WORK --serial SERIAL --plan p1 --out DIR [--cases ID,...] [--core N] [--rounds 6] [--pause 15] [--cool-wait 180]
import argparse
import hashlib
import json
import logging
import pathlib
import re
import shlex
import subprocess
import time

from protocol import COOL_MIN_CAP, EXIT_MARKER, choose_core, retryable, validate

HERE = pathlib.Path(__file__).resolve().parent
MODES = ('speed', 'memory')
REMOTE = '/data/local/tmp/mobile-bench'
NLLB_FILES = ('encoder_model.onnx', 'decoder_model_merged.onnx', 'vocab.json', 'sentencepiece.bpe.model')
log = logging.getLogger('bench')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while block := f.read(1 << 23):
            h.update(block)
    return h.hexdigest()


class Device:
    def __init__(self, serial, adb='adb'):
        self.adb = [adb, '-s', serial]

    def shell(self, cmd, timeout=120, check=True):
        r = subprocess.run(self.adb + ['shell', cmd], capture_output=True, text=True, timeout=timeout)
        if check and r.returncode:
            raise RuntimeError(f'adb shell failed ({r.returncode}): {cmd[:80]}: {(r.stderr or r.stdout)[-400:]}')
        return r.stdout

    def push(self, local, remote, timeout=1800):
        r = subprocess.run(self.adb + ['push', str(local), remote], capture_output=True, text=True, timeout=timeout)
        if r.returncode:
            raise RuntimeError(f'adb push failed: {local}: {r.stderr[-400:]}')

    def thermal(self):
        out = self.shell('dumpsys thermalservice 2>/dev/null | grep -m1 "Thermal Status"', check=False)
        m = re.search(r'(\d+)', out)
        return int(m.group(1)) if m else -1

    def freq(self, core):
        base = f'/sys/devices/system/cpu/cpu{core}/cpufreq'
        out = self.shell(f'cat {base}/scaling_cur_freq {base}/scaling_max_freq', check=False).split()
        return [int(x) for x in out] if len(out) == 2 and all(x.isdigit() for x in out) else None


def cool_down(dev, core, hw_max, limit):
    """waits until the thermal status is 0 and the core's frequency cap is at least COOL_MIN_CAP of its hardware maximum;
    returns the wait (s), the thermal status, the [current, cap] frequency and whether the cap was still lowered"""
    waited = 0.0
    while True:
        status, freq = dev.thermal(), dev.freq(core)
        capped = bool(freq and hw_max and freq[1] < COOL_MIN_CAP * hw_max)
        if (status <= 0 and not capped) or waited >= limit:
            return waited, status, freq, capped
        time.sleep(5)
        waited += 5


def identity(dev):
    props = ('ro.soc.model', 'ro.product.manufacturer', 'ro.product.model', 'ro.build.version.sdk', 'ro.build.fingerprint')
    ident = {p: dev.shell(f'getprop {p}').strip() for p in props}
    # one physical unit = one hash of its serial numbers and boot id; the values themselves are not recorded
    unit = dev.shell('getprop ro.serialno; getprop ro.boot.serialno; settings get secure android_id', check=False)
    ident['unit'] = hashlib.sha256(unit.encode()).hexdigest()[:12]
    ident['boot'] = hashlib.sha256(dev.shell('cat /proc/sys/kernel/random/boot_id').encode()).hexdigest()[:12]
    return ident


def topology(dev):
    script = ('for d in /sys/devices/system/cpu/cpu[0-9]*; do n=${d##*cpu}; o=$(cat $d/online 2>/dev/null); '
              'c=$(cat $d/cpu_capacity 2>/dev/null); f=$(cat $d/cpufreq/cpuinfo_max_freq 2>/dev/null); echo "$n ${o:-1} ${c:-0} ${f:-0}"; done')
    cpus = []
    for line in dev.shell(script).split('\n'):
        if line.strip():
            n, online, cap, freq = line.split()
            cpus.append({'id': int(n), 'online': online == '1', 'capacity': int(cap), 'max_freq_khz': int(freq)})
    return sorted(cpus, key=lambda c: c['id'])


def cpu_spec(core, last):
    """the CPU argument of the runners: one CPU (N) or a cluster of identical CPUs (N-M)"""
    return str(core) if last == core else f'{core}-{last}'


def bench_core(dev, ident, cpus, forced):
    """(first CPU, last CPU, source): one core, or for a phone of devices.json with core_last the cluster core..core_last"""
    last = None
    if forced is not None:
        core, source = forced, 'command line'
    else:
        core, source = choose_core(cpus), 'largest cpu_capacity'
        for o in json.loads((HERE / 'devices.json').read_text())['overrides']:
            if ident['ro.soc.model'] == o['soc'] and ident['ro.product.model'].startswith(o['product_prefix']):
                core, last, source = o['core'], o.get('core_last'), 'devices.json: ' + o['reason']
    last = core if last is None else last
    mask = sum(1 << c for c in range(core, last + 1))
    probe = dev.shell(f'taskset {mask:x} sh -c "grep Cpus_allowed_list /proc/self/status"', check=False).split()
    if not probe or probe[-1] != cpu_spec(core, last):
        raise RuntimeError(f'CPU {cpu_spec(core, last)} cannot be bound: {probe}')
    return core, last, source


def assets(work, models, cases):
    """remote path -> local file of everything a plan needs"""
    files = {}
    for m in models:
        stage = work / 'stage' / m['runtime']
        for f in stage.iterdir():
            files[f'stage/{m["runtime"]}/{f.name}'] = f
        if m['runner'] == 'ort':
            for name in NLLB_FILES:
                files[f'models/{m["id"]}/{name}'] = work / 'models' / m['id'] / name
        else:
            files[f'models/{m["id"]}/model.gguf'] = work / 'models' / m['id'] / 'model.gguf'
        for c in cases:
            files[f'prompts/{m["id"]}/{c["id"]}.json'] = HERE / 'prompts' / m['id'] / f'{c["id"]}.json'
    return files


def groups(models, cases):
    out = []
    for i, c in enumerate(cases):
        for j, mode in enumerate(MODES):
            k = (len(MODES) * i + j) % len(models)
            out.append({'key': f'{c["id"]}|{mode}', 'case': c['id'], 'mode': mode, 'order': models[k:] + models[:k]})
    return out


def run_process(dev, rem, m, case_id, mode, cpu, rounds, cool_wait, raw):
    """one runner process; the gate before every call runs in speed processes only (memory does not depend on the clock)"""
    model_path = f'{rem}/models/{m["id"]}' + ('' if m['runner'] == 'ort' else '/model.gguf')
    gate = int(cool_wait) if mode == 'speed' else 0
    cmd = (f'cd {rem}/stage/{m["runtime"]} && LD_LIBRARY_PATH=. ./{m["runner"]}-runner {model_path} '
           f'{rem}/prompts/{m["id"]}/{case_id}.json {cpu} {mode} {rounds} 1 {gate}; echo "{EXIT_MARKER}$?"')
    t0 = time.time()
    try:
        r = subprocess.run(dev.adb + ['shell', cmd], capture_output=True, text=True, timeout=(2 + rounds) * (180 + gate) + 600)
        out, err, rc = r.stdout, r.stderr, r.returncode
    except subprocess.TimeoutExpired as e:
        out, err, rc = e.stdout or '', 'HOST TIMEOUT', -9
        dev.shell(f'pkill -f {shlex.quote(rem)}', check=False)
    if isinstance(out, bytes):
        out = out.decode('utf-8', 'replace')
    err = err or ''
    raw.write_text(out + '\n--- stderr ---\n' + err)
    items, transport = [], True
    for line in out.splitlines():
        if line.startswith('{'):
            try:
                items.append(json.loads(line))
            except json.JSONDecodeError:
                pass
        elif line.startswith(EXIT_MARKER) and line[len(EXIT_MARKER):].strip().isdigit():
            rc, transport = int(line[len(EXIT_MARKER):]), False
    return items, rc, transport, err, time.time() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('work', type=pathlib.Path)
    ap.add_argument('--serial', required=True)
    ap.add_argument('--plan', required=True, help='a plan of plans.json, or comma-separated model ids')
    ap.add_argument('--cases', help='comma-separated input ids (default: all)')
    ap.add_argument('--out', type=pathlib.Path, required=True)
    ap.add_argument('--adb', default='adb')
    ap.add_argument('--core', type=int)
    ap.add_argument('--rounds', type=int, default=6)
    ap.add_argument('--pause', type=float, default=15, help='seconds between processes')
    ap.add_argument('--cool-wait', type=int, default=180, help='longest wait of the cool-down gate (s)')
    args = ap.parse_args()
    work = args.work.resolve()
    out = args.out.resolve()
    (out / 'raw').mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s', datefmt='%H:%M:%S',
                        handlers=[logging.StreamHandler(), logging.FileHandler(out / 'host.log')])

    registry = {m['id']: m for m in json.loads((HERE / 'models.json').read_text())['models']}
    plans = json.loads((HERE / 'plans.json').read_text())
    ids = [plans['anchor'], *plans['plans'][args.plan]] if args.plan in plans['plans'] else args.plan.split(',')
    models = [registry[i] for i in ids]
    cases = json.loads((HERE / 'cases' / 'flores-6.json').read_text())['cases']
    if args.cases:
        cases = [c for c in cases if c['id'] in args.cases.split(',')]
    todo = groups(ids, cases)
    results_path = out / 'results.json'
    results = json.loads(results_path.read_text()) if results_path.exists() else []
    final = {(r['group'], r['model']) for r in results if r['accepted'] or not retryable(r['transport_error'], r['reasons'])}
    todo = [g for g in todo if not all((g['key'], m) in final for m in g['order'])]
    if not todo:
        log.info('nothing to do: every process of %s has a final result', out)
        return
    meta_path = out / 'metadata.json'
    prev = json.loads(meta_path.read_text()) if meta_path.exists() else None
    attempt = len(prev['attempts']) if prev else 0

    dev = Device(args.serial, args.adb)
    ident = identity(dev)
    cpus = topology(dev)
    core, core_last, core_source = bench_core(dev, ident, cpus, args.core)
    hw_max = next(c['max_freq_khz'] for c in cpus if c['id'] == core)
    log.info('%s %s, Android %s, unit %s, bench core %s (%s), %d kHz', ident['ro.product.manufacturer'], ident['ro.product.model'],
             ident['ro.build.version.sdk'], ident['unit'], cpu_spec(core, core_last), core_source, hw_max)

    files = assets(work, models, cases)
    hashes = {k: sha256(v) for k, v in files.items()}
    git = ['git', '-C', str(HERE)]
    commit = subprocess.run(git + ['rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
    clean = not subprocess.run(git + ['status', '--porcelain', '--', '.'], capture_output=True, text=True).stdout.strip()
    if prev and (prev['asset_sha256'] != hashes or prev['rounds'] != args.rounds or prev['cool_wait_s'] != args.cool_wait):
        raise RuntimeError(f'{out} was started with other files or settings; use a new --out')
    rem = f'{REMOTE}/{out.name}'
    dev.shell(f'rm -rf {rem}; mkdir -p ' + ' '.join(sorted({f'{rem}/{pathlib.PurePosixPath(k).parent}' for k in files})))
    t0 = time.time()
    for k, v in files.items():
        dev.push(v, f'{rem}/{k}')
    remote = {}
    for line in dev.shell(f'cd {rem} && find . -type f | sort | xargs sha256sum', timeout=900).splitlines():
        digest, path = line.split()
        remote[path[2:]] = digest
    bad = [k for k, v in hashes.items() if remote.get(k) != v]
    if bad:
        raise RuntimeError(f'files differ on the device: {bad[:5]}')
    dev.shell(f'chmod 755 {rem}/stage/*/*-runner {rem}/stage/*/llama-bench 2>/dev/null; true')
    log.info('pushed and verified %d files in %.0f s', len(files), time.time() - t0)

    meta = prev or {'plan': args.plan, 'models': ids, 'rounds': args.rounds, 'warmups': 2, 'pause_s': args.pause,
                    'cool_wait_s': args.cool_wait, 'cool_min_cap': COOL_MIN_CAP, 'asset_sha256': hashes,
                    'build_info': json.loads((work / 'build-info.json').read_text()), 'harness_commit': commit, 'attempts': []}
    meta['attempts'].append({'attempt': attempt, 'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'identity': ident,
                             'cpus': cpus, 'core': core, 'core_last': core_last, 'core_source': core_source, 'core_hw_max_khz': hw_max,
                             'harness_commit': commit, 'harness_clean': clean, 'groups': [g['key'] for g in todo]})
    meta_path.write_text(json.dumps(meta, indent=1) + '\n')

    lost = False
    for g in todo:
        if lost:
            break
        for mid in g['order']:
            m = registry[mid]
            waited, status, f0, capped = cool_down(dev, core, hw_max, args.cool_wait)
            raw = out / 'raw' / (f'{mid}-{g["case"]}-{g["mode"]}' + (f'.a{attempt}' if attempt else '') + '.txt')
            items, rc, transport, err, host_s = run_process(dev, rem, m, g['case'], g['mode'], cpu_spec(core, core_last), args.rounds, args.cool_wait, raw)
            f1 = dev.freq(core)
            rows = [x for x in items if x.get('kind') == 'run' and not x.get('warmup')]
            load = next((x for x in items if x.get('kind') == 'load'), None)
            reasons = sorted({r for row in rows for r in validate(row, g['case'], g['mode'])})
            if rc or transport or len(rows) != args.rounds:
                reasons.append('process_failed_or_incomplete')
            if [row.get('run') for row in rows] != list(range(2, 2 + args.rounds)):
                reasons.append('run_indices')
            if len({row.get('text_hex') for row in rows}) > 1:
                reasons.append('outputs_differ_between_runs')
            results.append({'attempt': attempt, 'group': g['key'], 'model': mid, 'case': g['case'], 'mode': g['mode'], 'order': g['order'],
                            'load': load, 'rows': rows, 'exit_code': rc, 'host_s': round(host_s, 1), 'cool_wait_s': waited,
                            'thermal_before': status, 'start_capped': capped, 'freq_khz': {'before': f0, 'after': f1},
                            'accepted': not reasons, 'reasons': reasons, 'transport_error': transport,
                            'retryable': retryable(transport, reasons), 'stderr_tail': err.strip().splitlines()[-3:] if reasons else [],
                            'raw': raw.name})
            results_path.write_text(json.dumps(results) + '\n')
            walls = sorted(r['wall_ms'] for r in rows)
            caps = [x['max_freq_khz'][1] for x in rows if x.get('max_freq_khz')]
            gate = [x.get('cool_wait_ms') or 0 for x in rows]
            log.info('%s %s %s %s wall~%s ms, waited %.0f s + %.0f s in calls (%d capped), lowest cap %s kHz', mid, g['case'], g['mode'],
                     'ok' if not reasons else f'REJECTED {reasons}', f'{walls[len(walls)//2]:.0f}' if walls else '-', waited,
                     sum(gate) / 1000, sum(bool(x.get('cool_capped')) for x in rows), min(caps) if caps else '-')
            if transport:
                log.warning('the connection to the phone failed: this attempt stops, the next one runs the open groups')
                lost = True
                break
            time.sleep(args.pause)
    dev.shell(f'rm -rf {rem}', timeout=300, check=False)
    accepted = sum(r['accepted'] for r in results if r['attempt'] == attempt)
    log.info('attempt %d done: %d of %d processes accepted', attempt, accepted, sum(r['attempt'] == attempt for r in results))


if __name__ == '__main__':
    main()
