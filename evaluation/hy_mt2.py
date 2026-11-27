"""Build and run the Hy-MT2 low-bit evaluation backends."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
RECEIPT = 'hy-mt2-build.json'


def server_env(engine):
    env = os.environ.copy()
    env['LD_LIBRARY_PATH'] = os.pathsep.join(filter(None, (str(engine.parent), env.get('LD_LIBRARY_PATH'))))
    return env


def engine_path(cache, model, profile='official'):
    return cache / 'hy-engines' / model / profile / 'build' / 'bin' / 'llama-server'


def build_runtime(model, spec, output, jobs, profile):
    from evaluate import digest, write_json

    pin = spec['protocol']['official_build' if profile == 'official' else 'build']
    patch = ROOT / 'hy_mt2_patches' / pin['patch'] if 'patch' in pin else None
    if patch and digest(patch) != pin['patch_sha256']:
        raise ValueError(f'Unexpected SHA256 for {patch}')
    source = output / 'source'
    source.mkdir(parents=True, exist_ok=True)
    if not (source / '.git').is_dir():
        if any(source.iterdir()):
            raise ValueError(f'Expected an empty source directory: {source}')
        subprocess.run(['git', 'init', str(source)], check=True)
    git = ['git', '-C', str(source), '-c', 'core.abbrev=7', '-c', 'color.ui=false']
    head = subprocess.run([*git, 'rev-parse', '--verify', 'HEAD'], capture_output=True, text=True)
    if head.returncode:
        subprocess.run([*git, 'fetch', '--depth=1', pin['source'], pin['revision']], check=True)
        subprocess.run([*git, 'checkout', '--detach', 'FETCH_HEAD'], check=True)
    if subprocess.check_output([*git, 'rev-parse', 'HEAD'], text=True).strip() != pin['revision']:
        raise ValueError(f'Source is at the wrong revision: {source}')

    changes = subprocess.check_output([*git, 'diff', 'HEAD'])
    if patch and not changes:
        subprocess.run([*git, 'apply', '--check', str(patch)], check=True)
        subprocess.run([*git, 'apply', '--whitespace=nowarn', str(patch)], check=True)
        changes = subprocess.check_output([*git, 'diff', 'HEAD'])
    expected_changes = patch.read_bytes() if patch else b''
    if changes != expected_changes or subprocess.check_output([*git, 'ls-files', '--others', '--exclude-standard']):
        raise ValueError(f'Source differs from the pinned evaluation build: {source}')

    build = output / 'build'
    device_options = ['-DGGML_CUDA=OFF'] if profile == 'official' else [
        '-DGGML_CUDA=ON', f"-DCMAKE_CUDA_ARCHITECTURES={pin['cuda_architectures']}"]
    subprocess.run(['cmake', '-S', str(source), '-B', str(build), '-DCMAKE_BUILD_TYPE=Release',
                    *device_options, *pin['cmake_options'], '-DLLAMA_BUILD_TESTS=OFF'], check=True)
    subprocess.run(['cmake', '--build', str(build), '--target', 'llama-server', '--parallel', str(jobs)], check=True)
    engine = build / 'bin' / 'llama-server'
    files = [engine, *sorted(engine.parent.glob('lib*.so'))]
    receipt = {'model': model, 'profile': profile, 'revision': pin['revision'], 'patch_sha256': pin.get('patch_sha256'),
               'sha256': {path.name: digest(path) for path in files}}
    write_json(engine.with_name(RECEIPT), receipt)
    print(engine)


def runtime_details(model, engine, protocol):
    from evaluate import digest, read_json

    profile = 'archive'
    pin = protocol['build']
    receipt_path = engine.with_name(RECEIPT)
    if receipt_path.is_file():
        receipt = read_json(receipt_path)
        profile = receipt.get('profile', 'archive')
        if profile not in ('official', 'archive'):
            raise ValueError('Unrecognized Hy-MT2 build profile')
        pin = protocol['official_build' if profile == 'official' else 'build']
        if (receipt['model'], receipt['revision'], receipt.get('patch_sha256')) != (model, pin['revision'], pin.get('patch_sha256')):
            raise ValueError('Hy-MT2 engine build receipt does not match the pinned runtime')
        expected = receipt['sha256']
        origin = 'rebuilt'
    else:
        expected = pin['archived_sha256']
        origin = 'archived'
    if 'llama-server' not in expected or engine.name != 'llama-server':
        raise ValueError('Use the llama-server path from the pinned evaluation build')
    for filename, checksum in expected.items():
        if digest(engine.with_name(filename)) != checksum:
            raise ValueError(f'Unexpected SHA256 for {engine.with_name(filename)} in the {origin} build')
    version = subprocess.check_output([str(engine), '--version'], stderr=subprocess.STDOUT, text=True, env=server_env(engine))
    reported = re.search(r'version:.*\(([a-f0-9]+)\)', version)
    if not reported or not pin['revision'].startswith(reported[1]):
        raise ValueError(f'Hy-MT2 engine has the wrong source revision: {version.strip()}')
    return {'revision': pin['revision'], 'patch_sha256': pin.get('patch_sha256'), 'profile': profile,
            'origin': origin, 'sha256': expected}


class HyMT2Translator:
    def __init__(self, protocol, port):
        from jinja2 import Environment, StrictUndefined

        self.protocol = protocol
        self.template = Environment(undefined=StrictUndefined).from_string(protocol['chat_template'])
        self.url = f'http://127.0.0.1:{port}'

    def request(self, endpoint, payload=None, timeout=900):
        data = json.dumps(payload, ensure_ascii=False).encode() if payload is not None else None
        req = Request(self.url + endpoint, data=data, headers={'Content-Type': 'application/json'})
        with urlopen(req, timeout=timeout) as response:
            return json.load(response)

    def translate(self, row, direction):
        prompt = self.protocol['prompt']
        generation = self.protocol['generation']
        text = prompt['template'].format(target_lang=prompt['target_names'][row['target_language']],
                                         source_text=row['source_text'])
        rendered = self.template.render(messages=[{'role': 'user', 'content': text}], add_generation_prompt=True)
        ids = self.request('/tokenize', {'content': rendered, 'add_special': False, 'parse_special': True})['tokens']
        if len(ids) + generation['n_predict'] > generation['context_per_slot']:
            raise ValueError(f'Hy-MT2 input exceeds the context budget at {direction}:{row["sentence_id"]}')
        seed_input = f'{generation["seed"]}:{direction}:{row["sentence_id"]}'.encode()
        seed = int.from_bytes(hashlib.sha256(seed_input).digest()[:4], 'big')
        keys = ('temperature', 'top_p', 'top_k', 'repeat_penalty', 'repeat_last_n', 'n_predict', 'samplers', 'cache_prompt')
        sampling = {key: generation[key] for key in keys}
        payload = dict(sampling, prompt=ids, seed=seed, stream=False, min_p=0., frequency_penalty=0., presence_penalty=0.)
        try:
            reply = self.request('/completion', payload)
        except HTTPError as error:
            details = error.read().decode(errors='replace')
            raise RuntimeError(f'Hy-MT2 completion failed at {direction}:{row["sentence_id"]} ({error.code}): {details}') from error
        hypothesis = reply.get('content')
        if not isinstance(hypothesis, str):
            raise ValueError(f'No Hy-MT2 translation returned for {direction}:{row["sentence_id"]}')
        return dict(row, hypothesis=hypothesis, source_tokens=len(ids), generated_tokens=reply.get('tokens_predicted'),
                    hit_max_new_tokens=bool(reply.get('stopped_limit') or reply.get('stop_type') == 'limit'), seed=seed)

    def generate(self, rows, benchmark, direction):
        with ThreadPoolExecutor(max_workers=self.protocol['generation']['slots_per_gpu']) as pool:
            wmt_chunk = self.protocol['build'].get('wmt24pp_chunk_size')
            if benchmark == 'wmt24pp' and wmt_chunk:
                return [result for offset in range(0, len(rows), wmt_chunk)
                        for result in pool.map(lambda row: self.translate(row, direction), rows[offset:offset + wmt_chunk])]
            return list(pool.map(lambda row: self.translate(row, direction), rows))


@contextmanager
def start_server(engine, model, protocol, log, device="cuda", cpu_threads=2):
    with socket.socket() as listener:
        listener.bind(('127.0.0.1', 0))
        port = listener.getsockname()[1]
    generation = protocol['generation']
    slots = generation['slots_per_gpu']
    command = [str(engine), '-m', str(model), '--host', '127.0.0.1', '--port', str(port),
               '-ngl', '99' if device == 'cuda' else '0', '-c', str(slots * generation['context_per_slot']),
               '-np', str(slots), '-b', '512', '-ub', '512', '-t', str(cpu_threads), '--threads-batch',
               str(cpu_threads), '--jinja', '--no-context-shift']
    translator = HyMT2Translator(protocol, port)
    with (log.open('ab') as stream,
          subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT, env=server_env(engine)) as process):
        try:
            deadline = time.monotonic() + 180
            while process.poll() is None and time.monotonic() < deadline:
                try:
                    healthy = translator.request('/health', timeout=2).get('status') == 'ok'
                except (URLError, TimeoutError):
                    healthy = False
                if healthy:
                    yield translator
                    return
                time.sleep(1)
            raise RuntimeError(f'Hy-MT2 llama-server did not start. See {log}')
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def main():
    from report_benchmarks import load_report

    models = {name: spec for name, spec in load_report()['models'].items() if 'build' in spec['protocol']}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build', required=True, choices=models, help='Build one pinned llama-server')
    parser.add_argument('--profile', choices=('official', 'archive'), default='official')
    parser.add_argument('--work-dir', type=Path, help='Defaults to ./eval-cache/hy-engines/MODEL/PROFILE')
    parser.add_argument('--cache', type=Path, default=Path('./eval-cache'))
    parser.add_argument('--jobs', type=int, default=8)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error('--jobs must be positive')
    output = args.work_dir or engine_path(args.cache, args.build, args.profile).parents[2]
    build_runtime(args.build, models[args.build], output.resolve(), args.jobs, args.profile)


if __name__ == '__main__':
    main()
