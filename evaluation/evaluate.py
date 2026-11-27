#!/usr/bin/env python3
"""Download, translate, and score the published VoxNexus-MT-0.6B release."""

import argparse
from contextlib import ExitStack, nullcontext
import gc
import hashlib
import importlib.util
from itertools import permutations
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
from urllib.request import urlopen

from native import ENGINE, NativeTranslator, gguf_reader, legacy_layout, repack


LANGUAGES = sorted('''arb_Arab ben_Beng ces_Latn deu_Latn eng_Latn fra_Latn guj_Gujr
heb_Hebr hin_Deva ind_Latn ita_Latn jpn_Jpan khm_Khmr kor_Hang mar_Deva mya_Mymr
nld_Latn pes_Arab pol_Latn por_Latn rus_Cyrl spa_Latn tam_Taml tel_Telu tgl_Latn
tha_Thai tur_Latn ukr_Cyrl urd_Arab vie_Latn zho_Hans zho_Hant zsm_Latn'''.split())
WMT_TARGETS = dict(zip(
    ('bn_IN cs_CZ de_DE fr_FR gu_IN he_IL hi_IN id_ID it_IT ja_JP ko_KR mr_IN nl_NL fa_IR pl_PL pt_PT '
     'ru_RU es_MX ta_IN te_IN fil_PH th_TH tr_TR uk_UA ur_PK vi_VN zh_CN zh_TW').split(),
    ('ben_Beng ces_Latn deu_Latn fra_Latn guj_Gujr heb_Hebr hin_Deva ind_Latn ita_Latn jpn_Jpan kor_Hang '
     'mar_Deva nld_Latn pes_Arab pol_Latn por_Latn rus_Cyrl spa_Latn tam_Taml tel_Telu tgl_Latn tha_Thai '
     'tur_Latn ukr_Cyrl urd_Arab vie_Latn zho_Hans zho_Hant').split(), strict=True))
FLORES_URL = 'https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz'
FLORES_SHA = 'b8b0b76783024b85797e5cc75064eb83fc5288b41e9654dabc7be6ae944011f6'
WMT_REVISION = 'fd7405c06494bc66a57b25f55d217a72f96e60dc'
BF16_REPO = 'cybernexusai/VoxNexus-MT-0.6B'
BF16_REVISION = 'ef87e51470ed5e6cebf7def1ff665edac83dbab9'
GGUF_REPO = 'cybernexusai/VoxNexus-MT-0.6B-GGUF'
GGUF_REVISION = '9d18dba1b480e07c03661a55d801f630ba76b549'
GGUF_NAME = 'VoxNexus-MT-0.6B-Q4_0.gguf'
HF_FILES = ['config.json', 'generation_config.json', 'hf_textonly.py', 'tokenizer.json',
            'tokenizer_config.json', 'model.safetensors']
METRICS = ('spBLEU', 'chrF++', 'cometkiwi-wmt23-xxl', 'xcomet-xxl-ref', 'xcomet-xxl-qe', 'metricx24-ref')
METRIC_ASSETS = {
    'kiwi': ('Unbabel/wmt23-cometkiwi-da-xxl', '4543e9a92492643c3022ebfb008ea92cb0dd2485',
             ('hparams.yaml', 'checkpoints/model.ckpt')),
    'xcomet': ('Unbabel/XCOMET-XXL', '873bac1b1c461e410c4a6e379f6790d3d1c7c214',
               ('hparams.yaml', 'checkpoints/model.ckpt')),
    'xlmr': ('facebook/xlm-roberta-xxl', '03e0fb540c3c9afd4bdda0072e7cb82d2eafd060',
             ('config.json', 'tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json', 'sentencepiece.bpe.model')),
    'metricx': ('google/metricx-24-hybrid-xl-v2p6', 'f6e7f99a655582f28cb998dd3e6ca86b4217430d',
                ('config.json', 'pytorch_model.bin.index.json', 'pytorch_model-00001-of-00002.bin',
                 'pytorch_model-00002-of-00002.bin')),
    'mt5': ('google/mt5-xl', '63fc6450d80515b48e026b69ef2fbbd426433e84',
            ('config.json', 'spiece.model', 'tokenizer_config.json', 'special_tokens_map.json')),
}
METRICX_CODE = 'fc4978eb064670f7cc33e93ea4f52d38396b8ae6'


def digest(path):
    with path.open('rb') as stream:
        hash_value = hashlib.sha256()
        for block in iter(lambda: stream.read(8 << 20), b''):
            hash_value.update(block)
        return hash_value.hexdigest()


def write_json(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def read_rows(path):
    with path.open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def download_url(url, path, sha256, offline=False):
    if not path.exists():
        if offline:
            raise FileNotFoundError(f'Offline asset missing: {path}')
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f'Downloading {url}', flush=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as staging:
            tmp = Path(staging) / path.name
            with urlopen(url, timeout=120) as response, tmp.open('wb') as stream:
                for block in iter(lambda: response.read(8 << 20), b''):
                    stream.write(block)
            if digest(tmp) != sha256:
                raise ValueError(f'Unexpected SHA256 from {url}')
            tmp.replace(path)
    if digest(path) != sha256:
        raise ValueError(f'Unexpected SHA256 for {path}')
    return path


def hub_asset(args, repo, revision, files, local=None):
    if local:
        base = Path(local).resolve()
    else:
        from huggingface_hub import snapshot_download
        from huggingface_hub.errors import GatedRepoError

        try:
            base = Path(snapshot_download(repo, revision=revision, allow_patterns=list(files),
                                          cache_dir=args.cache / 'hub', local_files_only=args.offline))
        except GatedRepoError as error:
            raise RuntimeError(f'Accept the access terms at https://huggingface.co/{repo} and sign in with hf auth login.') from error
    for filename in files:
        if not (base / filename).is_file():
            raise FileNotFoundError(base / filename)
    return base


def directions(args):
    items = {}
    if args.benchmark in ('flores', 'both'):
        items.update({('flores', f'{a}__{b}'): (a, b) for a, b in permutations(LANGUAGES, 2)})
    if args.benchmark in ('wmt24pp', 'both'):
        items.update({('wmt24pp', f'en-{loc}'): ('eng_Latn', lang) for loc, lang in sorted(WMT_TARGETS.items())})
    if args.exclude_hant:
        items = {k: v for k, v in items.items() if 'zho_Hant' not in v}
    coverage = getattr(args, 'coverage', None)
    if coverage:
        from report_benchmarks import coverage_directions, load_report

        scopes = load_report()
        allowed = {bench: set(coverage_directions(scopes, coverage, bench)) for bench in ('flores', 'wmt24pp')}
        items = {key: pair for key, pair in items.items() if key[1] in allowed[key[0]]}
    if args.direction:
        unknown = set(args.direction) - {d for _, d in items}
        if unknown:
            raise ValueError(f'Directions outside selected benchmark or coverage: {sorted(unknown)}')
        items = {k: v for k, v in items.items() if k[1] in args.direction}
    return items


def prepare_data(args, selected):
    flores_languages = {lang for (bench, _), pair in selected.items() if bench == 'flores' for lang in pair}
    datasets, sources = {}, {}
    if flores_languages:
        archive = download_url(FLORES_URL, args.flores_archive or args.cache / 'flores200_dataset.tar.gz', FLORES_SHA, args.offline)
        with tarfile.open(archive, mode='r:gz') as tar:
            for member in tar:
                basename = Path(member.name).name
                lang = basename.removesuffix('.devtest')
                if basename.endswith('.devtest') and lang in flores_languages and member.isfile():
                    with tar.extractfile(member) as stream:
                        texts = [x.decode('utf-8').strip() for x in stream]
                    if lang in datasets or len(texts) != 1012 or not all(texts):
                        raise ValueError(f'Invalid FLORES alignment: {lang}')
                    datasets[lang] = texts
        if set(datasets) != flores_languages:
            raise ValueError('Missing FLORES languages in the official archive')
        sources['flores'] = {'url': FLORES_URL, 'sha256': FLORES_SHA}
    wmt = [d for bench, d in selected if bench == 'wmt24pp']
    if wmt:
        from huggingface_hub import hf_hub_download
        for direction in wmt:
            name = direction + '.jsonl'
            path = args.wmt_raw_dir / name if args.wmt_raw_dir else Path(hf_hub_download(
                'google/wmt24pp', name, repo_type='dataset', revision=WMT_REVISION,
                cache_dir=args.cache / 'hub', local_files_only=args.offline))
            raw = read_rows(path)
            if len(raw) != 998 or any(row['lp'] != direction for row in raw):
                raise ValueError(f'Unexpected official WMT24++ file: {name}')
            clean = [row for row in raw if not row['is_bad_source'] and row['domain'] != 'canary']
            if len(clean) != 960 or len({row['segment_id'] for row in clean}) != 960:
                raise ValueError(f'Unexpected WMT24++ row count for {name}')
            datasets[direction] = clean
            sources.setdefault('wmt24pp', {'repo': 'google/wmt24pp', 'revision': WMT_REVISION, 'files': {}})['files'][name] = digest(path)
    return datasets, sources


def input_rows(benchmark, direction, pair, datasets, limit):
    source, target = pair
    if benchmark == 'flores':
        rows = ((str(i), src, ref) for i, (src, ref) in enumerate(zip(datasets[source], datasets[target], strict=True)))
    else:
        rows = ((str(row['segment_id']), row['source'], row['target']) for row in datasets[direction])
    prepared = [{'sentence_id': i, 'source_language': source, 'target_language': target,
                 'source_text': src, 'reference_text': ref} for i, src, ref in rows]
    return prepared[:limit] if limit else prepared


def main_assets(args):
    if args.model == 'bf16':
        return hub_asset(args, BF16_REPO, BF16_REVISION, HF_FILES, args.model_path)
    return (args.model_path.resolve() if args.model_path else
            hub_asset(args, GGUF_REPO, GGUF_REVISION, [GGUF_NAME]) / GGUF_NAME)


def competitor_assets(args, spec, local=None):
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import GatedRepoError

    files = spec['files_sha256']
    patterns = list(files) + ['*.json', '*.jinja', '*.model', '*.tiktoken', 'tokenizer.jsonl', 'vocab.txt', 'merges.txt']
    repo = spec['repo']
    try:
        base = local.resolve() if local else Path(snapshot_download(
            repo, revision=spec['revision'], allow_patterns=patterns, cache_dir=args.cache / 'hub', local_files_only=args.offline))
    except GatedRepoError as error:
        raise RuntimeError(f'Accept the access terms at https://huggingface.co/{repo} and sign in with hf auth login.') from error
    for filename, expected in files.items():
        if digest(base / filename) != expected:
            raise ValueError(f'Unexpected SHA256 for {base / filename}')
    return base


def prediction_rows(path, inputs, limit):
    if path.suffix == '.jsonl':
        with path.open(encoding='utf-8') as stream:
            rows = [json.loads(line) for line in stream if line.strip()]
    else:
        data = read_json(path)
        rows = data.get('rows') if isinstance(data, dict) else data
    if not isinstance(rows, list):
        raise ValueError(f'Expected a list of prediction records in {path}')
    if limit is not None:
        rows = rows[:limit]
    if len(rows) != len(inputs):
        raise ValueError(f'{path}: expected {len(inputs)} predictions, got {len(rows)}')
    completed = []
    for expected, saved in zip(inputs, rows, strict=True):
        if not isinstance(saved, dict) or str(saved.get('sentence_id')) != expected['sentence_id']:
            raise ValueError(f'{path}: prediction ID mismatch at {expected["sentence_id"]}')
        if any(key in saved and saved[key] != value for key, value in expected.items() if key != 'sentence_id'):
            raise ValueError(f'{path}: input data mismatch at {expected["sentence_id"]}')
        hypothesis = saved.get('hypothesis')
        if not isinstance(hypothesis, str):
            raise ValueError(f'{path}: expected a hypothesis string at {expected["sentence_id"]}')
        completed.append(dict(expected, hypothesis=hypothesis))
    return completed


def prepare_gguf(args, source, source_hash):
    reader = gguf_reader(source)
    if not legacy_layout(reader):
        return source
    config = (args.tokenizer_config.resolve() if args.tokenizer_config else
              hub_asset(args, BF16_REPO, BF16_REVISION, ['tokenizer_config.json']) / 'tokenizer_config.json')
    native = args.cache / 'native-gguf' / f'{source_hash}-{digest(config)[:12]}' / GGUF_NAME
    if not native.is_file():
        native.parent.mkdir(parents=True, exist_ok=True)
        print(f'Preparing native GGUF layout for {source.name}', flush=True)
        repack(reader, config, native)
    return native


def setup_scorer_assets(args, metrics):
    result = {}
    roles = set()
    if 'spBLEU' in metrics:
        result['sacrebleu'] = str(download_url(
            'https://tinyurl.com/flores200sacrebleuspm',
            args.cache / 'sacrebleu/models/flores200sacrebleuspm',
            '14bb8dfb35c0ffdea7bc01e56cea38b9e3d5efcdcb9c251d6b40538e1aab555a', args.offline).parents[1])
    if 'cometkiwi-wmt23-xxl' in metrics:
        roles.update(('kiwi', 'xlmr'))
    if any(x.startswith('xcomet-') for x in metrics):
        roles.update(('xcomet', 'xlmr'))
    if 'metricx24-ref' in metrics:
        roles.update(('metricx', 'mt5'))
        result['metricx_code'] = str(download_url(
            f'https://raw.githubusercontent.com/google-research/metricx/{METRICX_CODE}/metricx24/models.py',
            args.cache / f'metricx-{METRICX_CODE}/models.py',
            '774bb38ff18d821543519f1df47ca2b3668a8468a4f447fef6e961b825602a86', args.offline))
    for role in sorted(roles):
        repo, rev, files = METRIC_ASSETS[role]
        result[role] = str(hub_asset(args, repo, rev, files, getattr(args, role + '_dir')))
    return result


def from_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class BF16Translator:
    def __init__(self, args, weight):
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, GenerationConfig
        self.torch = torch
        self.args = args
        torch.set_num_threads(args.cpu_threads)
        if args.device == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA selected but unavailable')
        if args.device == 'cuda':
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        from_file('voxnexus_textonly', weight / 'hf_textonly.py').register_t5gemma2_text_only()
        model, audit = AutoModelForSeq2SeqLM.from_pretrained(
            weight, dtype=torch.bfloat16, local_files_only=True, attn_implementation='sdpa', output_loading_info=True)
        if any(audit.get(k) for k in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs')):
            raise ValueError(f'Checkpoint failed strict load: {audit}')
        self.tokenizer = AutoTokenizer.from_pretrained(weight, local_files_only=True)
        if sum(p.numel() for p in model.parameters()) != 630_869_760:
            raise ValueError('Unexpected independent parameter count')
        self.model = model.eval().to(args.device)
        self.config = GenerationConfig(
            do_sample=False, num_beams=1, repetition_penalty=1.0,
            max_new_tokens=args.max_new_tokens, use_cache=True, bos_token_id=2,
            eos_token_id=1, pad_token_id=0, decoder_start_token_id=2)

    def generate(self, rows):
        t = self.torch
        tokenizer = self.tokenizer
        encoded = []
        for row in rows:
            tags = [tokenizer.convert_tokens_to_ids(f'<{role}={row[key]}>') for role, key in
                    (('src', 'source_language'), ('tgt', 'target_language'))]
            if any(x in (None, tokenizer.unk_token_id) for x in tags):
                raise ValueError(f'Unsupported language tags: {tags}')
            encoded.append([2, *tags, *tokenizer.encode(row['source_text'], add_special_tokens=False), 1])
        order = sorted(range(len(rows)), key=lambda i: (len(encoded[i]), i))
        results = [None] * len(rows)
        for offset in range(0, len(order), self.args.batch_size):
            indices = order[offset:offset + self.args.batch_size]
            width = max(len(encoded[i]) for i in indices)
            if width > self.model.config.encoder.text_config.max_position_embeddings:
                raise ValueError(f'Source length {width} exceeds encoder context')
            tokens = [encoded[i] + [0] * (width - len(encoded[i])) for i in indices]
            mask = [[1] * len(encoded[i]) + [0] * (width - len(encoded[i])) for i in indices]
            amp = (t.autocast('cuda', dtype=t.bfloat16) if self.args.device == 'cuda' else nullcontext())
            with t.inference_mode(), amp:
                output = self.model.generate(
                    input_ids=t.tensor(tokens, device=self.args.device),
                    attention_mask=t.tensor(mask, device=self.args.device), generation_config=self.config).tolist()
            for index, tokens in zip(indices, output, strict=True):
                content = tokens[1:]
                hit_cap = 1 not in content
                results[index] = dict(
                    rows[index], hypothesis=tokenizer.decode(tokens, skip_special_tokens=True),
                    source_tokens=len(encoded[index]), generated_tokens=len(content) if hit_cap else content.index(1) + 1,
                    hit_max_new_tokens=hit_cap)
        return results


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output / 'run.json'
    metrics = tuple(dict.fromkeys(args.metric or (METRICS[:2] if args.metrics == 'lexical' else METRICS)))
    if args.stage in ('all', 'download', 'generate'):
        selected = directions(args)
        data, sources = prepare_data(args, selected)
        competitor = getattr(args, 'competitor', None)
        hf_competitor = False
        hy_engine = getattr(args, 'competitor_engine', None)
        predictions = {}
        fingerprint_paths = {}
        engine = None
        if competitor:
            from report_benchmarks import load_report

            spec = load_report()['models'][competitor]
            protocol = spec['protocol']
            hf_competitor = protocol['backend'] == 'transformers' and args.predictions is None
            fingerprints = {}
            if hy_engine:
                from hy_mt2 import runtime_details

                hy_engine = hy_engine.resolve()
                runtime = runtime_details(competitor, hy_engine, spec['protocol'])
                filename, expected = next(iter(spec['files_sha256'].items()))
                if args.model_path:
                    model_path = args.model_path.resolve()
                    if digest(model_path) != expected:
                        raise ValueError(f'Unexpected SHA256 for {model_path}')
                else:
                    model_path = competitor_assets(args, spec) / filename
                fingerprints = {filename: expected}
                if runtime['profile'] == 'official':
                    if args.device != 'cpu':
                        raise ValueError('The pinned official Hy-MT2 builds run on CPU. Use --score-device cuda for scoring.')
                    from copy import deepcopy

                    protocol = deepcopy(protocol)
                    official = protocol['official_build']
                    if official.get('metadata_copy_sha256'):
                        from stq_gguf import compatible_gguf

                        model_path = compatible_gguf(model_path, args.cache, official)
                        fingerprints['compatibility_gguf'] = official['metadata_copy_sha256']
                    if official.get('explicit_repeat_window') and protocol['generation']['repeat_last_n'] == -1:
                        protocol['generation']['repeat_last_n'] = protocol['generation']['context_per_slot']
                    hy_threads = args.cpu_threads
                else:
                    if args.device != 'cuda':
                        raise ValueError('The archived Hy-MT2 builds require --device cuda')
                    hy_threads = 2
            elif hf_competitor or args.stage == 'download':
                model_path = competitor_assets(args, spec, args.model_path)
                fingerprints = spec['files_sha256']
            else:
                for b, d in selected:
                    path = args.predictions / f'{b}--{d}.json'
                    if not path.is_file():
                        path = path.with_suffix('.jsonl')
                    predictions[b, d] = path
                fingerprint_paths = {path.name: digest(path) for path in predictions.values()}
        elif args.model == 'gguf':
            original_model = main_assets(args)
            if not original_model.is_file():
                raise FileNotFoundError(original_model)
            original_hash = digest(original_model)
            model_path = prepare_gguf(args, original_model, original_hash)
            fingerprints = {original_model.name: original_hash}
            if model_path != original_model:
                fingerprints['native_gguf'] = digest(model_path)
        else:
            model_path = main_assets(args)
            fingerprints = {name: digest(model_path / name) for name in HF_FILES}
        if args.stage == 'download':
            assets = setup_scorer_assets(args, metrics)
            downloads = {'model': str(model_path), 'datasets': sources, 'scoring': assets}
            if competitor:
                downloads['competitor'] = {key: spec[key] for key in ('repo', 'revision', 'files_sha256')}
            write_json(args.output / 'downloads.json', downloads)
            print(f'Downloads ready. See {args.output / "downloads.json"}', flush=True)
            return
        generation = {'device': args.device, 'max_new_tokens': args.max_new_tokens, 'greedy': True}
        if competitor:
            model_source = {'repo': spec['repo'], 'revision': spec['revision'],
                            'imported_predictions': not (hy_engine or hf_competitor)}
            if hy_engine:
                generation = {'backend': spec['protocol']['backend'], 'runtime': runtime,
                              'settings': protocol['generation']}
                if runtime['profile'] == 'official':
                    generation.update(device=args.device, cpu_threads=hy_threads)
                else:
                    generation['runtime'] = {key: value for key, value in runtime.items() if key != 'profile'}
            elif hf_competitor:
                from hf_competitor import batch_sizes

                generation = {'backend': 'transformers', 'device': args.device, 'cpu_threads': args.cpu_threads,
                              'settings': protocol['generation']}
                if protocol['adapter'] != 'hy-mt3-chat':
                    generation.update(adapter=protocol['adapter'], batch_sizes=batch_sizes(protocol, args.batch_size))
            else:
                generation = {'backend': 'imported', 'sources_sha256': fingerprint_paths}
        elif args.model == 'gguf':
            engine = args.engine.resolve()
            if not engine.is_file():
                raise FileNotFoundError(f'{engine} is missing. Build voxnexus-mt-cli or set --engine.')
            version = subprocess.check_output([str(engine), '--version'], text=True).strip()
            generation.update(backend='voxnexus-mt.cpp', cli_version=version, cli_sha256=digest(engine),
                              model_layout='native', threads=args.cpu_threads, repetition_penalty=1.0,
                              max_input_tokens=args.max_input_tokens,
                              n_gpu_layers=-1 if args.device == 'cuda' else 0)
        else:
            generation.update(backend='transformers', batch_size=args.batch_size,
                              autocast='bf16' if args.device == 'cuda' else None, weights='bf16')
        if not competitor:
            model_source = {
                'repo': BF16_REPO if args.model == 'bf16' else GGUF_REPO,
                'revision': None if args.model_path else (BF16_REVISION if args.model == 'bf16' else GGUF_REVISION),
                'local_override': bool(args.model_path),
            }
        frozen = {'model': competitor or args.model, 'model_files_sha256': fingerprints, 'datasets': sources,
                  'directions': [{'benchmark': b, 'direction': d, 'source': pair[0], 'target': pair[1]}
                                 for (b, d), pair in selected.items()],
                  'limit': args.limit, 'generation': generation, 'model_source': model_source}
        if manifest_path.exists() and read_json(manifest_path) != frozen:
            raise ValueError('Output directory has a different evaluation contract; select a new --output')
        write_json(manifest_path, frozen)
        translator = None
        translations = args.output / 'translations'
        translations.mkdir(exist_ok=True)
        with ExitStack() as stack:
            for (benchmark, direction), pair in selected.items():
                path = translations / f'{benchmark}--{direction}.json'
                rows = input_rows(benchmark, direction, pair, data, args.limit)
                if path.exists():
                    old = read_json(path)
                    if len(old) != len(rows) or any(
                        any(r[k] != saved.get(k) for k in r)
                        or not isinstance(saved.get('hypothesis'), str)
                        for r, saved in zip(rows, old, strict=True)
                    ):
                        raise ValueError(f'Invalid existing translations: {path}')
                    continue
                if predictions:
                    translated = prediction_rows(predictions[benchmark, direction], rows, args.limit)
                elif hy_engine:
                    from hy_mt2 import start_server

                    if translator is None:
                        server = start_server(hy_engine, model_path, protocol, args.output / 'hy-mt2-server.log',
                                              args.device, hy_threads)
                        translator = stack.enter_context(server)
                    translated = translator.generate(rows, benchmark, direction)
                elif hf_competitor:
                    from hf_competitor import HFCompetitorTranslator

                    if translator is None:
                        translator = HFCompetitorTranslator(args, model_path, spec)
                    translated = translator.generate(rows, benchmark, direction)
                else:
                    if translator is None:
                        translator = NativeTranslator(args, model_path, engine) if engine else BF16Translator(args, model_path)
                    translated = translator.generate(rows)
                write_json(path, translated)
                action = 'Imported' if predictions else 'Generated'
                print(f'{action} {benchmark} {direction} ({len(rows)} samples)', flush=True)
        del translator
        gc.collect()
    if args.stage in ('all', 'score'):
        if not manifest_path.is_file():
            raise FileNotFoundError('Missing run.json. Run generation or import predictions first.')
        competitor = getattr(args, 'competitor', None)
        if competitor and read_json(manifest_path)['model'] != competitor:
            raise ValueError(f'The run in {args.output} does not belong to {competitor}')
        assets = setup_scorer_assets(args, metrics)
        request = {'assets': assets, 'metrics': metrics, 'device': args.score_device or args.device,
                   'cpu_threads': args.cpu_threads, 'batch_size': args.score_batch_size,
                   'metricx_batch_size': args.metricx_batch_size or args.score_batch_size,
                   'local_overrides': sorted(role for role in METRIC_ASSETS if getattr(args, role + '_dir'))}
        request_path = args.output / 'score-request.json'
        write_json(request_path, request)
        subprocess.run([args.score_python or sys.executable, str(Path(__file__).with_name('scoring.py')),
                        str(args.output), str(request_path)], check=True)


def main():
    from report_benchmarks import load_report

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmark', choices=('flores', 'wmt24pp', 'both'), default='both')
    report = load_report()
    models = parser.add_mutually_exclusive_group()
    models.add_argument('--model', choices=('bf16', 'gguf'), default='bf16')
    models.add_argument('--competitor', choices=report['models'], help='Evaluate a report baseline')
    parser.add_argument('--coverage', choices=report['coverages'], help='Use a matched direction set from the report')
    generation_source = parser.add_mutually_exclusive_group()
    generation_source.add_argument('--predictions', type=Path, help='Directory of aligned JSON predictions for --competitor')
    generation_source.add_argument('--competitor-engine', type=Path, help='Override the default pinned Hy-MT2 llama-server')
    parser.add_argument('--hy-runtime', choices=('official', 'archive'), default='official',
                        help='Choose the default Hy-MT2 build profile unless --competitor-engine is set')
    parser.add_argument('--stage', choices=('all', 'download', 'generate', 'score'), default='all')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--score-device', choices=('cpu', 'cuda'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cache', type=Path, default=Path('./eval-cache'))
    parser.add_argument('--metrics', choices=('all', 'lexical'), default='all')
    parser.add_argument('--metric', choices=METRICS, action='append', help='Select individual metrics; repeat as needed')
    parser.add_argument('--direction', action='append', help='e.g. eng_Latn__zho_Hans or en-zh_CN; repeat as needed')
    parser.add_argument('--exclude-hant', action='store_true', help='Skip directions involving Traditional Chinese')
    parser.add_argument('--limit', type=int, help='Evaluate the first N examples of each direction')
    parser.add_argument('--batch-size', type=int, help='Generation batch size (default: model-specific)')
    parser.add_argument('--score-batch-size', type=int, default=1)
    parser.add_argument('--metricx-batch-size', type=int, help='Override the scoring batch size for MetricX only')
    parser.add_argument('--max-new-tokens', type=int, default=512)
    parser.add_argument('--cpu-threads', type=int, default=4)
    parser.add_argument('--score-python', help='Python executable for the separate neural scoring environment')
    parser.add_argument('--offline', action='store_true')
    parser.add_argument('--model-path', type=Path, help='Local model snapshot directory or compatible GGUF file')
    parser.add_argument('--engine', type=Path, default=ENGINE, help='Path to the native voxnexus-mt-cli executable')
    parser.add_argument('--max-input-tokens', type=int, default=2048, help='Native CLI encoder capacity, including language tags')
    parser.add_argument('--tokenizer-config', type=Path, help='Local HF tokenizer_config.json for legacy GGUF conversion')
    parser.add_argument('--flores-archive', type=Path)
    parser.add_argument('--wmt-raw-dir', type=Path, help='Directory of original, unfiltered WMT24++ JSONL files')
    for role in METRIC_ASSETS:
        parser.add_argument('--' + role + '-dir', type=Path, help='Use a local scorer or tokenizer snapshot')
    args = parser.parse_args()
    if (args.predictions or args.competitor_engine) and not args.competitor:
        parser.error('--predictions and --competitor-engine require --competitor')
    if args.competitor:
        protocol = report['models'][args.competitor]['protocol']
        hf_competitor = protocol['backend'] == 'transformers' and args.predictions is None
        if ('official_build' in protocol and args.stage in ('all', 'generate')
                and not (args.predictions or args.competitor_engine)):
            from hy_mt2 import engine_path

            args.competitor_engine = engine_path(args.cache, args.competitor, args.hy_runtime)
            if not args.competitor_engine.is_file():
                parser.error(f'Missing {args.competitor_engine}. Run hy_mt2.py --build {args.competitor} '
                             f'--profile {args.hy_runtime} --cache {args.cache}')
        if args.competitor_engine:
            if 'build' not in protocol:
                parser.error('--competitor-engine supports the two low-bit Hy-MT2 models')
            if args.stage not in ('all', 'generate'):
                parser.error('--competitor-engine requires the all or generate stage')
        elif args.model_path and not hf_competitor:
            parser.error('--model-path for competitors requires Transformers generation or --competitor-engine')
        if args.stage in ('all', 'generate') and not (args.predictions or args.competitor_engine or hf_competitor):
            parser.error('Supply aligned translations with --predictions for this competitor')
        from report_benchmarks import coverage_directions

        model_coverage = report['models'][args.competitor]['coverage']
        args.coverage = args.coverage or model_coverage
        benchmarks = ('flores', 'wmt24pp') if args.benchmark == 'both' else (args.benchmark,)
        for benchmark in benchmarks:
            if not set(coverage_directions(report, args.coverage, benchmark)) <= set(coverage_directions(report, model_coverage, benchmark)):
                parser.error(f'{args.coverage} is outside {args.competitor} coverage ({model_coverage}) for {benchmark}')
    sizes = (args.batch_size, args.score_batch_size, args.metricx_batch_size, args.max_new_tokens, args.max_input_tokens, args.cpu_threads, args.limit)
    if any(value is not None and value < 1 for value in sizes):
        parser.error('Batch sizes, output limit, and thread count must be positive')
    if args.max_input_tokens <= 4:
        parser.error('--max-input-tokens must be greater than 4')
    if not args.competitor and args.batch_size is None:
        args.batch_size = 8
    requested_metrics = args.metric or (METRICS[:2] if args.metrics == 'lexical' else METRICS)
    if args.stage in ('all', 'score') and any(m not in METRICS[:2] for m in requested_metrics) and not args.score_python:
        parser.error('Neural scoring requires --score-python. Install requirements-score.txt in a separate environment.')
    args.output, args.cache = args.output.resolve(), args.cache.resolve()
    run(args)


if __name__ == '__main__':
    main()
