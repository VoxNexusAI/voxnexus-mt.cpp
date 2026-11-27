"""Metric worker for evaluate.py. Run it through the main entry point."""

from contextlib import nullcontext
import csv
import gc
from importlib.metadata import version
import math
import os
from pathlib import Path
from statistics import fmean
import sys

from evaluate import METRICS, METRIC_ASSETS, METRICX_CODE, digest, from_file, read_json, write_json


COMET_ROLES = {'cometkiwi-wmt23-xxl': 'kiwi', 'xcomet-xxl-ref': 'xcomet', 'xcomet-xxl-qe': 'xcomet'}


def lexical(rows, metrics):
    from sacrebleu.metrics import BLEU, CHRF

    hypotheses = [row['hypothesis'] for row in rows]
    references = [[row['reference_text'] for row in rows]]
    scores, signatures = {}, {}
    for name in metrics:
        measure = BLEU(tokenize='flores200') if name == 'spBLEU' else CHRF(word_order=2)
        scores[name] = measure.corpus_score(hypotheses, references).score
        signatures[name] = str(measure.get_signature())
    return scores, signatures


class NeuralScorer:
    def __init__(self, role, settings):
        import torch

        self.torch = torch
        self.device = torch.device(settings['device'])
        self.role = role
        setting = 'metricx_batch_size' if role == 'metricx' else 'batch_size'
        self.batch_size = settings[setting]
        assets = settings['assets']
        torch.set_num_threads(settings['cpu_threads'])
        torch.set_float32_matmul_precision('highest')
        if self.device.type == 'cuda':
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        if role == 'metricx':
            from transformers import AutoTokenizer
            module = from_file('voxnexus_metricx24', Path(assets['metricx_code']))
            self.tokenizer = AutoTokenizer.from_pretrained(assets['mt5'], local_files_only=True)
            self.model = module.MT5ForRegression.from_pretrained(assets[role], torch_dtype=torch.float32, local_files_only=True)
            self.model.config.use_cache = False

            def check_raw_score(_module, _inputs, logits):
                if not torch.isfinite(logits[:, 0, 250089]).all().item():
                    raise ValueError('Nonfinite MetricX prediction before clipping')

            self.model.lm_head.register_forward_hook(check_raw_score)
        else:
            from comet.models import str2model
            import yaml

            checkpoint = Path(assets[role]) / 'checkpoints/model.ckpt'
            hparams = yaml.safe_load((Path(assets[role]) / 'hparams.yaml').read_text())
            # COMET 2.2.7's public checkpoint loader uses softmax for these checkpoints.
            # Override the encoder path so only its config and tokenizer are downloaded.
            options = {'pretrained_model': assets['xlmr']}
            if hparams.get('layer_transformation') == 'sparsemax_patch':
                options['layer_transformation'] = 'softmax'
            self.model = str2model[hparams['class_identifier']].load_from_checkpoint(
                checkpoint, map_location='cpu', load_pretrained_weights=False, local_files_only=True,
                strict=False, **options)
        self.model = self.model.float().eval().to(self.device)

    def predict(self, rows, metric):
        from lightning_fabric.utilities.apply_func import move_data_to_device

        torch = self.torch
        result = [None] * len(rows)
        if self.role == 'metricx':
            texts = [f"source: {r['source_text']} candidate: {r['hypothesis']} reference: {r['reference_text']}" for r in rows]
            encoded = self.tokenizer(texts, max_length=1536, truncation=True, padding=False)
            # Match the released MetricX-24 input recipe and remove the tokenizer's final EOS.
            prepared = [{'input_ids': ids[:-1], 'attention_mask': mask[:-1]} for ids, mask in
                        zip(encoded['input_ids'], encoded['attention_mask'], strict=True)]
            order = sorted(range(len(rows)), key=lambda i: len(prepared[i]['input_ids']))
        else:
            prepared = [{'src': r['source_text'], 'mt': r['hypothesis']} for r in rows]
            if metric == 'xcomet-xxl-ref':
                for item, row in zip(prepared, rows, strict=True):
                    item['ref'] = row['reference_text']
            order = sorted(range(len(rows)), key=lambda i: len(rows[i]['source_text']) + len(rows[i]['hypothesis']))
        offset, batch_size = 0, self.batch_size
        while offset < len(order):
            batch_ids = order[offset:offset + batch_size]
            samples = [prepared[i] for i in batch_ids]
            amp = torch.autocast('cuda', dtype=torch.float16) if self.device.type == 'cuda' else nullcontext()
            try:
                with torch.inference_mode(), amp:
                    if self.role == 'metricx':
                        batch = self.tokenizer.pad(samples, padding=True, return_tensors='pt').to(self.device)
                        raw = self.model(**batch, use_cache=False).predictions
                    else:
                        batch = move_data_to_device(self.model.prepare_for_inference(samples), self.device)
                        raw = self.model.predict_step(batch, offset // batch_size).scores
                    scores = raw.float().cpu().tolist()
                del raw, batch
            except torch.cuda.OutOfMemoryError:
                if batch_size == 1:
                    raise
                batch_size = max(1, batch_size // 2)
                gc.collect()
                torch.cuda.empty_cache()
                continue
            for index, score in zip(batch_ids, scores, strict=True):
                if not math.isfinite(score) or (self.role == 'metricx' and not 0 <= score <= 25):
                    raise ValueError(f'Invalid score for {metric}: {score}')
                result[index] = score
            offset += len(batch_ids)
        return result


def summary(rows, metrics):
    panels = {}
    for bench in ('flores', 'wmt24pp'):
        full = [r for r in rows if r['benchmark'] == bench]
        if not full:
            continue
        core = [r for r in full if 'zho_Hant' not in (r['source'], r['target'])]
        scopes = {'all': full, 'without_hant': core}
        if bench == 'flores':
            scopes.update(english_bidirectional=[r for r in core if 'eng_Latn' in (r['source'], r['target'])],
                          simplified_chinese_bidirectional=[r for r in core if 'zho_Hans' in (r['source'], r['target'])],
                          non_english=[r for r in core if 'eng_Latn' not in (r['source'], r['target'])])
        panels[bench] = {scope: {'directions': len(items), 'segments': sum(r['segments'] for r in items),
                         'direction_macro': {m: fmean(r[m] for r in items) for m in metrics}}
                         for scope, items in scopes.items() if items}
    return panels


def main(output, request):
    manifest = read_json(output / 'run.json')
    settings = read_json(request)
    metrics = tuple(settings['metrics'])
    assets = settings['assets']
    if 'sacrebleu' in assets:
        os.environ['SACREBLEU'] = assets['sacrebleu']
    score_dir = output / 'scores'
    score_dir.mkdir(exist_ok=True)
    keys = [(row, f"{row['benchmark']}--{row['direction']}") for row in manifest['directions']]
    inputs = {key: output / 'translations' / f'{key}.json' for _, key in keys}
    input_sha = {key: digest(path) for key, path in inputs.items()}
    lexical_metrics = [m for m in metrics if m in METRICS[:2]]
    neural_metrics = [m for m in metrics if m not in METRICS[:2]]
    roles = {m: COMET_ROLES.get(m, 'metricx') for m in neural_metrics}
    packages = ['sacrebleu'] if lexical_metrics else []
    if neural_metrics:
        packages += ['torch', 'transformers', 'unbabel-comet']
    software = {package: version(package) for package in packages}
    context = {'device': settings['device'], 'score_batch_size': settings['batch_size'],
               'neural_weight_dtype': 'float32',
               'autocast': 'float16' if settings['device'] == 'cuda' else None,
               'software': software, 'assets': {
                   role: {'repo': METRIC_ASSETS[role][0],
                          'revision': None if role in settings.get('local_overrides', []) else METRIC_ASSETS[role][1],
                          'path': assets[role]}
                   for role in assets if role in METRIC_ASSETS}}
    if 'metricx_code' in assets:
        context['metricx_code_revision'] = METRICX_CODE
    direction_scores = {key: dict(row, segments=len(read_json(inputs[key]))) for row, key in keys}
    signatures = {}
    if lexical_metrics:
        for _, key in keys:
            values, signatures = lexical(read_json(inputs[key]), lexical_metrics)
            direction_scores[key].update(values)
    for role in dict.fromkeys(roles.values()):
        scorer = None
        role_context = (dict(context, score_batch_size=settings['metricx_batch_size'])
                        if role == 'metricx' else context)
        for metric, scorer_role in roles.items():
            if scorer_role != role:
                continue
            for _, key in keys:
                path = score_dir / f'{key}--{metric}.json'
                identity = {'translation_sha256': input_sha[key], 'metric': metric, 'scoring': role_context}
                result = read_json(path) if path.exists() else None
                if result is None or result['identity'] != identity:
                    if scorer is None:
                        print(f'Loading {role} on {settings["device"]}', flush=True)
                        scorer = NeuralScorer(role, settings)
                    scores = scorer.predict(read_json(inputs[key]), metric)
                    result = {'identity': identity, 'segment_scores': scores}
                    write_json(path, result)
                    print(f'Scored {key} with {metric}', flush=True)
                scores = result['segment_scores']
                if len(scores) != direction_scores[key]['segments'] or not all(math.isfinite(x) for x in scores):
                    raise ValueError(f'Invalid saved scores in {path}')
                direction_scores[key][metric] = fmean(scores) * (1 if role == 'metricx' else 100)
        del scorer
        gc.collect()
        if settings['device'] == 'cuda':
            import torch
            torch.cuda.empty_cache()
    rows = list(direction_scores.values())
    if 'metricx24-ref' in metrics:
        context = dict(context, metricx_batch_size=settings['metricx_batch_size'])
    results = {'experiment': manifest, 'scoring': context, 'metrics': metrics, 'metric_signatures': signatures,
               'aggregation': 'direction macro; COMET-family values are multiplied by 100; MetricX is lower-is-better',
               'panels': summary(rows, metrics)}
    write_json(output / 'results.json', results)
    with (output / 'directions.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['benchmark', 'direction', 'source', 'target', 'segments', *metrics])
        writer.writeheader()
        writer.writerows(rows)
    print(f'Results written to {output / "results.json"}', flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]), Path(sys.argv[2]))
