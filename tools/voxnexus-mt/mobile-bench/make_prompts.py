#!/usr/bin/env python3
# Renders the prompt of every model and input (templates.json) with the model's own tokenizer at the pinned revision and
# writes prompts/<model>/<case>.json with the text, the token ids, the end-of-sequence ids and the repetition penalty of the
# model's generation_config.json. The runners check that the runtime tokenizer gives the same ids.
# usage: make_prompts.py WORK [--hf-mirror DIR] [--check]
import argparse
import importlib.util
import json
import logging
import pathlib
import sys
import tempfile

from transformers import AutoTokenizer

from prepare_models import hf_snapshot

HERE = pathlib.Path(__file__).resolve().parent
log = logging.getLogger('make_prompts')
# the pinned snapshots must not gain files (PLaMo's tokenizer is a Python module loaded from its snapshot)
sys.dont_write_bytecode = True


def load_tokenizer(path):
    plamo = path / 'tokenization_plamo.py'
    if plamo.exists():
        # PLaMo ships its tokenizer as code; the file is pinned by sha256 in hf-files.json
        spec = importlib.util.spec_from_file_location('tokenization_plamo_' + path.name.replace('-', '_').replace('.', '_'), plamo)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.Plamo3Tokenizer.from_pretrained(str(path), local_files_only=True)
    return AutoTokenizer.from_pretrained(str(path), local_files_only=True, trust_remote_code=False)


def eos_ids(path, tok, template):
    config = json.loads((path / 'config.json').read_text())
    gen = json.loads((path / 'generation_config.json').read_text()) if (path / 'generation_config.json').exists() else {}
    eos = gen.get('eos_token_id', config.get('eos_token_id', config.get('text_config', {}).get('eos_token_id', tok.eos_token_id)))
    if eos is None:
        raise SystemExit(f'{path}: no end-of-sequence token')
    eos = [eos] if isinstance(eos, int) else list(eos)
    if template.get('stop_on_tokenizer_eos') and tok.eos_token_id not in eos:
        eos.append(tok.eos_token_id)
    return eos, gen.get('repetition_penalty', 1.0)


def render(tok, template, case):
    names = template.get('names', {})
    src, tgt = names.get(case['source']), names.get(case['target'])
    if template['kind'] == 'raw':
        prompt = template['content'].format(src=src, tgt=tgt, text=case['text'])
        return {'prompt': prompt, 'input_ids': tok.encode(prompt, add_special_tokens=False), 'add_special': False}
    if template['kind'] == 'chat':
        messages = [{'role': 'user', 'content': template['content'].format(src=src, tgt=tgt, text=case['text'])}]
        kwargs = {'add_generation_prompt': True, **template.get('chat_kwargs', {})}
        if template.get('chat_kwargs_languages'):
            kwargs.update(source_lang=src, target_lang=tgt)
        prompt = tok.apply_chat_template(messages, tokenize=False, **kwargs)
        ids = tok.apply_chat_template(messages, tokenize=True, return_dict=False, **kwargs)
        return {'prompt': prompt, 'input_ids': [int(i) for i in ids], 'add_special': False}
    if template['kind'] == 'nllb':
        tok.src_lang = src
        ids = tok(case['text'])['input_ids']
        return {'source': src, 'target': tgt, 'input_ids': ids, 'input_tokens': tok.convert_ids_to_tokens(ids)}
    raise SystemExit(f'unknown template kind {template["kind"]}')


def generate(work, mirror, out_dir):
    cases = json.loads((HERE / 'cases' / 'flores-6.json').read_text())['cases']
    templates = json.loads((HERE / 'templates.json').read_text())['templates']
    models = json.loads((HERE / 'models.json').read_text())['models']
    lock = json.loads((HERE / 'hf-files.json').read_text())
    for m in models:
        template = templates[m['template']]
        rows = {}
        for c in cases:
            rows[c['id']] = {'id': c['id'], 'source': c['source'], 'target': c['target'], 'text': c['text'], 'template': m['template']}
        if template['kind'] != 'voxnexus':
            path = hf_snapshot(work, m['tokenizer'], lock, mirror, tokenizer_only=True)
            tok = load_tokenizer(path)
            eos, penalty = eos_ids(path, tok, template)
            for c in cases:
                row = rows[c['id']]
                row['tokenizer'] = f'{m["tokenizer"]}@{lock[m["tokenizer"]]["revision"]}'
                row.update(render(tok, template, c))
                if template['kind'] != 'nllb':
                    row['eos_token_ids'] = eos
                    row['repetition_penalty'] = penalty
                if m.get('use_input_ids'):
                    row['use_input_ids'] = True
                    row['use_input_ids_reason'] = m['use_input_ids']
        d = out_dir / m['id']
        d.mkdir(parents=True, exist_ok=True)
        for cid, row in rows.items():
            (d / f'{cid}.json').write_text(json.dumps(row, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
        log.info('%s: %d prompts', m['id'], len(rows))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('work', type=pathlib.Path)
    ap.add_argument('--hf-mirror', type=pathlib.Path)
    ap.add_argument('--check', action='store_true', help='regenerate in a temporary directory and compare with prompts/')
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    if not args.check:
        generate(args.work.resolve(), args.hf_mirror, HERE / 'prompts')
        return
    with tempfile.TemporaryDirectory() as tmp:
        generate(args.work.resolve(), args.hf_mirror, pathlib.Path(tmp))
        new = {p.relative_to(tmp): p.read_bytes() for p in pathlib.Path(tmp).rglob('*.json')}
        old = {p.relative_to(HERE / 'prompts'): p.read_bytes() for p in (HERE / 'prompts').rglob('*.json')}
        diff = sorted(str(k) for k in set(new) | set(old) if new.get(k) != old.get(k))
        if diff:
            raise SystemExit(f'prompts differ from prompts/: {diff}')
        log.info('prompts/ is reproduced byte for byte (%d files)', len(new))


if __name__ == '__main__':
    main()
