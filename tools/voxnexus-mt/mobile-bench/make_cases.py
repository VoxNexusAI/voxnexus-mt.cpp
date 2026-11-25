#!/usr/bin/env python3
# Selects the 6 benchmark inputs (short, medium, long x en->zh, zh->en) from the FLORES-200 devtest split.
#   long:   the whole article closest to 120 English words
#   medium: 2 consecutive sentences of another article, closest to 40 words
#   short:  1 sentence of a third article, closest to 10 words
# An article is a run of lines with the same URL in metadata_devtest.tsv; words are whitespace-separated English tokens;
# ties go to the lowest line. The Chinese side uses the same lines.
# usage: make_cases.py FLORES_TARBALL [--output cases/flores-6.json]
import argparse
import hashlib
import json
import logging
import pathlib
import tarfile

HERE = pathlib.Path(__file__).resolve().parent
BANDS = {'short': (10, 8, 12), 'medium': (40, 30, 50), 'long': (120, 90, 160)}  # target, lowest, highest
LANGS = {'en': 'eng_Latn', 'zh': 'zho_Hans'}

log = logging.getLogger('make_cases')


def read_tarball(path):
    files = {}
    with tarfile.open(path) as tar:
        members = {m.name.removeprefix('./'): m for m in tar.getmembers()}
        for name in ('metadata_devtest.tsv', 'devtest/eng_Latn.devtest', 'devtest/zho_Hans.devtest'):
            member = members.get(f'flores200_dataset/{name}')
            data = tar.extractfile(member) if member else None
            if data is None:
                raise SystemExit(f'{name} missing in {path}')
            files[name] = data.read().decode('utf-8').split('\n')
    meta = [line.split('\t') for line in files['metadata_devtest.tsv'] if line]
    if meta and meta[0][0] == 'URL':
        meta = meta[1:]
    eng = [line for line in files['devtest/eng_Latn.devtest'] if line]
    zho = [line for line in files['devtest/zho_Hans.devtest'] if line]
    if not len(meta) == len(eng) == len(zho):
        raise SystemExit('line counts of metadata and texts differ')
    return [m[0] for m in meta], eng, zho


def articles(urls):
    runs, start = [], 0
    for i in range(1, len(urls) + 1):
        if i == len(urls) or urls[i] != urls[start]:
            runs.append(list(range(start, i)))
            start = i
    if len({urls[r[0]] for r in runs}) != len(runs):
        raise SystemExit('an article URL occurs in more than one run of lines')
    return runs


def pick(candidates, words, band, used):
    target, lo, hi = BANDS[band]
    best = None
    for article, lines in candidates:
        if article in used:
            continue
        n = sum(words[i] for i in lines)
        key = (abs(n - target), lines[0])
        if best is None or key < best[0]:
            best = (key, article, lines, n)
    _, article, lines, n = best
    if not lo <= n <= hi:
        log.warning('%s: closest candidate has %d words, outside %d..%d', band, n, lo, hi)
    used.add(article)
    return article, lines, n


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('tarball', type=pathlib.Path)
    ap.add_argument('--output', type=pathlib.Path, default=HERE / 'cases' / 'flores-6.json')
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(message)s')

    pins = json.loads((HERE / 'pins.json').read_text())['flores200']
    digest = hashlib.sha256(args.tarball.read_bytes()).hexdigest()
    if digest != pins['sha256']:
        raise SystemExit(f'{args.tarball}: sha256 {digest}, expected {pins["sha256"]}')
    urls, eng, zho = read_tarball(args.tarball)
    words = [len(s.split()) for s in eng]
    runs = articles(urls)

    used = set()
    chosen = {}
    chosen['long'] = pick([(k, r) for k, r in enumerate(runs)], words, 'long', used)
    chosen['medium'] = pick([(k, r[j:j + 2]) for k, r in enumerate(runs) for j in range(len(r) - 1)], words, 'medium', used)
    chosen['short'] = pick([(k, [i]) for k, r in enumerate(runs) for i in r], words, 'short', used)

    cases = []
    for band in ('short', 'medium', 'long'):
        article, lines, n = chosen[band]
        text = {'en': ' '.join(eng[i] for i in lines), 'zh': ''.join(zho[i] for i in lines)}
        for src, tgt in (('en', 'zh'), ('zh', 'en')):
            cases.append({'id': f'{band}-{src}-{tgt}', 'band': band, 'source': src, 'target': tgt,
                          'flores_source': LANGS[src], 'flores_target': LANGS[tgt], 'text': text[src], 'reference': text[tgt],
                          'devtest_lines': [i + 1 for i in lines], 'url': urls[lines[0]], 'english_words': n})
        log.info('%s: devtest lines %s, %d words, %s', band, [i + 1 for i in lines], n, urls[lines[0]])

    out = {
        'dataset': 'FLORES-200 devtest',
        'license': 'CC BY-SA 4.0',
        'attribution': 'NLLB Team et al., No Language Left Behind: Scaling Human-Centered Machine Translation, 2022; '
                       'FLORES-200 data by Meta, https://github.com/facebookresearch/flores',
        'tarball_sha256': digest,
        'selection': 'long: whole article closest to 120 words; medium: 2 consecutive sentences of another article closest to 40 words; '
                     'short: 1 sentence of a third article closest to 10 words; ties to the lowest line',
        'cases': cases,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    log.info('wrote %s', args.output)


if __name__ == '__main__':
    main()
