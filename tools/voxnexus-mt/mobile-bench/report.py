#!/usr/bin/env python3
# Summarizes bench.py sessions. Per cell (phone, model, input, mode) the median of the measured calls; per phone and model
# the geometric mean over the inputs of the ratio to our engine in the same session. Writes cells.csv, runs.csv, outputs.csv,
# sessions.csv, summary.md and data.json to OUT.
# usage: report.py WORK OUT SESSION_DIR...
import argparse
import csv
import json
import logging
import pathlib
import statistics

HERE = pathlib.Path(__file__).resolve().parent
log = logging.getLogger('report')


def gmean(xs):
    xs = [x for x in xs if x and x > 0]
    return statistics.geometric_mean(xs) if xs else None


def gen_rate(row):
    """generated tokens per second after the first token, the same definition for every runner"""
    n, wall, ttft = row.get('output_tokens') or 0, row['wall_ms'], row['ttft_ms']
    return 1000.0 * (n - 1) / (wall - ttft) if n > 1 and wall > ttft else None


def phone(meta):
    i = meta['identity']
    return f'{i["ro.product.model"]} ({i["ro.soc.model"]})'


def load_sessions(dirs):
    sessions = []
    for d in dirs:
        meta = json.loads((d / 'metadata.json').read_text())
        results = json.loads((d / 'results.json').read_text())
        sessions.append({'dir': d.name, 'meta': meta, 'results': results, 'phone': phone(meta)})
    return sessions


def cells(sessions):
    out = {}
    for s in sessions:
        for r in s['results']:
            key = (s['phone'], s['dir'], r['model'], r['case'], r['mode'])
            rows = r['rows']
            c = {'phone': s['phone'], 'session': s['dir'], 'plan': s['meta']['plan'], 'model': r['model'], 'case': r['case'],
                 'mode': r['mode'], 'accepted': r['accepted'], 'reasons': ' '.join(r['reasons']), 'n': len(rows),
                 'cpu_variant': ((r.get('load') or {}).get('cpu_backend_library') or (r.get('load') or {}).get('backend') or ''),
                 'cool_wait_s': r['cool_wait_s'], 'start_capped': r['start_capped'], 'thermal_max': max((max(x['thermal']) for x in rows), default=None),
                 'lowest_cap_khz': min((x['max_freq_khz'][1] for x in rows if x.get('max_freq_khz')), default=None),
                 'freq_drop': bool(r['freq_khz']['before'] and r['freq_khz']['after'] and r['freq_khz']['after'][0] < 0.9 * r['freq_khz']['before'][0])}
            if rows:
                c.update(wall_ms=statistics.median(x['wall_ms'] for x in rows), ttft_ms=statistics.median(x['ttft_ms'] for x in rows),
                         output_tokens=rows[0].get('output_tokens'), input_tokens=rows[0].get('input_tokens'),
                         text=bytes.fromhex(rows[0]['text_hex']).decode('utf-8', 'replace'))
                rates = [gen_rate(x) for x in rows]
                c['gen_tps'] = statistics.median(rates) if all(rates) else None
                c['decode_tps'] = statistics.median(x['decode_tps'] for x in rows) if all(x.get('decode_tps') for x in rows) else None
                if r['mode'] == 'memory':
                    c['pss_mib'] = statistics.median(x['memory']['pss_peak_kb'] for x in rows) / 1024
                    c['rss_mib'] = statistics.median(x['memory']['rss_peak_kb'] for x in rows) / 1024
                    c['swap_pss_mib'] = max(x['memory'].get('swap_pss_peak_kb') or 0 for x in rows) / 1024
            out[key] = c
    return out


def ratios(sessions, table, anchor, case_ids):
    pairs = []
    for s in sessions:
        for mid in s['meta']['models']:
            if mid == anchor:
                continue
            row = {'phone': s['phone'], 'session': s['dir'], 'plan': s['meta']['plan'], 'model': mid}
            for metric, mode, inverse in (('wall_ms', 'speed', False), ('ttft_ms', 'speed', False), ('gen_tps', 'speed', True), ('pss_mib', 'memory', False)):
                vals = []
                for cid in case_ids:
                    a = table.get((s['phone'], s['dir'], anchor, cid, mode))
                    b = table.get((s['phone'], s['dir'], mid, cid, mode))
                    if a and b and a['accepted'] and b['accepted'] and a.get(metric) and b.get(metric):
                        vals.append(a[metric] / b[metric] if inverse else b[metric] / a[metric])
                row[metric] = gmean(vals) if len(vals) == len(case_ids) else None
            pairs.append(row)
    return pairs


def anchor_check(sessions, table, anchor, case_ids):
    """pre-registered rerun rule: anchor wall (geomean over inputs) more than 10% off the median of its phone"""
    level = {}
    for s in sessions:
        vals = [table[(s['phone'], s['dir'], anchor, c, 'speed')]['wall_ms'] for c in case_ids
                if (s['phone'], s['dir'], anchor, c, 'speed') in table]
        level[s['dir']] = (s['phone'], gmean(vals))
    out = {}
    for d, (ph, v) in level.items():
        same = [x for p, x in level.values() if p == ph and x]
        med = statistics.median(same) if same else None
        out[d] = {'phone': ph, 'anchor_wall_gmean_ms': v, 'phone_median_ms': med, 'deviation': v / med - 1 if v and med else None,
                  'rerun': bool(v and med and abs(v / med - 1) > 0.10)}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('work', type=pathlib.Path)
    ap.add_argument('out', type=pathlib.Path)
    ap.add_argument('sessions', type=pathlib.Path, nargs='+')
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    args.out.mkdir(parents=True, exist_ok=True)

    registry = {m['id']: m for m in json.loads((HERE / 'models.json').read_text())['models']}
    anchor = json.loads((HERE / 'plans.json').read_text())['anchor']
    cases = json.loads((HERE / 'cases' / 'flores-6.json').read_text())['cases']
    case_ids = [c['id'] for c in cases]
    refs = {c['id']: c['reference'] for c in cases}
    report = json.loads((args.work / 'models' / 'models-report.json').read_text())
    sessions = load_sessions(args.sessions)
    table = cells(sessions)
    pairs = ratios(sessions, table, anchor, case_ids)
    check = anchor_check(sessions, table, anchor, case_ids)

    fields = ['phone', 'session', 'plan', 'model', 'case', 'mode', 'accepted', 'reasons', 'n', 'wall_ms', 'ttft_ms', 'gen_tps', 'decode_tps',
              'pss_mib', 'rss_mib', 'swap_pss_mib', 'input_tokens', 'output_tokens', 'cpu_variant', 'cool_wait_s', 'start_capped', 'thermal_max',
              'lowest_cap_khz', 'freq_drop']
    with open(args.out / 'cells.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore', lineterminator='\n')
        w.writeheader()
        w.writerows(table.values())
    with open(args.out / 'runs.csv', 'w', newline='') as f:
        w = None
        for s in sessions:
            for r in s['results']:
                for x in r['rows']:
                    mem = x.get('memory') or {}
                    row = {'phone': s['phone'], 'session': s['dir'], 'model': r['model'], 'case': r['case'], 'mode': r['mode'], 'run': x['run'],
                           'wall_ms': round(x['wall_ms'], 3), 'ttft_ms': round(x['ttft_ms'], 3), 'gen_tps': round(gen_rate(x) or 0, 3),
                           'decode_tps': round(x.get('decode_tps') or 0, 3), 'output_tokens': x.get('output_tokens'), 'thermal': x['thermal'],
                           'cpu': x['cpu_start'], 'max_freq_khz': x.get('max_freq_khz'), 'pss_peak_kb': mem.get('pss_peak_kb', ''),
                           'rss_peak_kb': mem.get('rss_peak_kb', '')}
                    if w is None:
                        w = csv.DictWriter(f, fieldnames=list(row), lineterminator='\n')
                        w.writeheader()
                    w.writerow(row)
    with open(args.out / 'outputs.csv', 'w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['phone', 'model', 'case', 'output', 'reference', 'length_ratio'])
        seen = set()
        for c in table.values():
            if c['mode'] == 'speed' and c.get('text') is not None and (c['phone'], c['model'], c['case']) not in seen:
                seen.add((c['phone'], c['model'], c['case']))
                w.writerow([c['phone'], c['model'], c['case'], c['text'], refs[c['case']], f'{len(c["text"])/len(refs[c["case"]]):.2f}'])
    with open(args.out / 'sessions.csv', 'w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['session', 'phone', 'plan', 'unit', 'core', 'processes', 'accepted', 'anchor_deviation', 'rerun'])
        for s in sessions:
            ck = check[s['dir']]
            w.writerow([s['dir'], s['phone'], s['meta']['plan'], s['meta']['identity']['unit'], s['meta']['core'], len(s['results']),
                        sum(r['accepted'] for r in s['results']), f'{ck["deviation"]:+.3f}' if ck['deviation'] is not None else '', ck['rerun']])

    phones = sorted({s['phone'] for s in sessions})
    order = sorted({p['model'] for p in pairs}, key=lambda m: gmean([p['wall_ms'] for p in pairs if p['model'] == m]) or 1e9)
    lines = ['# Summary', '', f'{len(sessions)} sessions, {len(table)} cells, '
             f'{sum(not c["accepted"] for c in table.values())} failed cells.', '']
    for metric, title in (('wall_ms', 'Wall time per request, model / voxnexus-mt (> 1: slower than ours)'),
                          ('ttft_ms', 'Time to first token, model / voxnexus-mt'),
                          ('gen_tps', 'Generation rate, voxnexus-mt / model (> 1: ours faster)'),
                          ('pss_mib', 'Peak PSS, model / voxnexus-mt')):
        lines += [f'## {title}', '', '| model | ' + ' | '.join(phones) + ' | geomean |', '|---|' + '---:|' * (len(phones) + 1)]
        for m in order:
            vals = [next((p[metric] for p in pairs if p['model'] == m and p['phone'] == ph and p[metric]), None) for ph in phones]
            g = gmean(vals)
            tail = f'{g:.2f}' if g else '-'
            lines.append(f'| {registry[m]["name"]} | ' + ' | '.join(f'{v:.2f}' if v else '-' for v in vals) + f' | {tail} |')
        lines.append('')
    lines += ['## Model files', '', '| model | runtime | file MiB | output / embedding tensor type |', '|---|---|---:|---|']
    for mid, m in registry.items():
        rep = report.get(mid, {})
        head = ', '.join(f'{k}: {v}' for k, v in (rep.get('lm_head') or {}).items())
        lines.append(f'| {m["name"]} | {m["runtime"]} | {rep.get("bytes", 0)/2**20:.0f} | {head} |')
    (args.out / 'summary.md').write_text('\n'.join(lines) + '\n')
    (args.out / 'data.json').write_text(json.dumps({'pairs': pairs, 'anchor_check': check, 'phones': phones,
                                                    'cells': list(table.values())}, ensure_ascii=False) + '\n')
    log.info('wrote %s', args.out)


if __name__ == '__main__':
    main()
