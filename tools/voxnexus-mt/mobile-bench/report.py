#!/usr/bin/env python3
# Summarizes bench.py sessions. Per cell (phone, model, input, mode) the median of the measured calls; per phone and model
# the geometric mean over the inputs of the ratio to our engine in the same session. Writes cells.csv, runs.csv, outputs.csv,
# sessions.csv, summary.md and data.json to OUT.
# Retries: the cells of a group (input, mode) come from the last attempt that ran the group, except that a failure other
# than a connection failure is never replaced. Replaced cells stay in cells.csv with used = False.
# usage: report.py WORK OUT SESSION_DIR...    (SESSION_DIR = RUNS/PHONE/PLAN)
import argparse
import csv
import json
import logging
import pathlib
import statistics

from protocol import COOL_MIN_CAP, retryable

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
    i = meta['attempts'][0]['identity']
    return f'{i["ro.product.model"]} ({i["ro.soc.model"]})'


def load_sessions(dirs):
    sessions = []
    for d in dirs:
        meta = json.loads((d / 'metadata.json').read_text())
        results = json.loads((d / 'results.json').read_text())
        sessions.append({'dir': f'{d.parent.name}/{d.name}', 'meta': meta, 'results': results, 'phone': phone(meta)})
    return sessions


def used_records(results):
    """per (group, model): the first failure that is not a connection failure, else the record of the last attempt that ran
    the group, else the latest record"""
    last = {}
    by_key = {}
    for r in results:
        last[r['group']] = max(last.get(r['group'], 0), r['attempt'])
        by_key.setdefault((r['group'], r['model']), []).append(r)
    used = set()
    for (group, _), recs in by_key.items():
        final = [r for r in recs if not r['accepted'] and not retryable(r['transport_error'], r['reasons'])]
        latest = [r for r in recs if r['attempt'] == last[group]]
        used.add(id(final[0] if final else (latest or recs)[-1]))
    return used


def cap_share(rows, hw, end):
    caps = [x['max_freq_khz'][1 if end else 0] for x in rows if x.get('max_freq_khz')]
    return round(min(caps) / hw, 3) if caps and hw else None


def cells(sessions):
    """all cells (also the replaced ones) and the table of the used cells by (session, model, case, mode)"""
    out, table = [], {}
    for s in sessions:
        used = used_records(s['results'])
        for r in s['results']:
            rows = r['rows']
            att = s['meta']['attempts'][r['attempt']]
            hw = att['core_hw_max_khz']
            c = {'phone': s['phone'], 'session': s['dir'], 'plan': s['meta']['plan'], 'attempt': r['attempt'], 'unit': att['identity']['unit'],
                 'used': id(r) in used, 'model': r['model'], 'case': r['case'], 'mode': r['mode'], 'accepted': r['accepted'],
                 'reasons': ' '.join(r['reasons']), 'exit_code': r['exit_code'], 'transport_error': r['transport_error'],
                 'error': ' / '.join(r.get('stderr_tail') or [])[:300], 'n': len(rows),
                 'cpu_variant': ((r.get('load') or {}).get('cpu_backend_library') or (r.get('load') or {}).get('backend') or ''),
                 'cool_wait_s': r['cool_wait_s'], 'start_capped': r['start_capped'],
                 'gate_wait_s': round(sum(x.get('cool_wait_ms') or 0 for x in rows) / 1000, 1),
                 'calls_capped_at_start': sum(bool(x.get('cool_capped')) for x in rows),
                 'calls_capped_at_end': sum(bool(x.get('max_freq_khz')) and x['max_freq_khz'][1] < COOL_MIN_CAP * hw for x in rows),
                 'thermal_max': max((max(x['thermal']) for x in rows), default=None), 'core_max_khz': hw,
                 'lowest_cap_at_start': cap_share(rows, hw, False), 'lowest_cap_at_end': cap_share(rows, hw, True)}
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
            out.append(c)
            if c['used']:
                table[(s['dir'], r['model'], r['case'], r['mode'])] = c
    return out, table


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
                    a = table.get((s['dir'], anchor, cid, mode))
                    b = table.get((s['dir'], mid, cid, mode))
                    if a and b and a['accepted'] and b['accepted'] and a.get(metric) and b.get(metric):
                        vals.append(a[metric] / b[metric] if inverse else b[metric] / a[metric])
                row[metric] = gmean(vals) if len(vals) == len(case_ids) else None
            # conservative: our generation rate (all work per token) / the competitor's decoder step alone
            vals = []
            for cid in case_ids:
                a = table.get((s['dir'], anchor, cid, 'speed'))
                b = table.get((s['dir'], mid, cid, 'speed'))
                if a and b and a['accepted'] and b['accepted'] and a.get('gen_tps') and b.get('decode_tps'):
                    vals.append(a['gen_tps'] / b['decode_tps'])
            row['gen_vs_decoder_step'] = gmean(vals) if len(vals) == len(case_ids) else None
            pairs.append(row)
    return pairs


def anchor_check(sessions, table, anchor, case_ids):
    """pre-registered rerun rule: anchor wall (geomean over inputs) more than 10% off the median of its phone"""
    level = {}
    for s in sessions:
        vals = [table[(s['dir'], anchor, c, 'speed')]['wall_ms'] for c in case_ids
                if (s['dir'], anchor, c, 'speed') in table and table[(s['dir'], anchor, c, 'speed')]['accepted']]
        level[s['dir']] = (s['phone'], gmean(vals) if len(vals) == len(case_ids) else None)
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
    all_cells, table = cells(sessions)
    pairs = ratios(sessions, table, anchor, case_ids)
    check = anchor_check(sessions, table, anchor, case_ids)

    fields = ['phone', 'session', 'plan', 'attempt', 'unit', 'used', 'model', 'case', 'mode', 'accepted', 'reasons', 'exit_code',
              'transport_error', 'error', 'n',
              'wall_ms', 'ttft_ms', 'gen_tps', 'decode_tps', 'pss_mib', 'rss_mib', 'swap_pss_mib', 'input_tokens', 'output_tokens',
              'cpu_variant', 'cool_wait_s', 'start_capped', 'gate_wait_s', 'calls_capped_at_start', 'calls_capped_at_end', 'thermal_max',
              'core_max_khz', 'lowest_cap_at_start', 'lowest_cap_at_end']
    with open(args.out / 'cells.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore', lineterminator='\n')
        w.writeheader()
        w.writerows(all_cells)
    with open(args.out / 'runs.csv', 'w', newline='') as f:
        w = None
        for s in sessions:
            for r in s['results']:
                for x in r['rows']:
                    mem = x.get('memory') or {}
                    row = {'phone': s['phone'], 'session': s['dir'], 'attempt': r['attempt'], 'model': r['model'], 'case': r['case'],
                           'mode': r['mode'], 'run': x['run'], 'wall_ms': round(x['wall_ms'], 3), 'ttft_ms': round(x['ttft_ms'], 3),
                           'gen_tps': round(gen_rate(x) or 0, 3), 'decode_tps': round(x.get('decode_tps') or 0, 3),
                           'output_tokens': x.get('output_tokens'), 'thermal': x['thermal'], 'cpu': x['cpu_start'],
                           'cool_wait_ms': round(x.get('cool_wait_ms') or 0), 'cool_capped': x.get('cool_capped'),
                           'max_freq_khz': x.get('max_freq_khz'), 'pss_peak_kb': mem.get('pss_peak_kb', ''),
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
        w.writerow(['session', 'phone', 'plan', 'attempts', 'units', 'core', 'processes', 'used', 'used_accepted', 'anchor_deviation', 'rerun'])
        for s in sessions:
            ck = check[s['dir']]
            att = s['meta']['attempts']
            mine = [c for c in all_cells if c['session'] == s['dir']]
            w.writerow([s['dir'], s['phone'], s['meta']['plan'], len(att), ' '.join(sorted({a['identity']['unit'] for a in att})),
                        ' '.join(sorted({str(a['core']) if a.get('core_last', a['core']) == a['core'] else f"{a['core']}-{a['core_last']}" for a in att})), len(mine), sum(c['used'] for c in mine),
                        sum(c['used'] and c['accepted'] for c in mine), f'{ck["deviation"]:+.3f}' if ck['deviation'] is not None else '',
                        ck['rerun']])

    phones = sorted({s['phone'] for s in sessions})
    order = sorted({p['model'] for p in pairs}, key=lambda m: gmean([p['wall_ms'] for p in pairs if p['model'] == m]) or 1e9)
    lines = ['# Summary', '', f'{len(sessions)} sessions, {len(table)} cells, '
             f'{sum(not c["accepted"] for c in table.values())} failed cells, '
             f'{sum(not c["used"] for c in all_cells)} cells replaced after a connection failure.', '']
    for metric, title in (('wall_ms', 'Wall time per request, model / voxnexus-mt (> 1: slower than ours)'),
                          ('ttft_ms', 'Time to first token, model / voxnexus-mt'),
                          ('gen_tps', 'Generation rate, voxnexus-mt / model (> 1: ours faster)'),
                          ('gen_vs_decoder_step', 'Generation rate, conservative: voxnexus-mt / the decoder step of the model alone'),
                          ('pss_mib', 'Peak PSS, model / voxnexus-mt')):
        if not order:  # our engine alone: no ratios
            break
        lines += [f'## {title}', '', '| model | ' + ' | '.join(phones) + ' | geomean |', '|---|' + '---:|' * (len(phones) + 1)]
        for m in order:
            vals = [next((p[metric] for p in pairs if p['model'] == m and p['phone'] == ph and p[metric]), None) for ph in phones]
            g = gmean(vals)
            tail = f'{g:.2f}' if g else '-'
            lines.append(f'| {registry[m]["name"]} | ' + ' | '.join(f'{v:.2f}' if v else '-' for v in vals) + f' | {tail} |')
        lines.append('')

    def absolute(m, ph, metric, mode, per_session):
        """per session the median (or the largest value) over the inputs, then the median over the sessions"""
        vals = []
        for s in sessions:
            if s['phone'] != ph:
                continue
            cs = [table[(s['dir'], m, cid, mode)] for cid in case_ids if (s['dir'], m, cid, mode) in table]
            xs = [c[metric] for c in cs if c['accepted'] and c.get(metric)]
            if xs and len(xs) == len(case_ids):
                vals.append(per_session(xs))
        return statistics.median(vals) if vals else None

    for metric, mode, per_session, title, fmt in (
            ('gen_tps', 'speed', statistics.median, 'Generation rate (tokens/s), median over the inputs', '{:.1f}'),
            ('pss_mib', 'memory', max, 'Peak PSS (MiB), largest over the inputs', '{:.0f}')):
        lines += [f'## {title}', '', '| model | ' + ' | '.join(phones) + ' |', '|---|' + '---:|' * len(phones)]
        for m in [anchor] + order:
            vals = [absolute(m, ph, metric, mode, per_session) for ph in phones]
            lines.append(f'| {registry[m]["name"]} | ' + ' | '.join(fmt.format(v) if v else '-' for v in vals) + ' |')
        lines.append('')
    lines += ['## Output length relative to the FLORES reference (characters)', '',
              'Wall time grows with the length of the output. A model that leaves out sentences finishes sooner; '
              'generation rate and time to first token do not depend on it.', '',
              '| model | median | lowest | inputs below 0.7 |', '|---|---:|---:|---:|']
    for m in [anchor] + order:
        per_case = {}
        for c in table.values():
            if c['model'] == m and c['mode'] == 'speed' and c.get('text') is not None:
                per_case.setdefault(c['case'], []).append(len(c['text']) / len(refs[c['case']]))
        ratio = {cid: statistics.median(v) for cid, v in per_case.items()}
        if ratio:
            lines.append(f'| {registry[m]["name"]} | {statistics.median(ratio.values()):.2f} | {min(ratio.values()):.2f} | '
                         f'{sum(v < 0.7 for v in ratio.values())} of {len(ratio)} |')
    lines.append('')
    lines += [f'## Measured speed calls that ended with the frequency cap below {COOL_MIN_CAP:.0%} of the maximum', '',
              'Every call starts on a cool core; a long call can still heat it until the kernel lowers the cap.', '',
              '| model | ' + ' | '.join(phones) + ' |', '|---|' + '---:|' * len(phones)]
    for m in [anchor] + order:
        vals = []
        for ph in phones:
            cs = [c for c in table.values() if c['model'] == m and c['phone'] == ph and c['mode'] == 'speed']
            n = sum(c['n'] for c in cs)
            vals.append(f'{sum(c["calls_capped_at_end"] for c in cs) / n:.0%}' if n else '-')
        lines.append(f'| {registry[m]["name"]} | ' + ' | '.join(vals) + ' |')
    lines.append('')
    lines += ['## Model files', '', '| model | runtime | file MiB | output / embedding tensor type |', '|---|---|---:|---|']
    measured = {c['model'] for c in table.values()}
    for mid, m in registry.items():
        if mid not in measured:
            continue
        rep = report.get(mid, {})
        head = ', '.join(f'{k}: {v}' for k, v in (rep.get('lm_head') or {}).items())
        lines.append(f'| {m["name"]} | {m["runtime"]} | {rep.get("bytes", 0)/2**20:.0f} | {head} |')
    (args.out / 'summary.md').write_text('\n'.join(lines) + '\n')
    (args.out / 'data.json').write_text(json.dumps({'pairs': pairs, 'anchor_check': check, 'phones': phones,
                                                    'cells': all_cells}, ensure_ascii=False) + '\n')
    log.info('wrote %s', args.out)


if __name__ == '__main__':
    main()
