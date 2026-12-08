"""Recompute and check the technical report's competitor quality panels."""

import argparse
import csv
import gzip
import json
import math
from itertools import permutations
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent


def load_report():
    return json.loads((ROOT / 'report-baselines.json').read_text(encoding='utf-8'))


def coverage_directions(report, coverage, benchmark, panel=None):
    group = report['coverages'][coverage]
    if benchmark == 'wmt24pp':
        return group[benchmark]
    return [f'{source}__{target}' for source, target in permutations(group['languages'], 2)
            if panel is None or panel in (source, target)]


def load_direction_scores(path, metrics, model_labels):
    opener = gzip.open if path.suffix == '.gz' else open
    scores = {}
    with opener(path, 'rt', encoding='utf-8', newline='') as stream:
        reader = csv.DictReader(stream)
        fields = set(reader.fieldnames or [])
        required = {'benchmark', 'direction', *metrics}
        if not required <= fields or ('model' not in fields and len(model_labels) != 1):
            raise ValueError('Expected benchmark, direction and metric columns, plus model for multi-model input')
        only_model = next(iter(model_labels)) if len(model_labels) == 1 else None
        for row in reader:
            label = row.get('model', only_model)
            if label not in model_labels:
                continue
            key = (label, row['benchmark'], row['direction'])
            values = [float(row[m]) for m in metrics]
            if key in scores or not all(math.isfinite(v) for v in values):
                raise ValueError(f'Duplicate or invalid direction scores for {key}')
            scores[key] = values
    return scores


def macro(score_rows, label, benchmark, directions):
    keys = [(label, benchmark, direction) for direction in directions]
    missing = [key[-1] for key in keys if key not in score_rows]
    if missing:
        raise ValueError(f'{label} {benchmark}: missing {len(missing)} directions ({", ".join(missing[:5])})')
    return [mean(metric) for metric in zip(*(score_rows[key] for key in keys), strict=True)]


def summarize(report, scores, model_labels, archived):
    entries = report['published_panels'] + report['published_deltas']
    for entry in entries:
        label, coverage, panel = (entry[key] for key in ('model', 'coverage', 'panel'))
        if label not in model_labels:
            continue
        benchmark = 'wmt24pp' if panel == 'wmt24pp' else 'flores'
        subgroup = None if panel == benchmark else panel
        directions = coverage_directions(report, coverage, benchmark, subgroup)
        values = macro(scores, label, benchmark, directions)
        parent = entry.get('baseline')
        if parent:
            parent_scores = scores if parent in model_labels else archived
            values = [q - b for q, b in zip(values, macro(parent_scores, parent, benchmark, directions), strict=True)]
        rounded = [format(value, ('+' if parent else '') + ('.3f' if metric == 'metricx24-ref' else '.2f'))
                   for metric, value in zip(report['metrics'], values, strict=True)]
        yield {**entry, 'directions': len(directions), 'recomputed': dict(zip(report['metrics'], values, strict=True)),
               'matches_report': rounded == entry['scores']}


def compare_directions(path, reference, metrics, model):
    counts = {'flores': 1012, 'wmt24pp': 960}
    with path.open(encoding='utf-8', newline='') as stream:
        for row in csv.DictReader(stream):
            if int(row['segments']) != counts[row['benchmark']]:
                raise ValueError(f"Expected a complete direction in {row['benchmark']} {row['direction']}")
    observed = load_direction_scores(path, metrics, {model})
    archived = load_direction_scores(reference, metrics, {model})
    if not observed:
        raise ValueError(f'No direction scores found for {model}')
    for key, scores in observed.items():
        if key not in archived:
            raise ValueError(f'No archived direction score for {key}')
        model, benchmark, direction = key
        baseline = archived[key]
        yield {'model': model, 'benchmark': benchmark, 'direction': direction, 'segments': counts[benchmark],
               'metrics': {name: {'archived': a, 'rerun': b, 'difference': b - a}
                           for name, a, b in zip(metrics, baseline, scores, strict=True)}}


def main():
    report = load_report()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=report['models'], action='append', help='Check a model ID. Default: all 21.')
    reference = ROOT / 'competitor-direction-scores.csv.gz'
    parser.add_argument('--scores', type=Path, default=reference,
                        help='Direction score CSV with benchmark, direction, and all six metrics. Include model for multiple models.')
    parser.add_argument('--output', type=Path, help='Write aggregate rows as JSON')
    parser.add_argument('--list', action='store_true', help='List exact weight revisions and generation backends')
    parser.add_argument('--directions-only', action='store_true',
                        help='Compare complete directions in --scores to the archive, without aggregating report panels')
    args = parser.parse_args()
    selected = args.model or list(report['models'])
    if args.list:
        for name in selected:
            model = report['models'][name]
            print(f"{name}\t{model['coverage']}\t{model['protocol']['backend']}\t{model['repo']}@{model['revision']}")
        return
    model_labels = {report['models'][name]['label'] for name in selected}
    if args.directions_only:
        if len(model_labels) != 1 or args.scores == reference:
            parser.error('--directions-only requires one --model and the --scores directions.csv from a rerun')
        rows = list(compare_directions(args.scores, reference, report['metrics'], next(iter(model_labels))))
        for row in rows:
            print(f"{row['benchmark']} {row['direction']} ({row['segments']} segments)")
            for metric, values in row['metrics'].items():
                print(f"  {metric}: {values['archived']:.6f} -> {values['rerun']:.6f} ({values['difference']:+.6f})")
        if args.output:
            args.output.write_text(json.dumps(rows, indent=2) + '\n', encoding='utf-8')
        return
    scores = load_direction_scores(args.scores, report['metrics'], model_labels)
    parents = {entry['baseline'] for entry in report['published_deltas'] if entry['model'] in model_labels} - model_labels
    archived = load_direction_scores(reference, report['metrics'], parents) if parents else {}
    rows = list(summarize(report, scores, model_labels, archived))
    if args.output:
        args.output.write_text(json.dumps(rows, indent=2) + '\n', encoding='utf-8')
    differences = [row for row in rows if not row['matches_report']]
    for row in differences:
        suffix = f" minus {row['baseline']}" if 'baseline' in row else ''
        print(f"{row['model']}{suffix} Table {row['table']} {row['coverage']} {row['panel']} differs from the report",
              row['recomputed'], row['scores'])
    print(f"Checked {len(selected)} models, {len(rows)} panels and {len(rows) * len(report['metrics'])} metric cells "
          f"against the {report['report']} technical report. Panels with differences: {len(differences)}.")
    if differences:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
