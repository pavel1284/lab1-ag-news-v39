"""Run each experiment in a fresh process. Official AG News only by default."""
import argparse
import csv
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from pydantic import ValidationError
from sklearn.metrics import confusion_matrix

from lab23.common import (LABELS, Measure, code_commit, code_hashes, dump_json, experiment,
                                           intervals, load_config, log_run, metrics, prepare, rows, sha256, stamp, write_csv)


def negative_configs(cfg, lab, out):
    cases = [('chunk_size', 0), ('validation_fraction', 1.0),
             ('alpha_candidates', [-1, 0.1]) if lab == 2 else ('kernel_size', 4)]
    lines = []
    for key, value in cases:
        bad = cfg.model_dump()
        bad[key] = value
        try:
            type(cfg).model_validate(bad)
        except ValidationError as error:
            lines.append(f'PASS BLOCKED {key}={value}\n{error}')
        else:
            raise AssertionError(f'Bad config was accepted: {key}')
    (out / 'config_negative_test.log').write_text('\n\n'.join(lines)+'\n', encoding='utf-8')


def worker(args):
    cfg = load_config(args.lab, args.config)
    out, work = args.out, args.work
    out.mkdir(parents=True, exist_ok=True)
    name, mode, kind = args.name, args.mode, args.kind
    is_final = kind in ('final', 'repeat')
    seeded = kind != 'unseeded'
    # Import libraries before the RSS baseline; training, validation and inference are measured.
    if args.lab == 2:
        from lab23 import ml
    else:
        from lab23 import dl
    extra = {'mode': mode, 'kind': kind, 'seeded': str(seeded), 'repeat_volume': args.volume}
    if args.alpha is not None:
        extra['alpha'] = args.alpha
    with experiment(args.lab, name, cfg, args.smoke, extra) as (logger, run_id):
        history, parity, model_hash, model_path, param_count = [], None, None, None, None
        with Measure() as measure:
            if args.lab == 2:
                model = ml.train(cfg, work, mode, args.alpha, epochs=1 if kind == 'probe' else None,
                                 repeat_volume=1)
                y_val, s_val = ml.predict(model, work / 'val.csv', mode, cfg.chunk_size)
                if is_final:
                    y, scores = ml.predict(model, cfg.data_dir / 'test.csv', mode, cfg.chunk_size)
                    model_path = out / 'ml_model.joblib'
                    ml.save_and_check(model, model_path, ['world news today', 'sport championship'])
                    model_hash = sha256(model_path)
            else:
                model, vocab, history = dl.train(cfg, work, mode, seeded=seeded,
                                                 epochs=1 if kind == 'probe' else None, repeat_volume=1)
                param_count = sum(p.numel() for p in model.parameters())
                y_val, s_val = dl.predict(model, dl.loader(cfg, work / 'val.csv', vocab, mode))
                if is_final:
                    source = dl.loader(cfg, cfg.data_dir / 'test.csv', vocab, mode)
                    y, scores = dl.predict(model, source)
                    model_path = out / 'dl_model.pt'
                    sample, _ = next(iter(source))
                    dl.save_and_check(model, vocab, cfg, model_path, sample)
                    model_hash = sha256(model_path)
        # Device parity is a separate diagnostic and excluded from CPU time/RSS comparison.
        if args.lab == 3 and is_final and kind == 'final':
            parity = dl.parity(model, source, scores)
        validation = metrics(y_val, s_val)
        result = {'name': name, 'mode': mode, 'kind': kind, 'run_id': run_id, 'alpha': args.alpha,
                  'seeded': seeded, 'volume': args.volume, 'memory': measure.result(), 'validation': validation,
                  'model_sha256': model_hash, 'parameters': param_count, 'parity': parity,
                  'epochs': len(history) if args.lab == 3 else (1 if kind == 'probe' else cfg.epochs)}
        if is_final:
            result['metrics'] = intervals(y, scores, cfg)
            result['confusion'] = confusion_matrix(y, scores.argmax(axis=1), labels=LABELS).tolist()
            np.savez_compressed(out / 'test_predictions.npz', y=y, scores=scores)
        np.savez_compressed(out / 'validation_predictions.npz', y=y_val, scores=s_val)
        if history:
            write_csv(out / 'history.csv', history)
            if logger is not None:
                for row in history:
                    logger.log_metrics({k: v for k, v in row.items() if k != 'epoch'}, step=row['epoch'])
        dump_json(out / 'result.json', result)
        stats = {f'val_{k}': v for k, v in validation.items()} | measure.result()
        for item in result.get('metrics', []):
            stats.update({item['metric']: item['value'], item['metric']+'_ci_low': item['ci_low'],
                          item['metric']+'_ci_high': item['ci_high']})
        if param_count is not None:
            stats['parameters'] = param_count
        artifacts = [out / 'result.json', work / 'split_manifest.json', args.config]
        if model_path:
            artifacts += [model_path, out / 'test_predictions.npz']
        if history:
            artifacts += [out / 'history.csv']
        log_run(logger, stats, artifacts)
    print(f'{name}: val macro-F1={validation["macro_f1"]:.4f}; {measure.seconds:.2f}s; run={run_id}', flush=True)


def launch(args, work, name, mode, kind, alpha=None, volume=1):
    out = work / name
    command = [sys.executable, '-m', 'lab23.run', '--worker', '--lab', str(args.lab), '--config',
               str(args.config), '--work', str(work), '--out', str(out), '--name', name, '--mode', mode,
               '--kind', kind, '--volume', str(volume)]
    if alpha is not None:
        command.extend(['--alpha', str(alpha)])
    if args.smoke:
        command.append('--smoke')
    env = os.environ.copy()
    env.update({'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4', 'OPENBLAS_NUM_THREADS': '1'})
    subprocess.run(command, check=True, env=env)
    return json.loads((out / 'result.json').read_text(encoding='utf-8'))


def score_delta(work, first, second, filename='test_predictions.npz'):
    with np.load(work / first / filename) as a, np.load(work / second / filename) as b:
        np.testing.assert_array_equal(a['y'], b['y'])
        diff = float(np.max(np.abs(a['scores']-b['scores'])))
        return {'max_abs_score_diff': diff, 'prediction_disagreement':
                float(np.mean(a['scores'].argmax(1) != b['scores'].argmax(1)))}


def smoke_fixture(lab, root):
    """Small synthetic corpus for software tests ONLY, never a submission result."""
    from lab23.common import MLSettings, DLSettings
    data = root / 'fixture'
    data.mkdir(parents=True, exist_ok=True)
    themes = ['world diplomacy election government', 'sports football team championship',
              'business market stocks economy', 'technology software computer science']
    entries = []
    for split, count in [('train', 36), ('test', 12)]:
        path = data / f'{split}.csv'
        with path.open('w', encoding='utf-8', newline='') as f:
            writer = csv.writer(f, lineterminator='\n')
            writer.writerow(['text', 'label'])
            for i in range(count):
                for y, theme in enumerate(themes):
                    writer.writerow([f'{theme} report news item {split} {i}', y])
        entries.append({'path': str(path), 'bytes': path.stat().st_size, 'sha256': sha256(path)})
    manifest = root / 'fixture_manifest.json'
    dump_json(manifest, {'files': entries})
    common = dict(data_dir=data, manifest=manifest, chunk_size=16, bootstrap_samples=20,
                  memory_tolerance_mib=64)
    cfg = (MLSettings(**common, features=512, epochs=2, alpha_candidates=[0.0001, 0.001]) if lab == 2
           else DLSettings(**common, vocab_size=128, max_length=16, embedding_dim=8, channels=8,
                           epochs=3, patience=1, threads=1))
    path = root / f'smoke_lab{lab}.json'
    dump_json(path, cfg.model_dump(mode='json'))
    return path


def baseline(cfg, work, out, smoke):
    counts = np.bincount([y for _, y in rows(work / 'train.csv')], minlength=4)
    y = np.array([label for _, label in rows(cfg.data_dir / 'test.csv')])
    scores = np.tile(counts/counts.sum(), (len(y), 1))
    with experiment(2, 'majority_baseline', cfg, smoke, {'kind': 'baseline'}) as (logger, run_id):
        values = intervals(y, scores, cfg)
        result = {'name': 'majority_baseline', 'mode': 'baseline', 'run_id': run_id, 'metrics': values}
        dump_json(out / 'baseline.json', result)
        stats = {k: v for m in values for k, v in [(m['metric'], m['value']),
                 (m['metric']+'_ci_low', m['ci_low']), (m['metric']+'_ci_high', m['ci_high'])]}
        log_run(logger, stats, [out / 'baseline.json'])
    return result


def orchestrate(args):
    from lab23.report import assemble
    root = Path('.cache/labs23_smoke' if args.smoke else '.cache/labs23') / f'lab{args.lab}'
    root.mkdir(parents=True, exist_ok=True)
    if args.smoke:
        args.config = smoke_fixture(args.lab, root)
    cfg = load_config(args.lab, args.config)
    if not args.smoke:
        pass
    out = (root / 'reports' if args.smoke else Path(f'reports/LAB{args.lab}'))
    out.mkdir(parents=True, exist_ok=True)
    if args.lab == 3 and not args.smoke and not Path('reports/LAB2/ml_metrics.csv').is_file():
        raise SystemExit('Run LAB2 first: reports/LAB2/ml_metrics.csv is required for comparison.')
    work = root / 'work'
    split = prepare(cfg, work, args.smoke)
    if args.lab == 3 and not args.smoke:
        ml_split = json.loads(Path('reports/LAB2/split_manifest.json').read_text(encoding='utf-8'))
        if json.loads(json.dumps(split)) != ml_split:
            raise ValueError('LAB2 and LAB3 must use identical train/val/test data and split settings')
    dump_json(out / 'split_manifest.json', split)
    negative_configs(cfg, args.lab, out)
    provenance = {'date': stamp(), 'author': args.author, 'code_commit': code_commit(), 'code_sha256': code_hashes(),
                  'config_sha256': sha256(args.config), 'python': sys.version, 'platform': platform.platform(),
                  'smoke': args.smoke}
    from importlib.metadata import version, PackageNotFoundError
    for package in ('numpy', 'scikit-learn', 'pydantic', 'psutil', 'torch', 'mlflow'):
        try:
            provenance[package] = version(package)
        except PackageNotFoundError:
            provenance[package] = 'not installed'
    dump_json(out / 'run_environment.json', provenance)
    dump_json(out / 'experiment_protocol.json', {'test_not_for_tuning': True, 'mode_comparison': 'same_batches',
              'metric_tolerance': cfg.metric_tolerance, 'seed': cfg.seed, 'declared_at': stamp(),
              'bootstrap_samples': cfg.bootstrap_samples})
    results, tuning, alpha = [], [], None
    if args.lab == 2:
        from lab23 import ml
        try:
            ml.fit_idf(ml.vectorizer(cfg), work / 'val.csv', work / 'train.csv', cfg.chunk_size)
        except ValueError as exc:
            (out / 'leakage_test.log').write_text(f'PASS BLOCKED: {exc}\n', encoding='utf-8')
        else:
            raise AssertionError('Leakage negative control did not work')
        for i, candidate in enumerate(cfg.alpha_candidates):
            tuning.append(launch(args, work, f'tune_{i}', 'full', 'tune', candidate))
        alpha = max(tuning, key=lambda x: x['validation']['macro_f1'])['alpha']
        write_csv(out / 'tuning.csv', [{'alpha': x['alpha'], 'val_macro_f1': x['validation']['macro_f1'],
                                       'run_id': x['run_id'], 'selected': x['alpha'] == alpha} for x in tuning])
    results.append(launch(args, work, 'full', 'full', 'final', alpha))
    results.append(launch(args, work, 'chunks', 'chunks', 'final', alpha))
    repeat = launch(args, work, 'repeat_chunks', 'chunks', 'repeat', alpha)
    comparisons = {'full_vs_chunks': score_delta(work, 'full', 'chunks'),
                   'repeat_chunks': score_delta(work, 'chunks', 'repeat_chunks')}
    for label, other in [('full_vs_chunks', results[0]), ('repeat_chunks', repeat)]:
        reference = {x['metric']: x['value'] for x in results[1]['metrics']}
        diffs = {x['metric']: abs(x['value']-reference[x['metric']]) for x in other['metrics']}
        comparisons[label]['max_metric_diff'] = max(diffs.values())
        comparisons[label]['status'] = 'PASS' if max(diffs.values()) <= cfg.metric_tolerance else 'DIFFERENT'
    comparisons['repeat_chunks']['run_id'] = repeat['run_id']
    if args.lab == 3:
        u1 = launch(args, work, 'unseeded_1', 'chunks', 'unseeded')
        u2 = launch(args, work, 'unseeded_2', 'chunks', 'unseeded')
        negative = score_delta(work, 'unseeded_1', 'unseeded_2', 'validation_predictions.npz')
        negative.update({'val_macro_f1_delta': abs(u1['validation']['macro_f1']-u2['validation']['macro_f1']),
                         'run_ids': [u1['run_id'], u2['run_id']],
                         'status': 'PASS' if negative['max_abs_score_diff'] > 0 else 'FAIL'})
        dump_json(out / 'seed_negative.json', negative)
    doubled = work / 'double_volume'
    doubled.mkdir(exist_ok=True)
    with (doubled / 'train.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['text', 'label'])
        for _ in range(2):
            writer.writerows(rows(work / 'train.csv'))
    shutil.copy2(work / 'val.csv', doubled / 'val.csv')
    dump_json(doubled / 'split_manifest.json', {'source': split, 'repeat_volume': 2,
              'derived_train_sha256': sha256(doubled / 'train.csv')})
    probes = [launch(args, work, 'memory_1x', 'chunks', 'probe', alpha, 1),
              launch(args, doubled, 'memory_2x', 'chunks', 'probe', alpha, 2)]
    probe_rows = [{'volume_multiplier': p['volume'], 'logical_train_rows':
                   sum(split['split_counts']['train'].values())*p['volume'], 'run_id': p['run_id'], **p['memory']}
                  for p in probes]
    write_csv(out / 'memory_scaling.csv', probe_rows)
    growth = probe_rows[1]['delta_rss_mib']-probe_rows[0]['delta_rss_mib']
    comparisons['memory_scaling'] = {'delta_growth_mib': growth, 'tolerance_mib': cfg.memory_tolerance_mib,
                                     'status': 'PASS' if growth <= cfg.memory_tolerance_mib else 'FAIL'}
    dump_json(out / 'reproducibility.json', comparisons)
    base = baseline(cfg, work, out, args.smoke) if args.lab == 2 else None
    assemble(args, cfg, work, out, results, repeat, base, provenance, split, comparisons, tuning)
    print(f'Generated: {out.resolve()}', flush=True)
    if args.smoke:
        print('SMOKE ONLY: fixture; not AG News; no official MLflow results.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--lab', type=int, choices=[2, 3], required=True)
    p.add_argument('--config', type=Path)
    p.add_argument('--author', default='Кузьмин Павел (уточнить ФИО при запуске)')
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    p.add_argument('--work', type=Path)
    p.add_argument('--out', type=Path)
    p.add_argument('--name')
    p.add_argument('--mode', choices=['full', 'chunks'])
    p.add_argument('--kind', choices=['tune', 'final', 'repeat', 'probe', 'unseeded'])
    p.add_argument('--alpha', type=float)
    p.add_argument('--volume', type=int, default=1)
    args = p.parse_args()
    args.config = args.config or Path(f'configs/lab{args.lab}.yaml')
    try:
        if args.worker:
            worker(args)
        else:
            orchestrate(args)
    except (ValidationError, FileNotFoundError, ValueError) as error:
        p.exit(2, f'ERROR: {error}\n')


if __name__ == '__main__':
    main()
