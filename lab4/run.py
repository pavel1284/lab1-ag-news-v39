"""LAB4: reproducible full/chunk validator experiments and submission artifacts."""
import argparse
import csv
import json
import platform
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
from pydantic import ValidationError

from lab23.common import Measure, batches, code_commit, experiment, log_run, prepare, rows, sha256, stamp
from lab4.validator import (Settings, assess, calibrate, feature_names, fit_statistics, load_config,
                            load_params, negative_examples, rejection_metrics, save_params)


def write_text(path, text):
    Path(path).write_text(text, encoding='utf-8', newline='\n')


def write_json(path, value):
    write_text(path, json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_csv(path, records):
    with Path(path).open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)


def checked_model(cfg):
    manifest = read_json(cfg.model_path.parent / 'artifacts_manifest.json')
    item = manifest[cfg.model_path.name]
    actual = sha256(cfg.model_path)
    if actual != item['sha256'] or cfg.model_path.stat().st_size != item['bytes']:
        raise ValueError('Working ML model SHA256/SIZE MISMATCH')
    model = joblib.load(cfg.model_path)
    if list(model.named_steps) != ['hashing', 'tfidf', 'linear_svm']:
        raise ValueError('Expected LAB2 hashing/TF-IDF/linear SVM pipeline')
    if list(model.classes_) != [0, 1, 2, 3]:
        raise ValueError('Working model class mismatch')
    return model, actual


def evaluate(cfg, params, model, out):
    records, negative, y_parts, s_parts, r_parts = [], [], [], [], []
    for batch in batches(rows(cfg.data_dir / 'test.csv'), cfg.chunk_size):
        s, rejected, _, _ = assess([text for text, _ in batch], params, model, cfg)
        y_parts.append(np.zeros(len(s), dtype=int))
        s_parts.append(s)
        r_parts.append(rejected)
    for batch in batches(negative_examples(cfg.data_dir / 'test.csv', cfg), cfg.chunk_size):
        s, rejected, d, m = assess([x[2] for x in batch], params, model, cfg)
        for (kind, idx, _), score, reject, dist, margin in zip(batch, s, rejected, d, m):
            negative.append({'kind': kind, 'source_row': idx, 'expected': 'REJECT',
                             'actual': 'REJECT' if reject else 'ACCEPT', 'score': float(score),
                             'distance': float(dist), 'margin': float(margin),
                             'status': 'PASS' if reject else 'FAIL'})
        y_parts.append(np.ones(len(s), dtype=int))
        s_parts.append(s)
        r_parts.append(rejected)
    y, scores, rejects = map(np.concatenate, (y_parts, s_parts, r_parts))
    quality = rejection_metrics(y, scores, rejects)
    quality.update({'id_rows': int((y == 0).sum()), 'ood_rows': int((y == 1).sum()),
                    'false_rejections': int(rejects[y == 0].sum()), 'missed_ood': int((~rejects[y == 1]).sum())})
    for kind in sorted({record['kind'] for record in negative}):
        group = [record for record in negative if record['kind'] == kind]
        count = sum(record['actual'] == 'REJECT' for record in group)
        records.append({'kind': kind, 'total': len(group), 'rejected': count, 'accepted': len(group)-count,
                        'recall': count/len(group)})
    write_csv(out / 'negative_cases.csv', negative)
    write_csv(out / 'negative_summary.csv', records)
    np.savez_compressed(out / 'predictions.npz', y=y, scores=scores, rejected=rejects)
    return quality, records


def worker(args):
    cfg = load_config(args.config)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    model, model_sha = checked_model(cfg)
    with experiment(4, args.name, cfg, args.smoke,
                    {'mode': args.mode, 'volume': args.volume, 'model_sha256': model_sha}) as (logger, run_id):
        with Measure() as measure:
            stats = fit_statistics(args.work / 'train.csv', model, cfg, args.mode, args.volume)
            if args.volume == 1 and not args.probe:
                params = calibrate(args.work / 'val.csv', stats, model, cfg)
            else:
                params = stats
        result = {'mode': args.mode, 'name': args.name, 'run_id': run_id, 'memory': measure.result(),
                  'train_rows': int(stats['counts'].sum()), 'volume': args.volume}
        artifacts = [args.config, args.work / 'split_manifest.json']
        if not args.probe:
            p = out / 'validator_params.npz'
            save_params(p, params, cfg, model_sha)
            loaded, saved_cfg, saved_sha = load_params(p)
            if saved_sha != model_sha or saved_cfg != cfg:
                raise ValueError('Saved parameter provenance mismatch')
            sample = [text for text, _ in next(iter(batches(rows(cfg.data_dir / 'test.csv'), cfg.chunk_size)))]
            for a, b in zip(assess(sample, params, model, cfg), assess(sample, loaded, model, saved_cfg)):
                np.testing.assert_array_equal(a, b)
            result['reload_status'] = 'PASS'
            result['params_sha256'] = sha256(p)
            result['thresholds'] = {key: float(params[key]) for key in ['distance_limit', 'margin_limit', 'margin_scale']}
            quality, negatives = evaluate(cfg, loaded, model, out)
            result.update({'quality': quality, 'negative_summary': negatives})
            artifacts += [p, out / 'negative_cases.csv', out / 'negative_summary.csv', out / 'predictions.npz']
        write_json(out / 'result.json', result)
        log_run(logger, result['memory'] | result.get('quality', {}) | result.get('thresholds', {}),
                [out / 'result.json', *artifacts])
    print(f"{args.name}: {result.get('quality', {})}; time={measure.seconds:.2f}s; run={run_id}", flush=True)


def launch(args, work, name, mode, probe=False, volume=1):
    out = work / name
    command = [sys.executable, '-m', 'lab4.run', '--worker', '--config', str(args.config), '--work', str(work),
               '--out', str(out), '--name', name, '--mode', mode, '--volume', str(volume)]
    if args.smoke:
        command.append('--smoke')
    if probe:
        command.append('--probe')
    subprocess.run(command, check=True)
    return read_json(out / 'result.json')


def config_negatives(cfg, out):
    lines = []
    for field, value in [('chunk_size', 0), ('std_floor', 0), ('distance_tail', 0.4)]:
        bad = cfg.model_dump()
        bad[field] = value
        try:
            Settings.model_validate(bad)
        except ValidationError as e:
            lines.append(f'PASS BLOCKED {field}={value}\n{e}')
        else:
            raise AssertionError('Invalid config accepted')
    write_text(out / 'config_negative_test.log', '\n\n'.join(lines)+'\n')


def compare(work, cfg, probes):
    params = [load_params(work / mode / 'validator_params.npz')[0] for mode in ('full', 'chunks')]
    deltas = {key: float(np.max(np.abs(params[0][key]-params[1][key]))) for key in params[0]}
    with np.load(work / 'full/predictions.npz') as a, np.load(work / 'chunks/predictions.npz') as b:
        np.testing.assert_array_equal(a['y'], b['y'])
        score_diff = float(np.max(np.abs(a['scores']-b['scores'])))
        decision_diff = float(np.mean(a['rejected'] != b['rejected']))
    growth = probes[1]['memory']['delta_rss_mib']-probes[0]['memory']['delta_rss_mib']
    return {'statistics_max_differences': deltas, 'score_max_difference': score_diff,
            'decision_disagreement': decision_diff, 'tolerance': cfg.stats_tolerance,
            'status': 'PASS' if max(*deltas.values(), score_diff) <= cfg.stats_tolerance and decision_diff == 0 else 'FAIL',
            'memory_scaling': {'delta_growth_mib': growth, 'tolerance_mib': cfg.memory_tolerance_mib,
                               'status': 'PASS' if growth <= cfg.memory_tolerance_mib else 'FAIL'}}


def table(*values):
    return '| ' + ' | '.join(str(v) for v in values) + ' |'


def report(cfg, out, results, probes, comparison, provenance, split, smoke):
    data = []
    for r in results:
        for name, value in r['quality'].items():
            data.append({'mode': r['mode'], 'run_id': r['run_id'], 'metric': name, 'value': value})
        for name, value in r['thresholds'].items():
            data.append({'mode': r['mode'], 'run_id': r['run_id'], 'metric': name, 'value': value})
        for name, value in r['memory'].items():
            data.append({'mode': r['mode'], 'run_id': r['run_id'], 'metric': name, 'value': value})
    write_csv(out / 'validator_metrics.csv', data)
    write_csv(out / 'memory_compare.csv', [{'mode': r['mode'], 'run_id': r['run_id'], **r['memory']} for r in results])
    write_csv(out / 'memory_scaling.csv', [{'volume': r['volume'], 'rows': r['train_rows'], 'run_id': r['run_id'],
                                           **r['memory']} for r in probes])
    quality_pass = all(r['quality']['rejection_recall'] >= cfg.min_ood_recall and
                       r['quality']['false_rejection_rate'] <= cfg.max_false_rejection for r in results)
    negatives_pass = all(r['quality']['missed_ood'] == 0 for r in results)
    checks = {'quality_thresholds': 'PASS' if quality_pass else 'FAIL',
              'negative_controls': 'PASS' if negatives_pass else 'FAIL',
              'reproducibility': comparison['status'], 'memory_scaling': comparison['memory_scaling']['status']}
    write_json(out / 'verdict.json', checks)
    lines = ['# Лабораторная работа №4. Модель-валидатор (вариант 39)', '',
             f"**Автор:** {provenance['author']}", f"**Дата:** {provenance['date']}",
             f"**Коммит исходного кода:** `{provenance['code_commit']}`",
             f"**SHA256 конфигурации:** `{provenance['config_sha256']}`",
             f"**SHA256 рабочей ML-модели:** `{provenance['model_sha256']}`",
             '**Режим:** ' + ('SMOKE — искусственный корпус, НЕ для сдачи' if smoke else 'AG News'), '',
             '## 1. Цель и исходные данные', '',
             'Проверить применимость новостного текста к модели ЛР2 и достоверность предсказания. '
             'Используется замороженная модель TF-IDF + линейный SVM. Обучение классификатора не повторяется.', '',
             '| Файл | Строк | SHA256 |', '|---|---:|---|']
    for name, value in split['raw'].items():
        lines.append(table(name, sum(value['counts'].values()), f"`{value['sha256']}`"))
    for name, value in split['split_counts'].items():
        lines.append(table(name+' (derived)', sum(value.values()), f"`{split['split_sha256'][name]}`"))
    lines += ['', 'Источник: `split_manifest.json`, `run_environment.json`.', '', '## 2. Схема настроек и правило отказа', '',
              '```json', json.dumps(cfg.model_dump(mode='json'), indent=2), '```', '',
              'Признаки: ' + ', '.join(feature_names(cfg)) + '.', '',
              'На train отдельно по классам накапливаются N, сумма и сумма квадратов признаков. '
              'Из них определяются средние и диагональные дисперсии. Стандартное отклонение ограничено снизу.', '',
              'Расстояние D = min по классам от max по признакам |x − mean| / std. '
              'Чем больше D, тем дальше текст от обучающего распределения.', '',
              'Margin M — разница между двумя наибольшими decision scores SVM (не вероятность). '
              'Пороги D_limit и M_limit — квантили только validation; scale — std margin на validation.', '',
              'Итоговый score = max(D / D_limit, 1 + (M_limit − M) / scale). '
              'Отказ при score > 1, иначе вход принят. Test не участвует в обучении или подборе порогов.', '',
              'Полный режим хранит train и матрицу признаков в памяти; чанковый режим — только текущую порцию '
              'и массивы статистик фиксированного размера. В обоих режимах порядок и размер батчей одинаковы.', '',
              '## 3. Метрики отказа на отложенной выборке', '',
              f'До прогона объявлены пороги: recall отказа ≥ {cfg.min_ood_recall:.2f}; '
              f'доля ложных отказов ≤ {cfg.max_false_rejection:.2f}.', '',
              'Положительный класс — намеренно чужеродный вход (OOD), отрицательный — исходный test AG News. '
              'Precision/Recall отказа рассчитываются по бинарным решениям, ROC-AUC — по непрерывному score. '
              'Precision зависит от соотношения OOD и ID в проверочной смеси.', '',
              '| Метрика | full | chunks |', '|---|---:|---:|']
    for key in results[0]['quality']:
        lines.append(table(key, *(f"{r['quality'][key]:.6g}" for r in results)))
    lines += ['', '| Режим | Порог расстояния | Порог margin | MLflow run ID |', '|---|---:|---:|---|']
    for r in results:
        lines.append(table(r['mode'], f"{r['thresholds']['distance_limit']:.6g}",
                           f"{r['thresholds']['margin_limit']:.6g}", r['run_id']))
    lines += ['', 'Источник: `validator_metrics.csv`; данные прогонов MLflow локально в mlruns/.', '',
              '## 4. Сравнение режимов и масштабируемость', '',
              'Изолированный процесс на режим. RSS измеряется с шагом 10 мс. Время и память охватывают '
              'оценивание статистик train и калибровку validation; загрузка замороженного SVM и итоговая '
              'оценка test исключены из замера.', '',
              '| Режим | Секунды | Пик RSS, MiB | Прирост RSS, MiB | Run ID |', '|---|---:|---:|---:|---|']
    for r in results:
        m = r['memory']
        lines.append(table(r['mode'], f"{m['seconds']:.3f}", f"{m['peak_rss_mib']:.3f}",
                           f"{m['delta_rss_mib']:.3f}", r['run_id']))
    lines += ['', '| Объём train | Время, с | Пик RSS, MiB | Прирост RSS, MiB | Run ID |', '|---:|---:|---:|---:|---|']
    for r in probes:
        m = r['memory']
        lines.append(table(r['train_rows'], f"{m['seconds']:.3f}", f"{m['peak_rss_mib']:.3f}",
                           f"{m['delta_rss_mib']:.3f}", r['run_id']))
    mem = comparison['memory_scaling']
    lines += ['', f"Прирост дополнительной памяти при удвоенном логическом потоке: {mem['delta_growth_mib']:.6g} MiB; "
              f"допуск {mem['tolerance_mib']} MiB; {mem['status']}. При пробах меняется только число проходов по train.",
              'Источники: `memory_compare.csv`, `memory_scaling.csv`.', '', '## 5. Негативные контроли', '',
              'Детерминированная подвыборка test по seed; четыре семейства повреждений: '
              'односимвольный вход, повтор текста 16 раз, случайные 12-буквенные токены, числовой шум. '
              'Каждый случай имеет ожидаемое и фактическое решение в `validator_negative.log`; '
              'принятый OOD отмечается FAIL, а не скрывается. Невалидная конфигурация отклоняется Pydantic.', '',
              '| Режим | Тип OOD | Всего | Отказов | Принято | Recall |', '|---|---|---:|---:|---:|---:|']
    for r in results:
        for n in r['negative_summary']:
            lines.append(table(r['mode'], n['kind'], n['total'], n['rejected'], n['accepted'], f"{n['recall']:.4f}"))
    lines += ['', f'Пороговые критерии: {checks["quality_thresholds"]}; все негативные контроли: '
              f'{checks["negative_controls"]}. См. `config_negative_test.log` и `verdict.json`.', '',
              '## 6. Воспроизводимость и сохранение', '',
              '| Статистика | Максимальное абсолютное расхождение full/chunks |', '|---|---:|']
    for key, value in comparison['statistics_max_differences'].items():
        lines.append(table(key, f'{value:.9g}'))
    lines += ['', f"Max Δ score = {comparison['score_max_difference']:.9g}; "
              f"доля различающихся решений = {comparison['decision_disagreement']:.9g}; "
              f"допуск {cfg.stats_tolerance}; {comparison['status']}.", '',
              'Повтор загрузки NPZ и вычисления score проверен с точным совпадением.', '']
    for r, file in zip(results, ['validator_params.npz', 'validator_params_chunks.npz']):
        lines.append(f'- `{file}`: SHA256 `{r["params_sha256"]}`; run `{r["run_id"]}`; reload {r["reload_status"]}.')
    lines += ['', '## 7. Выводы', '',
              f'1. Recall отказа full/chunks = {results[0]["quality"]["rejection_recall"]:.4f}/'
              f'{results[1]["quality"]["rejection_recall"]:.4f}; ложные отказы = '
              f'{results[0]["quality"]["false_rejection_rate"]:.4f}/{results[1]["quality"]["false_rejection_rate"]:.4f}.',
              f'2. Совпадение статистик и решений: {comparison["status"]}.',
              f'3. Масштабирование памяти: {mem["status"]}; отдельные OOD-контроли: {checks["negative_controls"]}.',
              '4. Ограничения: синтетические искажения не покрывают все возможные чужеродные новости. '
              'Валидатор не гарантирует фактологическую правильность текста или метки; перевёрнутую метку '
              'без изменения входа выявить только из текста невозможно. Margin не является калиброванной вероятностью.', '',
              'Все числа получены скриптом `python -m lab4.run` и связаны с run ID и таблицами выше.', '']
    write_text(out / 'lab4_report.md', '\n'.join(lines))
    return checks


def smoke_fixture(root):
    from lab23.common import MLSettings
    from lab23.ml import train
    data = root / 'raw'
    data.mkdir(parents=True, exist_ok=True)
    themes = ['world diplomacy election government', 'sports football team championship',
              'business market stocks economy', 'technology software computer science']
    raw_files = []
    rng = np.random.default_rng(39)
    neutral = 'report news today agency statement official update event people region'.split()
    for split, count in [('train', 200), ('test', 60)]:
        path = data / f'{split}.csv'
        with path.open('w', encoding='utf-8', newline='') as f:
            writer = csv.writer(f, lineterminator='\n')
            writer.writerow(['text', 'label'])
            for i in range(count):
                for y, theme in enumerate(themes):
                    length = int(rng.integers(10, 28))
                    words = rng.choice(theme.split() * 3 + neutral, size=length)
                    writer.writerow([' '.join(words), y])
        raw_files.append({'path': str(path), 'bytes': path.stat().st_size, 'sha256': sha256(path)})
    raw_manifest = root / 'raw_manifest.json'
    write_json(raw_manifest, {'files': raw_files})
    ml_cfg = MLSettings(data_dir=data, manifest=raw_manifest, features=512, epochs=2,
                        chunk_size=16, alpha_candidates=[0.0001, 0.001])
    mlwork = root / 'ml_work'
    prepare(ml_cfg, mlwork, smoke=True)
    model = train(ml_cfg, mlwork, 'chunks', 0.0001)
    path = root / 'ml_model.joblib'
    joblib.dump(model, path)
    write_json(root / 'artifacts_manifest.json', {path.name: {'sha256': sha256(path), 'bytes': path.stat().st_size}})
    cfg = Settings(data_dir=data, manifest=raw_manifest, model_path=path, chunk_size=16, negative_per_kind=8)
    cfg_path = root / 'smoke_config.json'
    write_json(cfg_path, cfg.model_dump(mode='json'))
    return cfg_path


def orchestrate(args):
    import shutil
    root = Path('.cache/lab4_smoke' if args.smoke else '.cache/lab4')
    root.mkdir(parents=True, exist_ok=True)
    if args.smoke:
        args.config = smoke_fixture(root)
    cfg = load_config(args.config)
    out = root / 'reports' if args.smoke else Path('reports/LAB4')
    out.mkdir(parents=True, exist_ok=True)
    _, model_sha = checked_model(cfg)
    work = root / 'work'
    split = prepare(cfg, work, smoke=args.smoke)
    split = read_json(work / 'split_manifest.json')
    if not args.smoke:
        expected = read_json(Path('reports/LAB2/split_manifest.json'))
        if expected != split:
            raise ValueError('LAB4 split differs from LAB2: check seed and validation_fraction')
        env = read_json(Path('reports/LAB2/run_environment.json'))
        if env['smoke']:
            raise ValueError('LAB2 must be an official AG News run')
        config = read_json(Path('reports/LAB2/run_results.json'))
        if config['final'][0]['model_sha256'] != model_sha:
            raise ValueError('LAB2 model hash differs from original run record')
    write_json(out / 'split_manifest.json', split)
    provenance = {'date': stamp(), 'author': args.author, 'code_commit': code_commit(), 'smoke': args.smoke,
                  'config_sha256': sha256(args.config), 'model_sha256': model_sha,
                  'python': sys.version, 'platform': platform.platform(),
                  'code_sha256': {str(p): sha256(p) for p in [*sorted(Path('lab4').glob('*.py')),
                                                                             Path('lab23/common.py')]},
                  'packages': {p: version(p) for p in ['numpy', 'scikit-learn', 'joblib', 'pydantic', 'psutil']}}
    write_json(out / 'run_environment.json', provenance)
    write_json(out / 'experiment_protocol.json', {'declared_at': stamp(), 'config': cfg.model_dump(mode='json'),
                                                 'test_not_for_tuning': True})
    config_negatives(cfg, out)
    results = [launch(args, work, m, m) for m in ['full', 'chunks']]
    probes = [launch(args, work, f'memory_{v}x', 'chunks', probe=True, volume=v) for v in [1, 2]]
    comparison = compare(work, cfg, probes)
    write_json(out / 'reproducibility.json', comparison)
    for mode, name in [('full', 'validator_params.npz'), ('chunks', 'validator_params_chunks.npz')]:
        shutil.copy2(work / mode / 'validator_params.npz', out / name)
    lines = ['mode,kind,source_row,expected,actual,score,distance,margin,status,run_id']
    for r in results:
        with (work / r['mode'] / 'negative_cases.csv').open(encoding='utf-8', newline='') as f:
            for record in csv.DictReader(f):
                lines.append(','.join([r['mode'], *record.values(), r['run_id']]))
    write_text(out / 'validator_negative.log', '\n'.join(lines)+'\n')
    write_json(out / 'run_results.json', {'final': results, 'probes': probes})
    checks = report(cfg, out, results, probes, comparison, provenance, split, args.smoke)
    manifest = {p.name: {'sha256': sha256(p), 'bytes': p.stat().st_size} for p in sorted(out.iterdir())
                if p.is_file() and p.name != 'artifacts_manifest.json' and not p.name.startswith('.')}
    write_json(out / 'artifacts_manifest.json', manifest)
    print('Generated:', out.resolve(), flush=True)
    print('VERDICTS:', checks, flush=True)
    if args.smoke:
        print('SMOKE ONLY — fixture, no official AG News metrics or MLflow IDs.')
    elif 'FAIL' in checks.values():
        print('REVIEW REQUIRED: see verdict.json; do not claim a failed criterion passed.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('configs/lab4.yaml'))
    parser.add_argument('--author', default='Кузьмин Павел')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--work', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--name')
    parser.add_argument('--mode', choices=['full', 'chunks'])
    parser.add_argument('--probe', action='store_true')
    parser.add_argument('--volume', type=int, default=1)
    args = parser.parse_args()
    try:
        worker(args) if args.worker else orchestrate(args)
    except (ValueError, KeyError, FileNotFoundError) as error:
        parser.exit(2, f'ERROR: {error}\n')


if __name__ == '__main__':
    main()
