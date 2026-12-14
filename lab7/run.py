"""Real HTTP joblib benchmark, worker fault drill, generated-window drift and Evidently reports."""
import argparse
import concurrent.futures as cf
import json
import os
import time
from pathlib import Path

import httpx
import pandas as pd
import numpy as np

from lab23.common import experiment, log_run
from lab5.evidence import csv_write, header, manifest, md_table, write_json, write_text
from lab5.generator import Generator, Settings as GenSettings, load_config as gen_config
from lab5.run import source_for
from lab6.client import Server, request, summary
from lab6.service import Settings as ServiceSettings, initial_registry, load_config as service_config
from lab7.drift import evaluate_window, evidently_snapshot, features, load_config, windows


def batch_request(client, texts, workers=1, backend='threading'):
    return request(client, 'POST', '/predict/batch', json={
        'items': [{'text': x} for x in texts], 'workers': workers, 'backend': backend})


def stream_features(client, frame, gen, batch_size):
    records = []
    for i in range(0, len(frame), batch_size):
        texts = frame.text.iloc[i:i+batch_size].tolist()
        r = batch_request(client, texts)
        if r['code'] != 200 or len(r['body']) != len(texts):
            raise RuntimeError(f"Batch failed: {r['code']}")
        records.extend(features(t, p['candidate'], gen.known) for t, p in zip(texts, r['body']))
    return records


def worker_fault(client, texts, workers):
    if workers < 2:
        return {'status': 'NOT_AVAILABLE', 'reason': 'requires 2 CPU cores'}
    warm = batch_request(client, texts, 2, 'loky')
    if warm['code'] != 200:
        raise RuntimeError('Process pool warmup failed')
    before = len(client.get('/metrics').json()['events'])
    assert client.post('/fault/worker').status_code == 200
    with cf.ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(batch_request, client, texts, 2, 'loky')
        health = []
        while not future.done():
            health.append(request(client, 'GET', '/health')['code'])
            time.sleep(.05)
        result = future.result()
    events = client.get('/metrics').json()['events']
    observed = any(e['event'] == 'worker_failed' for e in events[before:])
    final = client.get('/health').status_code
    passed = observed and result['code'] == 200 and final == 200 and all(c == 200 for c in health)
    return {'status': 'PASS' if passed else 'FAIL', 'worker_failure_observed': observed,
            'batch_code': result['code'], 'health_codes': health, 'health_after': final, 'events': events}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='configs/lab7.yaml')
    p.add_argument('--author', default='Кузьмин Павел')
    args = p.parse_args()
    cfg = load_config(args.config)
    gc = gen_config(cfg.generator_config)
    gen = Generator(source_for(gc), gc.max_vocab)
    n = min(cfg.workers, os.cpu_count() or 1)
    out = Path('reports/LAB7')
    out.mkdir(parents=True, exist_ok=True)
    sc = ServiceSettings.model_validate(service_config(cfg.service_config).model_dump() | {
        'runtime': '.cache/lab7/runtime', 'allow_faults': True})
    sc.runtime.mkdir(parents=True, exist_ok=True)
    for old in sc.runtime.glob('evidently_*.json'):
        old.unlink()
    write_json(sc.runtime/'registry.json', initial_registry(sc))
    bench, drift, drills = [], [], []
    with experiment(7, 'parallel_and_drift', cfg) as (logger, rid):
        with Server(sc, sc.runtime/'settings.json', parallel=True) as server:
            with httpx.Client(base_url=server.base, timeout=120) as client:
                def generate(seed, volume, **changes):
                    c = GenSettings.model_validate(gc.model_dump() | {'seed': seed, 'volume': volume, **changes})
                    return gen.generate(c)
                base = generate(cfg.seed+100, max(4096, cfg.window*4))
                texts = base.text.head(cfg.batch_size).tolist()
                for workers, backend in [(1, 'threading'), (n, 'threading'), (n, 'loky')]:
                    for _ in range(3):
                        assert batch_request(client, texts, workers, backend)['code'] == 200
                    for rep in range(cfg.repeats):
                        start = time.perf_counter()
                        rs = [batch_request(client, texts, workers, backend) for _ in range(cfg.benchmark_requests)]
                        elapsed = time.perf_counter()-start
                        ok = sum(r['code'] == 200 for r in rs)
                        bench.append({'workers': workers, 'backend': backend, 'repeat': rep+1, 'batch_size': len(texts),
                                      **summary(rs), 'texts_per_second': ok*len(texts)/elapsed, 'run_id': rid})
                fault = worker_fault(client, texts, n)
                write_json(out/'worker_fault.json', fault)
                reference = pd.DataFrame(stream_features(client, base, gen, cfg.batch_size))
                kinds = [('clean', {}), ('length', {'length_scale': 4.}),
                         ('class_prior', {'class_weights': (.97, .01, .01, .01)}),
                         ('vocabulary', {'vocabulary_shift': .95})]
                for j, (kind, change) in enumerate(kinds):
                    # Prefix 2 windows clean, then 3 affected windows, independent seeds.
                    prefix = generate(cfg.seed+200+j*2, cfg.window*2)
                    post = generate(cfg.seed+201+j*2, cfg.window*3, **change)
                    records = stream_features(client, pd.concat([prefix, post], ignore_index=True), gen, cfg.batch_size)
                    first, false_alerts = None, 0
                    for start, frame in windows(records, cfg.window, cfg.step):
                        result = evaluate_window(reference, frame, cfg)
                        active = kind != 'clean' and start+cfg.window > cfg.window*2
                        if active and result['alert'] and first is None:
                            first = start+cfg.window-cfg.window*2
                        if not active and result['alert']:
                            false_alerts += 1
                        # Evidently independently evaluates every actual window; save its computed JSON in cache.
                        snap = evidently_snapshot(reference, frame)
                        ev = sc.runtime/f'evidently_{kind}_{start}.json'
                        write_text(ev, snap.json())
                        if start == cfg.window*2:
                            snap.save_html(str(out/f'evidently_{kind}.html'))
                        drift.append({'scenario': kind, 'start': start, 'end': start+cfg.window, 'drift_active': active,
                                      **result, 'evidently_json': ev.name, 'run_id': rid})
                    status = false_alerts <= cfg.max_false_alerts and (kind == 'clean' or (
                        first is not None and first <= cfg.window*cfg.max_detection_windows))
                    drills.append({'scenario': kind, 'first_detection_after_rows': first if first is not None else -1,
                                   'false_alerts': false_alerts, 'status': 'PASS' if status else 'FAIL', 'run_id': rid})
                    print(drills[-1], flush=True)
                # Preserve actual reference features, not original texts.
                reference.to_csv(out/'reference_features.csv', index=False, lineterminator='\n')
        csv_write(out/'parallel_benchmark.csv', bench)
        csv_write(out/'drift_metrics.csv', drift)
        csv_write(out/'drift_drills.csv', drills)
        # JSON evidence for every window, zipped only to avoid Git 1 MiB cap; HTML files can stay local.
        import zipfile
        with zipfile.ZipFile(out/'evidently_windows.zip', 'w', compression=zipfile.ZIP_DEFLATED) as z:
            for f in sc.runtime.glob('evidently_*.json'):
                z.write(f, f.name)
        seq = np.mean([r['texts_per_second'] for r in bench if r['workers'] == 1 and r['backend'] == 'threading'])
        par = np.mean([r['texts_per_second'] for r in bench if r['workers'] == n and r['backend'] == 'threading'])
        verdict = {'benchmark': 'PASS' if all(r['success_rate'] == 1 for r in bench) else 'FAIL',
                   'drift': 'PASS' if all(r['status'] == 'PASS' for r in drills) else 'FAIL',
                   'worker_fault': fault['status']}
        write_json(out/'verdict.json', verdict)
        text = header(7, args.author, cfg, rid)+'\n## Параллельная обработка\n'
        text += ('Joblib: threading и loky; один снимок версии на пакет, число исполнителей ограничено CPU. '
                 'HTTP измеряется после 3 прогревочных пакетов, задержка p50/p95/p99 и пропускная способность '
                 'в текстах/с. Пул процессов требует сериализации; потоки ограничены GIL и накладными расходами.\n\n')
        text += md_table(bench)+f'\n\nСреднее ускорение threading: {par/seq:.4f}x (не гарантируется рост).\n'
        text += '\n## Дрейф\nФиксированный референс синтетики similar, окна и шаг по конфигурации. '
        text += 'PSI длины, средней длины слова, известной лексики; CSI класса предсказания. '
        text += 'Evidently вычисляется независимо по каждому окну, JSON в evidently_windows.zip. '
        text += 'Срабатывание при любой метрике >= порога; первые два окна чистые. Задержка измерена в строках.\n\n'
        text += md_table(drills)+'\n\n## Отказ исполнителя\n'+str(fault)+'\n\n## Выводы\n'+str(verdict)+'\n'
        write_text(out/'lab7_report.md', text)
        log_run(logger, {'thread_speedup': float(par/seq), 'fault_pass': int(fault['status'] == 'PASS')},
                [out/'lab7_report.md', out/'parallel_benchmark.csv', out/'drift_metrics.csv', out/'worker_fault.json'])
    manifest(out)
    print(verdict)


if __name__ == '__main__':
    main()
