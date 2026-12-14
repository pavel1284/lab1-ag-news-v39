"""LAB6 actual HTTP contracts, switching and monitoring drills."""
import argparse
import concurrent.futures as cf
import shutil
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pandas as pd

from lab23.common import experiment, log_run, sha256
from lab5.evidence import csv_write, header, manifest, md_table, read_json, write_json, write_text
from lab6.client import Server, request, summary
from lab6.service import initial_registry, load_config


def clean_texts(n=1000):
    p = Path('.cache/lab5/similar.csv')
    expected = read_json('reports/LAB5/generation_hashes.json')['similar']['sha256']
    if sha256(p) != expected:
        raise ValueError('LAB5 generated data SHA256 mismatch')
    return pd.read_csv(p, keep_default_na=False).text.head(n).tolist()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='configs/lab6.yaml')
    p.add_argument('--author', default='Кузьмин Павел')
    args = p.parse_args()
    cfg = load_config(args.config)
    out = Path('reports/LAB6')
    out.mkdir(parents=True, exist_ok=True)
    texts = clean_texts()
    runtime = cfg.runtime
    runtime.mkdir(parents=True, exist_ok=True)
    registry = initial_registry(cfg)
    bad = runtime/'corrupted_model.joblib'
    shutil.copyfile(cfg.ml_path, bad)
    with bad.open('ab') as f:
        f.write(b'LAB6 intentional corruption')
    registry['versions']['corrupted'] = {**registry['versions']['ml-v1'], 'version': 'corrupted',
                                         'path': str(bad), 'status': 'preparing'}
    write_json(runtime/'registry.json', registry)
    (runtime/'monitor.jsonl').unlink(missing_ok=True)
    records, checks, baseline = [], [], []
    n = cfg.requests_per_endpoint
    with experiment(6, 'http_switch_drill', cfg) as (logger, rid):
        with Server(cfg, runtime/'settings.json') as server, httpx.Client(base_url=server.base, timeout=30) as client:
            def call(method, route, **kw):
                return request(client, method, route, **kw)
            cases = [('valid', {'text': texts[0]}, 200), ('missing', {}, 422), ('wrong_type', {'text': 5}, 422),
                     ('blank', {'text': '   '}, 422), ('too_long', {'text': 'x'*(cfg.max_text_length+1)}, 422)]
            for name, body, expected in cases:
                r = call('POST', '/predict', json=body)
                checks.append({'case': name, 'expected': expected, 'actual': r['code'],
                               'status': 'PASS' if r['code'] == expected else 'FAIL', 'run_id': rid})
            # Measure both models independently on the same generated news, after warmup.
            for version in ('ml-v1', 'dl-v2'):
                assert call('POST', '/promote', json={'version': version})['code'] == 200
                for t in texts[:10]:
                    call('POST', '/predict', json={'text': t})
                rs = [call('POST', '/predict', json={'text': texts[i % len(texts)]}) for i in range(n)]
                baseline.append({'version': version, **summary(rs), 'run_id': rid})
            assert call('POST', '/promote', json={'version': 'ml-v1'})['code'] == 200
            for route in ('/health', '/metrics', '/models'):
                records.append({'endpoint': route, **summary([call('GET', route) for _ in range(n)]), 'run_id': rid})
            # Separate inference thread maintains real load while promote and rollback requests are issued.
            def load():
                return [call('POST', '/predict', json={'text': texts[i % len(texts)]}) for i in range(n*10)]
            with cf.ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(load)
                promotes, rollbacks = [], []
                for _ in range(n):
                    promotes.append(call('POST', '/promote', json={'version': 'dl-v2'}))
                    rollbacks.append(call('POST', '/rollback'))
                predictions = future.result()
            records.extend([{'endpoint': k, **summary(v), 'run_id': rid} for k, v in
                            [('/promote', promotes), ('/rollback', rollbacks), ('/predict_under_switch', predictions)]])
            pred_versions = {r['body']['version'] for r in predictions if r['code'] == 200}
            active = call('GET', '/health')['body']['active']
            bad_result = call('POST', '/promote', json={'version': 'corrupted'})
            after = call('GET', '/health')['body']['active']
            checks.append({'case': 'corrupt_sha', 'expected': '409 + unchanged',
                           'actual': f"{bad_result['code']}, {active} -> {after}", 'run_id': rid,
                           'status': 'PASS' if bad_result['code'] == 409 and active == after else 'FAIL'})
            checks.append({'case': 'rollback_version', 'expected': 'ml-v1', 'actual': active, 'run_id': rid,
                           'status': 'PASS' if active == 'ml-v1' else 'FAIL'})
            checks.append({'case': 'both_versions_under_load', 'expected': 'ml-v1, dl-v2',
                           'actual': ','.join(sorted(pred_versions)), 'run_id': rid,
                           'status': 'PASS' if pred_versions == {'ml-v1', 'dl-v2'} else 'FAIL'})
            # Independent HTTP monitoring process.
            cmd = [sys.executable, '-m', 'lab6.monitor', '--config', str(server.path)]
            mon = subprocess.Popen(cmd)
            try:
                base = f'http://{cfg.host}:{cfg.monitor_port}'
                with httpx.Client(base_url=base, timeout=10) as mc:
                    for _ in range(120):
                        try:
                            if mc.get('/health').status_code == 200:
                                break
                        except httpx.RequestError:
                            pass
                        if mon.poll() is not None:
                            raise RuntimeError('Monitor failed to start')
                        time.sleep(.25)
                    for _ in range(3):
                        rr = mc.get('/snapshot')
                        rr.raise_for_status()
                        call('POST', '/predict', json={'text': texts[0]})
                    chart = mc.get('/chart.png')
                    chart.raise_for_status()
                    (out/'monitor.png').write_bytes(chart.content)
                shutil.copyfile(runtime/'monitor.jsonl', out/'monitor.jsonl')
            finally:
                mon.terminate()
                mon.wait(timeout=15)
            write_json(out/'registry.json', call('GET', '/models')['body'])
        csv_write(out/'baseline_latency.csv', baseline)
        csv_write(out/'service_load.csv', records)
        csv_write(out/'contract_cases.csv', checks)
        switch = next(r for r in records if r['endpoint'] == '/predict_under_switch')
        verdict = {'contracts': all(r['status'] == 'PASS' for r in checks),
                   'load': all(r['success_rate'] == 1 for r in records+baseline),
                   'switch': switch['success_rate'] >= cfg.min_success and switch['lost'] == 0}
        verdict = {k: 'PASS' if v else 'FAIL' for k, v in verdict.items()}
        write_json(out/'verdict.json', verdict)
        write_text(out/'service_tests.log', md_table(checks)+'\n\n'+md_table(records)+'\n'+str(verdict)+'\n')
        text = header(6, args.author, cfg, rid) + '\n## API\n'
        text += ('GET /health — статус; POST /predict {text: str} — класс или явный отказ; GET /metrics — счётчики; '
                 'GET /models — реестр; POST /promote {version: str} — активация; POST /rollback — предыдущая версия. '
                 'Ошибки схемы 422. Ошибки загрузки 409. Отказ валидатора является штатным ответом 200 с accepted=false. '
                 'Пробный DL загружается до атомарной смены указателя; текущие запросы используют старый снимок модели. '
                 'Валидатор ЛР4 проверяет входы обеих моделей по исходному SVM, не является калибровкой DL.\n\n')
        text += '## Контракты\n'+md_table(checks)+'\n\n## Нагрузка и переключение\n'+md_table(records)
        text += '\n\n## Базовые задержки (HTTP, мс)\n'+md_table(baseline)
        text += '\n\n## Мониторинг\n![Снимки](monitor.png)\nОтдельный HTTP-процесс, лог monitor.jsonl.\n'
        text += '\n## Выводы\n'+str(verdict)+'\nРеестр и история переключений: registry.json.\n'
        write_text(out/'lab6_report.md', text)
        log_run(logger, {'switch_success': switch['success_rate'], 'switch_lost': switch['lost']},
                [out/'lab6_report.md', out/'registry.json', out/'service_tests.log', out/'baseline_latency.csv'])
    manifest(out)
    print(verdict)


if __name__ == '__main__':
    main()
