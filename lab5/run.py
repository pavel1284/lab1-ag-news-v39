"""Generate and compare real and synthetic distributions; preserve real evidence."""
import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd
from pydantic import ValidationError

from lab23.common import experiment, log_run, prepare, load_config as old_config, sha256
from lab5.evidence import csv_write, header, manifest, md_table, read_json, write_json, write_text
from lab5.generator import Settings, Generator, compare, feature_frame, load_config, save


def source_for(cfg):
    """Recreate original LAB2 train split if the local cache was cleaned."""
    expected = read_json('reports/LAB2/split_manifest.json')['split_sha256']['train']
    if not cfg.source.is_file():
        prepare(old_config(2, Path('configs/lab2.yaml')), cfg.source.parent)
    if sha256(cfg.source) != expected:
        raise ValueError('LAB2 train split SHA256 mismatch')
    return cfg.source


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='configs/lab5.yaml')
    p.add_argument('--author', default='Кузьмин Павел')
    args = p.parse_args()
    cfg = load_config(args.config)
    source = source_for(cfg)
    out = Path('reports/LAB5')
    out.mkdir(parents=True, exist_ok=True)
    tmp = Path('.cache/lab5')
    gen = Generator(source, cfg.max_vocab)
    real = feature_frame(pd.read_csv(source).sample(n=min(cfg.volume, len(pd.read_csv(source))),
                                                   random_state=cfg.seed), gen.known)
    test = subprocess.run([sys.executable, '-m', 'pytest', '-q', 'lab5/tests', '--cov=lab5.generator',
                           '--cov-report=term-missing', '--cov-fail-under=80'], capture_output=True, text=True)
    write_text(out/'generator_tests.log', test.stdout + test.stderr)
    if test.returncode:
        raise SystemExit('Generator tests failed; see generator_tests.log')
    records, hashes, runs, shares = [], {}, [], {}
    for mode in ('similar', 'random'):
        c = Settings.model_validate(cfg.model_dump() | {'mode': mode})
        with experiment(5, mode, c, extra={'train_sha256': sha256(source)}) as (logger, rid):
            frame = gen.generate(c)
            path, repeat = tmp/f'{mode}.csv', tmp/f'{mode}_repeat.csv'
            save(frame, path)
            save(gen.generate(c), repeat)
            hashes[mode] = {'sha256': sha256(path), 'repeat_sha256': sha256(repeat), 'rows': len(frame)}
            hashes[mode]['status'] = 'PASS' if sha256(path) == sha256(repeat) else 'FAIL'
            repeat.unlink()
            group = compare(real, feature_frame(frame, gen.known), mode)
            for row in group:
                row['run_id'] = rid
            records.extend(group)
            shares[mode] = sum(r['status'] == 'PASS' for r in group)/len(group)
            runs.append(rid)
            log_run(logger, {'feature_pass_fraction': shares[mode]})
            print(mode, shares[mode], hashes[mode]['status'], rid, flush=True)
    verdict = {'similar': 'PASS' if shares['similar'] >= .8 else 'FAIL',
               'random': 'PASS' if shares['random'] >= .5 else 'FAIL',
               'reproducibility': 'PASS' if all(x['status'] == 'PASS' for x in hashes.values()) else 'FAIL',
               'tests': 'PASS'}
    with experiment(5, 'summary', cfg) as (logger, rid):
        csv_write(out/'synthetic_metrics.csv', records)
        write_json(out/'generator_config.json', cfg.model_dump(mode='json'))
        write_json(out/'generation_hashes.json', hashes)
        write_json(out/'verdict.json', verdict)
        text = header(5, args.author, cfg, rid) + '\n## Методика\n'
        text += ('Похожие тексты: классовый бутстрэп и мультиномиальная замена токенов. Случайные: шумовые слова. '
                 'Ручки: длина, доли классов, словарь, переворот меток; сезонность не применима к P3. '
                 'Референс — выборка train; тест не использован при генерации. KS/PSI рассчитаны по длинам, '
                 'частотным массам и другим признакам; для label PSI использует категории.\n\n')
        text += md_table(records) + '\n\nДоли успешных признаков: ' + str(shares)
        text += '\nПороги: similar ≥ 0.8 при PSI или KS ≤ 0.1; random ≥ 0.5 при PSI ≥ 0.2.\n'
        text += 'Неизменившиеся доли классов у случайного режима ожидаемы: исходные class_weights одинаковы.\n'
        text += '\n## Воспроизводимость\n' + md_table([{'mode': k, **v} for k, v in hashes.items()])
        text += '\n\n## Покрытие и негативные проверки\n```text\n' + (out/'generator_tests.log').read_text(encoding='utf-8')
        text += '\n```\n\n## Выводы\n' + str(verdict) + '\nПрогоны: ' + ', '.join(runs) + '\n'
        write_text(out/'lab5_report.md', text)
        log_run(logger, shares, [out/'synthetic_metrics.csv', out/'generation_hashes.json', out/'lab5_report.md',
                                 out/'generator_tests.log'])
    manifest(out)
    print(verdict)


if __name__ == '__main__':
    main()
