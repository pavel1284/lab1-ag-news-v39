"""Shared reproducibility and submission evidence for LAB5–8."""
import csv
import json
import os
import subprocess
import zipfile
from pathlib import Path

from lab23.common import code_commit, sha256, stamp


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_text(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value, encoding='utf-8', newline='\n')


def write_json(path, value):
    write_text(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def csv_write(path, records):
    records = list(records)
    if not records:
        raise ValueError(f'No records: {path}')
    with Path(path).open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in records for k in r)), lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)


def manifest(out):
    out = Path(out)
    entries = {p.name: {'sha256': sha256(p), 'bytes': p.stat().st_size} for p in sorted(out.iterdir())
               if p.is_file() and not p.name.startswith('.') and p.name != 'artifacts_manifest.json'}
    write_json(out / 'artifacts_manifest.json', entries)
    return entries


def checked(path):
    path = Path(path)
    entry = read_json(path.parent / 'artifacts_manifest.json')[path.name]
    if path.stat().st_size != entry['bytes'] or sha256(path) != entry['sha256']:
        raise ValueError(f'SHA256/SIZE MISMATCH: {path}')
    return path


def header(lab, author, cfg, run_id):
    raw = read_json('reports/LAB1/hash_manifest.json')['files']
    lines = [f'# Лабораторная работа №{lab}. AG News, вариант 39', '', f'Автор: {author}',
             f'Дата UTC: {stamp()}', f'Коммит кода: `{code_commit()}`', f'MLflow run ID: `{run_id}`',
             'SHA256 исходных данных:', *[f"- {x['path']}: `{x['sha256']}`" for x in raw], '',
             'Конфигурация:', '```json', cfg.model_dump_json(indent=2), '```', '']
    return '\n'.join(lines)


def md_table(records):
    records = list(records)
    if not records:
        return 'Нет измерений.'
    keys = list(dict.fromkeys(k for r in records for k in r))
    def cell(x):
        return f'{x:.6g}' if isinstance(x, float) else str(x).replace('|', '/').replace('\n', ' ')
    return '\n'.join(['| ' + ' | '.join(keys) + ' |', '| ' + ' | '.join(['---']*len(keys)) + ' |',
                      *['| ' + ' | '.join(cell(r.get(k, '')) for k in keys) + ' |' for r in records]])


def tracked():
    return [Path(p) for p in subprocess.check_output(['git', 'ls-files', '-z']).decode().split('\0') if p]


def package(lab):
    required = {2: ['ml_model.joblib', 'lab2_report.md'], 3: ['dl_model.pt', 'lab3_report.md'],
                4: ['validator_params.npz', 'lab4_report.md'], 5: ['synthetic_metrics.csv', 'lab5_report.md'],
                6: ['registry.json', 'service_tests.log', 'lab6_report.md'],
                7: ['parallel_benchmark.csv', 'drift_metrics.csv', 'lab7_report.md'],
                8: ['install.log', 'alerts_sample.jsonl', 'lab8_report.md']}
    files = set(tracked())
    for i in range(2, lab+1):
        out = Path(f'reports/LAB{i}')
        entries = read_json(out / 'artifacts_manifest.json')
        for name in required[i]:
            if name not in entries:
                raise ValueError(f'Missing {out / name}')
        for name in entries:
            files.add(checked(out / name))
        files.add(out / 'artifacts_manifest.json')
    if lab == 8:
        global_path = Path('artifacts_manifest.json')
        for name, entry in read_json(global_path).items():
            p = Path(name)
            if not p.is_file() or sha256(p) != entry['sha256'] or p.stat().st_size != entry['bytes']:
                raise ValueError(f'Global manifest mismatch: {p}')
            files.add(p)
        files.add(global_path)
    if not Path('mlruns').is_dir():
        raise ValueError('Missing actual MLflow logs')
    files.update(p for p in Path('mlruns').rglob('*') if p.is_file())
    # Synthetic data are reproducible from config and source; no redistribution of raw news.
    dest = Path.cwd().parent / f'LAB1_to_LAB{lab}_AG_News_v39_submission.zip'
    with zipfile.ZipFile(dest, 'w', compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(files):
            if p.is_file() and p.parts[0] not in ('.git', '.venv', '.cache', 'data', '.venv8') and p.name != '.env':
                z.write(p, p.as_posix())
    print('Submission archive:', dest)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--lab', type=int, choices=range(5, 9), required=True)
    package(parser.parse_args().lab)
