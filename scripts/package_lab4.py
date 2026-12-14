"""Archive committed project, LAB2–4 manifests/model artifacts, and local MLflow logs."""
import json
import subprocess
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lab23.common import sha256  # noqa: E402


def main():
    root = Path.cwd()
    if not Path('lab4/run.py').is_file():
        raise SystemExit('Run from repository root')
    required = {2: ['lab2_report.md', 'ml_metrics.csv', 'ml_model.joblib', 'config_negative_test.log'],
                3: ['lab3_report.md', 'dl_metrics.csv', 'dl_model.pt', 'device_parity.csv'],
                4: ['lab4_report.md', 'validator_metrics.csv', 'validator_params.npz', 'validator_negative.log',
                    'reproducibility.json', 'verdict.json']}
    files = set()
    for lab, names in required.items():
        out = Path(f'reports/LAB{lab}')
        env = json.loads((out / 'run_environment.json').read_text(encoding='utf-8'))
        if env['smoke'] or env['code_commit'] == 'NO_GIT_COMMIT':
            raise SystemExit(f'LAB{lab}: official committed-code run is required')
        manifest = json.loads((out / 'artifacts_manifest.json').read_text(encoding='utf-8'))
        for name in names:
            if name not in manifest:
                raise SystemExit(f'LAB{lab}: missing {name}')
        for name, entry in manifest.items():
            p = out / name
            if not p.is_file() or sha256(p) != entry['sha256'] or p.stat().st_size != entry['bytes']:
                raise SystemExit(f'Artifact hash/size mismatch: {p}')
            files.add(p)
        files.add(out / 'artifacts_manifest.json')
    verdicts = json.loads(Path('reports/LAB4/verdict.json').read_text(encoding='utf-8'))
    if any(v != 'PASS' for v in verdicts.values()):
        print('WARNING: LAB4 has failed checks:', verdicts)
    tracked = subprocess.check_output(['git', 'ls-files', '-z']).decode('utf-8').split('\0')
    files.update(Path(name) for name in tracked if name and Path(name).is_file())
    if not Path('mlruns').is_dir():
        raise SystemExit('Missing mlruns: real experiment history is required')
    files.update(p for p in Path('mlruns').rglob('*') if p.is_file())
    destination = root.parent / 'lab1_lab2_lab3_lab4_v39_submission.zip'
    with zipfile.ZipFile(destination, 'w', compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(files):
            if p.parts[:2] == ('data', 'raw') or p.parts[0] in ('.cache', '.venv', '.git') or p.name == '.env':
                continue
            z.write(p, p.as_posix())
    print(f'Submission archive: {destination}')


if __name__ == '__main__':
    main()
