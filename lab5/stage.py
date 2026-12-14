"""Stage generated reports while respecting existing LAB1 1 MiB pre-commit limit."""
import argparse
import subprocess
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--lab', type=int, choices=range(4, 9), required=True)
    args = p.parse_args()
    files = sorted(Path(f'reports/LAB{args.lab}').glob('*'))
    if args.lab == 8:
        files.extend([Path('defense_checklist.md'), Path('artifacts_manifest.json')])
    for path in files:
        if not path.is_file():
            continue
        ignored = subprocess.run(['git', 'check-ignore', '-q', '--', str(path)]).returncode == 0
        if path.stat().st_size > 1048576 or ignored:
            print('LOCAL ONLY (included by packager):', path)
            continue
        subprocess.run(['git', 'add', '--', str(path)], check=True)
    print('Staged reports. Run git status --short and commit.')


if __name__ == '__main__':
    main()
