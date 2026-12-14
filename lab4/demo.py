"""Verify saved hashes; show whether the validator accepts a news text."""
import argparse
from pathlib import Path

import numpy as np

from lab23.common import CLASSES, sha256
from lab4.run import checked_model, read_json
from lab4.validator import assess, load_params


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--text', required=True)
    p.add_argument('--mode', choices=['full', 'chunks'], default='full')
    args = p.parse_args()
    root = Path('reports/LAB4')
    path = root / ('validator_params.npz' if args.mode == 'full' else 'validator_params_chunks.npz')
    entry = read_json(root / 'artifacts_manifest.json')[path.name]
    if sha256(path) != entry['sha256'] or path.stat().st_size != entry['bytes']:
        raise SystemExit('Validator SHA256/SIZE MISMATCH')
    params, cfg, expected = load_params(path)
    model, actual = checked_model(cfg)
    if actual != expected:
        raise SystemExit('Working model does not match validator')
    print('VALIDATOR AND MODEL SHA256: MATCH')
    score, rejected, distance, margin = assess([args.text], params, model, cfg)
    print(f'Distance: {distance[0]:.6f} (max {float(params["distance_limit"]):.6f})')
    print(f'Margin: {margin[0]:.6f} (min {float(params["margin_limit"]):.6f})')
    print(f'Rejection score: {score[0]:.6f} (threshold 1.0)')
    if rejected[0]:
        print('Decision: REJECT — input not applicable or prediction uncertain')
    else:
        label = int(np.argmax(model.decision_function([args.text])[0]))
        print(f'Decision: ACCEPT; Predicted class: {CLASSES[label]}')


if __name__ == '__main__':
    main()
