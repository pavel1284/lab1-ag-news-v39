"""Load a trained model, verify its hash, classify a new news text."""
import argparse
import json
from pathlib import Path

from lab23.common import CLASSES, DLSettings, sha256


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--lab', type=int, choices=[2, 3], required=True)
    p.add_argument('--mode', choices=['full', 'chunks'], default='full')
    p.add_argument('--text', required=True)
    args = p.parse_args()
    root = Path(f'reports/LAB{args.lab}')
    name = 'ml_model' if args.lab == 2 else 'dl_model'
    extension = '.joblib' if args.lab == 2 else '.pt'
    path = root / (name + ('_chunks' if args.mode == 'chunks' else '') + extension)
    manifest = json.loads((root / 'artifacts_manifest.json').read_text(encoding='utf-8'))
    if sha256(path) != manifest[path.name]['sha256']:
        raise SystemExit('Model SHA256 MISMATCH')
    print('MODEL SHA256: MATCH')
    if args.lab == 2:
        import joblib
        scores = joblib.load(path).decision_function([args.text])[0]
    else:
        import torch
        from lab23.dl import encode, new_model
        saved = torch.load(path, map_location='cpu', weights_only=True)
        cfg = DLSettings.model_validate(saved['config'])
        model = new_model(cfg, saved['vocab'])
        model.load_state_dict(saved['state_dict'])
        model.eval()
        with torch.inference_mode():
            x = encode(args.text, saved['vocab'], cfg.max_length).unsqueeze(0)
            scores = model(x)[0].numpy()
    print(f'Predicted class: {CLASSES[int(scores.argmax())]}')
    print('Decision scores (not calibrated probabilities):')
    for label, score in zip(CLASSES, scores):
        print(f'  {label}: {score:.5f}')


if __name__ == '__main__':
    main()
