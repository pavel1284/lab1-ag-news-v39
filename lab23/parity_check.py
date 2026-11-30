"""LAB3: measure CPU/CUDA float32 parity of existing checkpoints, without training."""
import copy
import json
from pathlib import Path

import numpy as np
import torch

from lab23.common import DLSettings, code_commit, dump_json, experiment, sha256, stamp, verify_raw, write_csv
from lab23.dl import loader, new_model, predict

ROOT = Path('reports/LAB3')
TOLERANCE = 1e-5


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def check_file(path, entry):
    if path.stat().st_size != entry['bytes'] or sha256(path) != entry['sha256']:
        raise SystemExit(f'SHA256/size mismatch: {path}')


def measure(mode, checkpoint, original, split):
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    cfg = DLSettings.model_validate(saved['config'])
    verified = verify_raw(cfg)
    if json.loads(json.dumps(verified)) != split['raw']:
        raise SystemExit('Raw data do not match the LAB3 training manifest')
    torch.set_num_threads(cfg.threads)
    model = new_model(cfg, saved['vocab']).float().eval()
    model.load_state_dict(saved['state_dict'])
    source = loader(cfg, cfg.data_dir / 'test.csv', saved['vocab'], 'chunks')
    y_cpu, cpu = predict(model, source)
    gpu_model = copy.deepcopy(model).to('cuda').eval()
    y_gpu, gpu = predict(gpu_model, source, 'cuda')
    np.testing.assert_array_equal(y_cpu, y_gpu)
    if len(y_cpu) != 7600 or cpu.shape != (7600, 4) or cpu.shape != gpu.shape:
        raise RuntimeError('Expected all 7600 AG News test rows and four logits per row')
    if cpu.dtype != np.float32 or gpu.dtype != np.float32:
        raise RuntimeError('CPU and CUDA must both use float32')
    if not np.isfinite(cpu).all() or not np.isfinite(gpu).all():
        raise RuntimeError('Non-finite logits')
    delta = float(np.max(np.abs(cpu - gpu)))
    disagreement = float(np.mean(cpu.argmax(axis=1) != gpu.argmax(axis=1)))
    model_digest = sha256(checkpoint)
    if model_digest != original['model_sha256']:
        raise RuntimeError('Checkpoint differs from the original training run')
    extra = {'kind': 'post_training_device_parity', 'mode': mode, 'model_run_id': original['run_id'],
             'model_sha256': model_digest, 'torch_version': str(torch.__version__),
             'cuda_version': str(torch.version.cuda), 'dtype': 'float32', 'tf32': 'disabled'}
    with experiment(3, f'parity_{mode}', cfg, False, extra) as (logger, run_id):
        result = {'mode': mode, 'run_id': run_id, 'model_run_id': original['run_id'],
                  'device': torch.cuda.get_device_name(0), 'status': 'PASS' if delta <= TOLERANCE else 'FAIL',
                  'max_abs_diff': delta, 'tolerance': TOLERANCE, 'prediction_disagreement': disagreement,
                  'test_rows': len(y_cpu), 'dtype': 'float32', 'torch_version': str(torch.__version__),
                  'cuda_version': str(torch.version.cuda), 'model_sha256': model_digest,
                  'test_sha256': sha256(cfg.data_dir / 'test.csv'), 'date': stamp(),
                  'code_commit': code_commit(), 'script_sha256': sha256(Path(__file__))}
        logger.log_metrics({'max_abs_diff': delta, 'prediction_disagreement': disagreement,
                            'test_rows': len(y_cpu), 'tolerance': TOLERANCE})
        logger.log_dict(result, 'device_parity.json')
        logger.log_artifact(str(Path(__file__)))
        logger.log_artifact(str(ROOT / 'split_manifest.json'))
        logger.set_tag('parity_status', result['status'])
    print(f'{mode}: {result["status"]}; max_abs_diff={delta:.10g}; run_id={run_id}', flush=True)
    return result


def update_reports(records, manifest, original_results, report):
    start = report.index('| Режим | Устройство | Max abs Δ logits | Допуск | Вердикт |')
    end = report.index('## 6. Сравнение с ЛР2', start)
    lines = ['| Режим | Устройство | Max abs Δ logits | Допуск | Вердикт | MLflow parity run ID |',
             '|---|---|---:|---:|---|---|']
    for r in records:
        lines.append(f'| {r["mode"]} | {r["device"]} | {r["max_abs_diff"]:.10g} | '
                     f'{r["tolerance"]} | {r["status"]} | {r["run_id"]} |')
    lines += ['', 'Отдельная проверка сохранённых чекпоинтов без повторного обучения: весь test (7600 записей), '
              'float32, TF32 отключён. Max abs Δ — максимум абсолютной разности всех 30400 логитов. '
              'Порог 1e-5 не изменялся. Исходные метрики и условия обучения сохранены.', '',
              'Среда и связи с исходными MLflow run ID, хешами моделей и теста: `device_parity_details.json`. '
              f'PyTorch {records[0]["torch_version"]}, CUDA {records[0]["cuda_version"]}. '
              'Скрипт: `python -m lab23.parity_check`. Данные: `device_parity.csv`.', '', '']
    updated = report[:start] + '\n'.join(lines) + report[end:]
    csv_keys = ('mode', 'run_id', 'device', 'status', 'max_abs_diff', 'tolerance',
                'model_run_id', 'prediction_disagreement', 'test_rows')
    write_csv(ROOT / 'device_parity.csv', [{k: r[k] for k in csv_keys} for r in records])
    dump_json(ROOT / 'device_parity_details.json', records)
    original_results['post_training_parity'] = records
    dump_json(ROOT / 'run_results.json', original_results)
    (ROOT / 'lab3_report.md').write_text(updated, encoding='utf-8')
    for name in ('device_parity.csv', 'device_parity_details.json', 'run_results.json', 'lab3_report.md'):
        path = ROOT / name
        manifest[name] = {'sha256': sha256(path), 'bytes': path.stat().st_size}
    dump_json(ROOT / 'artifacts_manifest.json', manifest)


def main():
    if not torch.cuda.is_available():
        raise SystemExit('CUDA NOT_AVAILABLE: install CUDA-enabled PyTorch first')
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    manifest = read_json(ROOT / 'artifacts_manifest.json')
    for name, entry in manifest.items():
        check_file(ROOT / name, entry)
    split = read_json(ROOT / 'split_manifest.json')
    original_results = read_json(ROOT / 'run_results.json')
    report = (ROOT / 'lab3_report.md').read_text(encoding='utf-8')
    # Check that the report section can be located before executing any experiments.
    if '| Режим | Устройство | Max abs Δ logits | Допуск | Вердикт |' not in report:
        raise SystemExit('Unexpected report format; no files changed')
    if '## 6. Сравнение с ЛР2' not in report:
        raise SystemExit('Unexpected report format; no files changed')
    print(f'GPU: {torch.cuda.get_device_name(0)}; torch={torch.__version__}; CUDA={torch.version.cuda}')
    records = []
    for mode, name in [('full', 'dl_model.pt'), ('chunks', 'dl_model_chunks.pt')]:
        original = next(r for r in original_results['final'] if r['mode'] == mode)
        records.append(measure(mode, ROOT / name, original, split))
    update_reports(records, manifest, original_results, report)
    print('Updated LAB3 parity report and artifact manifest. Original training runs unchanged.')
    if any(r['status'] != 'PASS' for r in records):
        raise SystemExit('FAIL: numerical parity outside the declared tolerance; results recorded')
    print('CPU/GPU PARITY: PASS')


if __name__ == '__main__':
    main()
