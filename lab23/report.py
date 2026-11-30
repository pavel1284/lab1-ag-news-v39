"""Generate submission artifacts from actual worker outputs, never invented metrics."""
import csv
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from lab23.common import CLASSES, dump_json, sha256, write_csv


def fmt(value):
    return f'{float(value):.4f}'


def table_row(*values):
    return '| ' + ' | '.join(str(v) for v in values) + ' |'


def metric_index(result):
    return {m['metric']: m for m in result['metrics']}


def metric_cell(item):
    return f"{fmt(item['value'])} [{fmt(item['ci_low'])}; {fmt(item['ci_high'])}]"


def plot_confusion(result, out):
    matrix = result['confusion']
    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(matrix, cmap='Blues')
    for i, row in enumerate(matrix):
        for j, value in enumerate(row):
            ax.text(j, i, str(value), ha='center', va='center',
                    color='white' if value > max(max(r) for r in matrix)/2 else 'black')
    ax.set_xticks(range(4), CLASSES, rotation=20)
    ax.set_yticks(range(4), CLASSES)
    ax.set_xlabel('Predicted topic')
    ax.set_ylabel('True topic')
    ax.set_title(f"AG News: {result['mode']}")
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def plot_history(work, out):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for mode in ('full', 'chunks'):
        with (work / mode / 'history.csv').open(encoding='utf-8') as f:
            h = list(csv.DictReader(f))
        epoch = [int(x['epoch']) for x in h]
        for name, linestyle in [('train_loss', '-'), ('val_loss', '--')]:
            axes[0].plot(epoch, [float(x[name]) for x in h], linestyle, label=f'{mode} {name}')
        axes[1].plot(epoch, [float(x['val_macro_f1']) for x in h], label=mode)
    axes[0].set_ylabel('Cross entropy')
    axes[1].set_ylabel('Validation macro F1')
    for ax in axes:
        ax.set_xlabel('Epoch')
        ax.grid(alpha=.25)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def assemble(args, cfg, work, out, results, repeat, base, provenance, split, comparisons, tuning):
    lab = args.lab
    prefix = 'ml' if lab == 2 else 'dl'
    extension = 'joblib' if lab == 2 else 'pt'
    filename = f'{prefix}_model.{extension}'
    # Full model is the canonical deliverable, and streaming checkpoint is retained separately.
    for mode in ('full', 'chunks'):
        name = filename if mode == 'full' else f'{prefix}_model_chunks.{extension}'
        shutil.copy2(work / mode / filename, out / name)
    for r in results:
        if lab == 3:
            shutil.copy2(work / r['mode'] / 'history.csv', out / f"history_{r['mode']}.csv")
        plot_confusion(r, out / f"confusion_{r['mode']}.png")
    if lab == 3:
        plot_history(work, out / 'learning_curves.png')
    all_results = results + ([base] if base else []) + [repeat]
    records = [{'mode': r['name'], 'run_id': r['run_id'], **m} for r in all_results for m in r['metrics']]
    write_csv(out / f'{prefix}_metrics.csv', records)
    mem = [{'mode': r['mode'], 'run_id': r['run_id'], **r['memory']} for r in results]
    write_csv(out / 'memory_compare.csv', mem)
    confusion = [{'mode': r['mode'], 'run_id': r['run_id'], 'true': CLASSES[i], 'predicted': CLASSES[j], 'count': count}
                 for r in results for i, row in enumerate(r['confusion']) for j, count in enumerate(row)]
    write_csv(out / 'confusion.csv', confusion)
    if lab == 3:
        write_csv(out / 'device_parity.csv', [{'mode': r['mode'], 'run_id': r['run_id'], **r['parity']} for r in results])
    dump_json(out / 'run_results.json', {'final': results, 'repeat': repeat, 'tuning': tuning, 'baseline': base})
    lines = [f'# Лабораторная работа №{lab}. AG News: темы (вариант 39)', '',
             f"**Дата:** {provenance['date']}", f"**Автор:** {provenance['author']}",
             f"**Коммит исходного кода:** `{provenance['code_commit']}`",
             f"**SHA256 конфигурации:** `{provenance['config_sha256']}`",
             '**Среда и SHA256 файлов кода:** `run_environment.json`.',
             '**Статус:** ' + ('SMOKE, искусственный корпус; НЕ сдавать как AG News.' if args.smoke else 'Прогон AG News.'),
             '', '## 1. Цель и данные', '',
             'Классификация новостей по четырём темам. Сравнить полную загрузку и поток с ограниченной памятью.',
             'Источник: fancyzhx/ag_news; исходные CSV сверены с манифестом ЛР1.',
             'Разбиение исходного train стратифицировано с фиксированным зерном; test не участвовал в выборе параметров.',
             'Обучающие строки перемешаны детерминированно на диске (SQLite). Оба режима видят одинаковый порядок.',
             '', '| Файл | Строк | SHA-256 |', '|---|---:|---|']
    for name, item in split['raw'].items():
        lines.append(table_row(name, sum(item['counts'].values()), f"`{item['sha256']}`"))
    for name, item in split['split_counts'].items():
        lines.append(table_row(name+' (derived)', sum(item.values()), f"`{split['split_sha256'][name]}`"))
    lines += ['', 'Источник чисел: `split_manifest.json`; исходные и производные данные проверены до обучения.',
              '', '## 2. Настройки и методика', '', '```json', json.dumps(cfg.model_dump(mode='json'), indent=2), '```']
    if lab == 2:
        lines += ['', 'HashingVectorizer (фиксированная размерность, коллизии допустимы) → TF-IDF '
                  '(сглаженная IDF только на train) → SGDClassifier(loss=hinge), линейный SVM. '
                  'Это инкрементальный аналог линейного SVC: одинаковая модель и порядок обновлений в двух режимах.',
                  'В полном режиме все обучающие тексты и разреженная матрица находятся в RAM. '
                  'В чанках DF накапливается в векторе фиксированной длины, затем partial_fit выполняется порциями.',
                  'Подбор alpha по macro F1 на validation; при равенстве — первый кандидат. '
                  'После выбора alpha параметры заморожены, отдельный test используется только для оценки.', '',
                  '| alpha | validation macro F1 | MLflow run ID | Выбран |', '|---:|---:|---|---|']
        selected = results[0]['alpha']
        for t in tuning:
            lines.append(table_row(t['alpha'], fmt(t['validation']['macro_f1']), t['run_id'], t['alpha'] == selected))
        lines += ['', 'Наивный ориентир: фиксированные частоты классов train, argmax; при равенстве — первый класс.',
                  'PR-AUC определяется как Average Precision; ROC-AUC — one-vs-rest. Для SVM применены decision scores.']
    else:
        lines += ['', 'Архитектура: train-only словарь (частоты подсчитываются SQLite на диске), '
                  'индексы PAD=0 и UNK=1 → Embedding → Conv1d → ReLU → masked max pooling → Linear(4).',
                  'Оптимизатор Adam, CrossEntropyLoss, CPU float32. Early stopping по validation loss, '
                  'с восстановлением лучшего состояния. Детерминированные флаги включены; '
                  f'до предъявления метрик выбран допуск {cfg.metric_tolerance} по всем метрикам.',
                  f"Число обучаемых параметров: {results[0]['parameters']} (run `{results[0]['run_id']}`).",
                  'Полный Dataset хранит все записи; IterableDataset читает CSV с диска при каждом проходе. '
                  'DataLoader num_workers=0, одинаковые батчи, порядок и начальное состояние.',
                  'PR-AUC (Average Precision) и ROC-AUC OVR вычислены по logits соответствующих классов.',
                  '', '![Кривые обучения](learning_curves.png)',
                  f"Эпохи: full={results[0]['epochs']}, chunks={results[1]['epochs']}; "
                  "данные `history_full.csv` и `history_chunks.csv`."]
    lines += ['', '## 3. Метрики и доверительные интервалы', '',
              f'95% стратифицированный percentile bootstrap ({cfg.bootstrap_samples} повторов). '
              'Интервалы характеризуют неопределённость на фиксированном тесте, не вариативность обучения.',
              'Все значения взяты из CSV и MLflow. Раздельные PR/ROC, precision, recall и F1 по всем темам '
              'доступны в таблице метрик; редкий класс не выделяется, поскольку классы AG News сбалансированы.', '']
    display_results = results + ([base] if base else [])
    lines += [table_row('Метрика', *[r['mode'] for r in display_results]),
              table_row('---', *['---:' for _ in display_results])]
    indexes = [metric_index(r) for r in display_results]
    for metric in indexes[0]:
        lines.append(table_row(metric, *[metric_cell(index[metric]) for index in indexes]))
    lines += ['', '| Режим | MLflow run ID |', '|---|---|']
    for r in all_results:
        lines.append(table_row(r['name'], r['run_id']))
    lines += ['', '![Матрица ошибок full](confusion_full.png)', '', '![Матрица ошибок chunks](confusion_chunks.png)',
              '', 'Матрицы: `confusion.csv`. Проверяется тематическая неоднозначность, отмеченная в ЛР1.',
              '', '## 4. Память и время', '',
              'RSS процесса (MiB), опрос каждые 10 мс, отдельный процесс на прогон. '
              'Пик включает библиотечные аллокации; delta = peak − baseline. Время охватывает '
              'подготовку признаков, обучение, validation, test и сохранение/проверку модели, '
              'не включает bootstrap, MLflow и GPU-паритет. В памяти хранятся только метки и оценки '
              'фиксированных validation/test для расчёта метрик; проверка масштабирования относится к объёму train.', '',
              '| Режим | Пик RSS, MiB | Прирост RSS, MiB | Время, с | MLflow run ID |', '|---|---:|---:|---:|---|']
    for r in results:
        m = r['memory']
        lines.append(table_row(r['mode'], fmt(m['peak_rss_mib']), fmt(m['delta_rss_mib']), fmt(m['seconds']), r['run_id']))
    growth = comparisons['memory_scaling']
    lines += ['', 'Масштабирование потока: отдельные измерения на исходном и удвоенном файле train, один проход обучения, '
              'не используются для выбора модели. `memory_scaling.csv`.',
              f"Прирост delta RSS: {fmt(growth['delta_growth_mib'])} MiB; допуск {growth['tolerance_mib']} MiB; "
              f"вердикт {growth['status']}. При FAIL требуются дополнительные измерения/анализ.",
              '', '## 5. Воспроизводимость и негативные контроли', '',
              'Три невалидные конфигурации отклонены Pydantic (`config_negative_test.log`).',
              'Повтор с замороженными настройками выполняется отдельно, test не используется для подбора.',
              '| Сравнение | Max Δ метрики | Max Δ scores | Доля разных классов | Вердикт |', '|---|---:|---:|---:|---|']
    for name in ('full_vs_chunks', 'repeat_chunks'):
        r = comparisons[name]
        lines.append(table_row(name, fmt(r['max_metric_diff']), fmt(r['max_abs_score_diff']),
                               fmt(r['prediction_disagreement']), r['status']))
    if lab == 2:
        lines += ['', 'Ловушка утечки: попытка fit IDF на validation отклонена до вычисления статистик (`leakage_test.log`).']
    else:
        neg = json.loads((out / 'seed_negative.json').read_text(encoding='utf-8'))
        lines += ['', f"Два независимых прогона без фиксации RNG: {neg['status']}; "
                  f"max Δ logits={fmt(neg['max_abs_score_diff'])}; Δ macro F1={fmt(neg['val_macro_f1_delta'])}. "
                  'Возможное совпадение дискретной метрики не означает совпадение весов/логитов. `seed_negative.json`.', '',
                  '| Режим | Устройство | Max abs Δ logits | Допуск | Вердикт |', '|---|---|---:|---:|---|']
        for r in results:
            p = r['parity']
            lines.append(table_row(r['mode'], p['device'], p['max_abs_diff'], p['tolerance'], p['status']))
        lines += ['', 'NOT_AVAILABLE означает, что CUDA отсутствует. Такой паритет не считается подтверждённым. '
                  'Для проверки на машине с GPU повторить запуск в среде PyTorch с CUDA. `device_parity.csv`.',
                  '', '## 6. Сравнение с ЛР2', '']
        ml_csv = Path('reports/LAB2/ml_metrics.csv')
        if args.smoke:
            lines.append('SMOKE: официальное сравнение с ЛР2 не выполнялось.')
        elif ml_csv.exists():
            with ml_csv.open(encoding='utf-8') as f:
                ml_rows = list(csv.DictReader(f))
            lines += ['| Режим | Метрика | ML | DL | Δ DL − ML | ML run ID | DL run ID |', '|---|---|---:|---:|---:|---|---|']
            for r in results:
                dl_idx = metric_index(r)
                for key in ('accuracy', 'macro_f1', 'macro_pr_auc_ap', 'macro_roc_auc_ovr'):
                    ml = next(m for m in ml_rows if m['mode'] == r['mode'] and m['metric'] == key)
                    d = dl_idx[key]['value']
                    lines.append(table_row(r['mode'], key, fmt(ml['value']), fmt(d), fmt(d-float(ml['value'])),
                                           ml['run_id'], r['run_id']))
    lines += ['', '## Сохранение модели', '']
    for r in results:
        model_file = filename if r['mode'] == 'full' else f'{prefix}_model_chunks.{extension}'
        digest = sha256(out / model_file)
        assert digest == r['model_sha256']
        lines.append(f'- `{model_file}` — SHA256 `{digest}`, run `{r["run_id"]}`; загрузка и предсказание проверены.')
    full, chunks = [metric_index(r) for r in results]
    lines += ['', '## Выводы', '',
              f"1. Macro F1 full={fmt(full['macro_f1']['value'])}, chunks={fmt(chunks['macro_f1']['value'])}. "
              f"Сравнение: {comparisons['full_vs_chunks']['status']} при допуске {cfg.metric_tolerance}. "
              'Одинаковый порядок батчей и предобработка объясняют ожидаемое совпадение; '
              'при DIFFERENT требуется исследовать численное расхождение.',
              f"2. Пик RSS full={fmt(mem[0]['peak_rss_mib'])} MiB, chunks={fmt(mem[1]['peak_rss_mib'])} MiB; "
              f"время full={fmt(mem[0]['seconds'])} с, chunks={fmt(mem[1]['seconds'])} с (`memory_compare.csv`).",
              f"3. Повторный запуск: max Δ метрики={fmt(comparisons['repeat_chunks']['max_metric_diff'])}; "
              f"{comparisons['repeat_chunks']['status']} (`reproducibility.json`).",
              f"4. Full: Business→SciTech = {results[0]['confusion'][2][3]}, SciTech→Business = "
              f"{results[0]['confusion'][3][2]} ошибок (`confusion.csv`, run `{results[0]['run_id']}`). "
              'Проверяется тематическая неоднозначность; лексическая близость сама по себе не доказывает причину ошибок.',
              '', 'Все числовые результаты связаны с run ID и исходными файлами в этой папке. '
              'MLflow хранится локально в mlruns/; модели не добавляются в Git из-за лимита размера ЛР1.', '']
    (out / f'lab{lab}_report.md').write_text('\n'.join(lines), encoding='utf-8')
    manifest = {p.name: {'sha256': sha256(p), 'bytes': p.stat().st_size} for p in sorted(out.iterdir())
                if p.is_file() and p.name != 'artifacts_manifest.json' and not p.name.startswith('.')}
    dump_json(out / 'artifacts_manifest.json', manifest)
