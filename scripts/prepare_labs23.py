"""Append navigation and honest disclosure without replacing existing LAB1 files."""
from pathlib import Path


def append(path, marker, content):
    p = Path(path)
    if not p.is_file():
        raise SystemExit(f'Run from existing LAB1 repository root: {path} is missing')
    text = p.read_text(encoding='utf-8')
    if marker not in text:
        p.write_text(text.rstrip() + '\n\n' + content.strip() + '\n', encoding='utf-8')
        print(f'UPDATED {path}')
    else:
        print(f'ALREADY UPDATED {path}')


def main():
    append('README.md', '## ЛР2 и ЛР3', '''## ЛР2 и ЛР3

Продолжение варианта №39: ML (TF-IDF + линейный SVM) и DL (Embedding + Conv1D).
Инструкция запуска и сдачи: [README_LABS23.md](README_LABS23.md).
После выполнения: [ЛР2](reports/LAB2/lab2_report.md), [ЛР3](reports/LAB3/lab3_report.md).
Числа формируются только по реальному AG News; smoke-тесты не являются метриками датасета.''')
    append('defense_checklist.md', '## ЛР2 и ЛР3 — вариант 39', '''## ЛР2 и ЛР3 — вариант 39

| Пункт | Проверка |
|---|---|
| ЛР2: метрики, модель, хеш, конфигурация | reports/LAB2/artifacts_manifest.json |
| ЛР2: утечка, повтор, память | leakage_test.log, reproducibility.json, memory_scaling.csv |
| ЛР3: метрики, чекпоинт, кривые, память | reports/LAB3/artifacts_manifest.json |
| ЛР3: seed, повтор, CPU/CUDA, конфигурация | seed_negative.json, reproducibility.json, device_parity.csv |
| Проверка CI, ревью, скринкаст | студент проверяет после публикации |

Код, тесты, инструкции и генераторы отчётов ЛР2–ЛР3 подготовлены с помощью ChatGPT.
Метрики, SHA-256, журналы и MLflow ID формируются программой при запуске. Студент самостоятельно
проверяет результаты и записывает демонстрацию. Рецензия и личный комментарий оформляются по фактам запуска.''')


if __name__ == '__main__':
    main()
