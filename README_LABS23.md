# ЛР2 и ЛР3 — вариант 39 «AG News: темы»

Дополнение к `pavel1284/lab1-ag-news-v39`. Код ЛР1 не меняется. ЛР2 — классическая модель,
ЛР3 — нейросеть. Обе используют те же CSV (`text,label`), тот же seed=39 и исходный `test`.
Данные: `fancyzhx/ag_news`; raw-файлы не распространяются. Модель и результаты формируются
после реального запуска. Не заменяйте отсутствующие метрики цифрами smoke-тестов.

## 1. Установка в существующий репозиторий (Windows PowerShell)

Откройте корень проекта (там, где `README.md`, `lab1`, `configs`, `.git`).
До распаковки архива убедитесь, что локальная работа ЛР1 сохранена/закоммичена.
Извлеките файлы дополнения прямо в корень проекта, с сохранением вложенных папок,
включая `.github` и `.gitignore` внутри папок отчётов.

```powershell
.venv\Scripts\Activate.ps1
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-labs23.txt
python scripts/prepare_labs23.py
python -m pytest -q lab23/tests
```

При отсутствии `.venv`: `py -3.11 -m venv .venv` и затем активируйте.
Для GPU установите подходящую CUDA-сборку PyTorch вместо CPU (по инструкции pytorch.org).
Наличие CUDA проверяется автоматически. CPU-обучение в обоих режимах, GPU используется
только для проверки совпадения предсказаний float32. NOT_AVAILABLE в отчёте — не PASS.

## 2. Проверка исходного датасета

```powershell
python -m lab1.hashes verify
```

Требуется `VERDICT: MATCH` для `data/raw/train.csv` и `data/raw/test.csv`.
Если файлов нет, сначала скачайте их командой `python -m lab1.download`, затем сверяйте
с исходным манифестом ЛР1 из Git (если скачивание обновило манифест, сравните SHA-256 с Git).
При несовпадении хешей не подменяйте манифест: восстановите тот же датасет.
В исходном train 120000 строк (по 30000 на класс), test 7600 строк (по 1900 на класс).
Из train выделяются 20% для validation, 80% — train. Разбиение и хеши записываются.

## 3. Сохраните код в Git ДО обучения

```powershell
git switch -c feature/lab2-lab3
git add lab23 configs/lab2.yaml configs/lab3.yaml requirements-labs23.txt
git add .github/workflows/labs23.yml scripts/prepare_labs23.py scripts/package_labs23.py
git add README.md README_LABS23.md defense_checklist.md reports/LAB2 reports/LAB3
git commit -m "feat: implement LAB2 and LAB3 for AG News variant 39"
```

Коммит нужен для достоверной шапки отчётов. Не добавляйте `.cache`, `mlruns`, `data/raw`,
`.venv`, ZIP и бинарные модели в Git: это нарушает лимит файлов из ЛР1.

## 4. Реальные прогоны — последовательно

В параметре `--author` укажите собственные полные ФИО.

```powershell
python -m lab23.run --lab 2 --author "Кузьмин Павел"
python -m lab23.run --lab 3 --author "Кузьмин Павел"
```

Не используйте `--smoke` при сдаче. MLflow должен быть установлен. Ошибку не игнорируйте:
если одна команда завершилась с ошибкой, исправьте причину до запуска следующей.
ЛР3 проверяет, что разбиение и хеши данных идентичны ЛР2. Полное обучение (несколько
независимых прогонов) может быть ресурсоёмким; CPU-сборка не требует видеокарты.
Настройки: `configs/lab2.yaml`, `configs/lab3.yaml`. Меняйте только до финальных запусков;
для обеих работ сохраняйте одинаковые seed, validation_fraction и исходные данные.

ЛР2: HashingVectorizer → train-only TF-IDF → SGDClassifier(loss=hinge), инкрементальный
линейный SVM. Подбор alpha только по validation, в обоих режимах одна модель и порядок батчей.
ЛР3: словарь только train (SQLite), Embedding → Conv1d → ReLU → max pooling → Linear(4),
Adam, ранняя остановка по validation loss. Полная загрузка vs IterableDataset/DataLoader.

## 5. Отчёты и доказательства

| Артефакт | ЛР2 | ЛР3 |
|---|---|---|
| Отчёт | lab2_report.md | lab3_report.md |
| Метрики и 95% интервалы | ml_metrics.csv | dl_metrics.csv |
| Модель | ml_model.joblib | dl_model.pt |
| Модель чанкового режима | ml_model_chunks.joblib | dl_model_chunks.pt |
| Конфигурационные отказы | config_negative_test.log | config_negative_test.log |
| Отказ утечки / снятый seed | leakage_test.log | seed_negative.json |
| Память и время | memory_compare.csv | memory_compare.csv |
| Удвоенный объём train | memory_scaling.csv | memory_scaling.csv |
| Повтор | reproducibility.json | reproducibility.json |
| CPU/CUDA | — | device_parity.csv |
| Графики | confusion_*.png | confusion_*.png, learning_curves.png |
| Хеши | artifacts_manifest.json | artifacts_manifest.json |

Все файлы находятся в `reports/LAB2` и `reports/LAB3`. В отчётах есть run ID, числа,
ссылки на измерения, параметры и выводы. Проверяйте вердикты в `reproducibility.json`
и `device_parity.csv`: FAIL или DIFFERENT не является подтверждением. При отсутствии GPU
паритет остаётся непроверенным, укажите ограничение преподавателю или повторите с CUDA.

```powershell
$env:MLFLOW_ALLOW_FILE_STORE = "true"
mlflow ui --backend-store-uri ./mlruns
```

В браузере откройте `http://127.0.0.1:5000`. Эксперименты `lab2_ag_news_v39`, `lab3_ag_news_v39`.

Проверка модели на новой новости (из другого терминала, с активным venv):

```powershell
python -m lab23.demo --lab 2 --text "The football team won the championship match"
python -m lab23.demo --lab 3 --text "The stock market rose after the earnings report"
```

Скрипт проверяет SHA256 и выводит предсказанную тему. Значения decision scores не являются вероятностями.

## 6. Публикация результатов

```powershell
git add reports/LAB2
git commit -m "results: LAB2 metrics and reproducibility evidence"
git add reports/LAB3
git commit -m "results: LAB3 metrics and reproducibility evidence"
git push -u origin feature/lab2-lab3
```

Создайте Pull Request `feature/lab2-lab3` → `main` на GitHub, проверьте обе Actions,
пройдите ревью и выполните merge после проверки. Защита main требует настроек владельца.
Модели игнорируются из-за исходного лимита 1 MiB, но сохраняются в ZIP для преподавателя.

```powershell
python scripts/package_labs23.py
```

Архив создаётся рядом с папкой проекта: `lab1_lab2_lab3_v39_submission.zip`. В него входят
отслеживаемые файлы, настоящие отчёты, модели, манифесты и локальные MLflow-прогоны.
Сырые данные не включаются; восстановление через `lab1.download`. Убедитесь, что отчёты
появились в GitHub, модели есть в архиве и хеши совпадают.

## 7. Что показать в скринкасте (по 3–5 минут на работу)

**ЛР2:** откройте конфигурацию и `ml_metrics.csv`; покажите числа full/chunks и baseline,
`memory_compare.csv`, отказ утечки и трёх плохих настроек; в MLflow найдите ID из отчёта;
покажите `python -m lab23.demo --lab 2 ...`, совпадение хеша и тему новости.

**ЛР3:** покажите архитектуру и кривые, `dl_metrics.csv`, сравнение с ML, повтор и
`seed_negative.json`, паритет устройств, память на 1x/2x; найдите run ID в MLflow,
запустите `python -m lab23.demo --lab 3 ...`, покажите предсказание.

Отдельно приложите рецензию по приложению А задания и собственный критический комментарий
после реального запуска; не выдавайте шаблон или синтетическую проверку за готовую рецензию.

## 8. Быстрая проверка без реального датасета

```powershell
python -m lab23.run --lab 2 --smoke
python -m lab23.run --lab 3 --smoke
```

Фиктивный корпус только для проверки работы программы. Все результаты находятся в
`.cache/labs23_smoke/`, в `reports/LAB2` и `reports/LAB3` не копируются. MLflow отключён
только в явно заданном smoke-режиме. Официальное обучение всегда регистрируется в MLflow.
CI запускает тесты и оба smoke-прогона. Удалённый статус CI подтверждается только после push.
