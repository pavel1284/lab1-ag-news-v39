# Лабораторная работа №7. AG News, вариант 39

Автор: Кузьмин Павел
Дата UTC: 2026-12-14T07:22:24.453474+00:00
Коммит кода: `469562ce922c99de0464b7e526978b1d17ef6fa3`
MLflow run ID: `89cc4645481d4129a68987de1ad84e09`
SHA256 исходных данных:
- data/raw/train.csv: `aa1eacef4c2c14b4d79ce593be6460b6bd25da42b08cbf78f84f4e9d1bcd444a`
- data/raw/test.csv: `7f524a9977e1849efd8ba1c671a1d6dfa6c841026b62a4fb86b3a85d7ea41240`

Конфигурация:
```json
{
  "seed": 39,
  "window": 512,
  "step": 512,
  "threshold": 0.3,
  "max_detection_windows": 2,
  "max_false_alerts": 1,
  "workers": 4,
  "repeats": 3,
  "benchmark_requests": 20,
  "batch_size": 32,
  "service_config": "configs\\lab6.yaml",
  "generator_config": "configs\\lab5.yaml"
}
```

## Параллельная обработка
Joblib: threading и loky; один снимок версии на пакет, число исполнителей ограничено CPU. HTTP измеряется после 3 прогревочных пакетов, задержка p50/p95/p99 и пропускная способность в текстах/с. Пул процессов требует сериализации; потоки ограничены GIL и накладными расходами.

| workers | backend | repeat | batch_size | sent | ok | lost | success_rate | p50_ms | p95_ms | p99_ms | texts_per_second | run_id |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | threading | 1 | 32 | 20 | 20 | 0 | 1 | 16.5145 | 22.8285 | 23.3009 | 1824.84 | 89cc4645481d4129a68987de1ad84e09 |
| 1 | threading | 2 | 32 | 20 | 20 | 0 | 1 | 18.428 | 23.4006 | 25.9857 | 1715.64 | 89cc4645481d4129a68987de1ad84e09 |
| 1 | threading | 3 | 32 | 20 | 20 | 0 | 1 | 19.698 | 22.3639 | 22.4046 | 1725.5 | 89cc4645481d4129a68987de1ad84e09 |
| 4 | threading | 1 | 32 | 20 | 20 | 0 | 1 | 45.9828 | 50.3063 | 52.0999 | 702.551 | 89cc4645481d4129a68987de1ad84e09 |
| 4 | threading | 2 | 32 | 20 | 20 | 0 | 1 | 43.3475 | 47.8064 | 47.9462 | 749.473 | 89cc4645481d4129a68987de1ad84e09 |
| 4 | threading | 3 | 32 | 20 | 20 | 0 | 1 | 45.4536 | 50.6946 | 50.9598 | 713.33 | 89cc4645481d4129a68987de1ad84e09 |
| 4 | loky | 1 | 32 | 20 | 20 | 0 | 1 | 66.2222 | 68.7951 | 69.0073 | 487.995 | 89cc4645481d4129a68987de1ad84e09 |
| 4 | loky | 2 | 32 | 20 | 20 | 0 | 1 | 66.6429 | 70.7164 | 71.4494 | 478.229 | 89cc4645481d4129a68987de1ad84e09 |
| 4 | loky | 3 | 32 | 20 | 20 | 0 | 1 | 66.076 | 69.2021 | 70.3039 | 481.12 | 89cc4645481d4129a68987de1ad84e09 |

Среднее ускорение threading: 0.4112x (не гарантируется рост).

## Дрейф
Фиксированный референс синтетики similar, окна и шаг по конфигурации. PSI длины, средней длины слова, известной лексики; CSI класса предсказания. Evidently вычисляется независимо по каждому окну, JSON в evidently_windows.zip. Срабатывание при любой метрике >= порога; первые два окна чистые. Задержка измерена в строках.

| scenario | first_detection_after_rows | false_alerts | status | run_id |
| --- | --- | --- | --- | --- |
| clean | -1 | 0 | PASS | 89cc4645481d4129a68987de1ad84e09 |
| length | 512 | 0 | PASS | 89cc4645481d4129a68987de1ad84e09 |
| class_prior | 512 | 0 | PASS | 89cc4645481d4129a68987de1ad84e09 |
| vocabulary | 512 | 0 | PASS | 89cc4645481d4129a68987de1ad84e09 |

## Отказ исполнителя
{'status': 'PASS', 'worker_failure_observed': True, 'batch_code': 200, 'health_codes': [200, 200, 200], 'health_after': 200, 'events': [{'time': '2026-12-14T07:21:55.541306+00:00', 'event': 'worker_failed', 'detail': "TerminatedWorkerError('A worker process managed by the executor was unexpectedly terminated. This could be caused by a segmentation fault while calling the function or by an excessive memory usage causing the Operating System to kill the worker.\\n\\nDetailed tracebacks of the workers should have been printed to stderr in the executor process if faulthandler was not disabled.')"}]}

## Выводы
{'benchmark': 'PASS', 'drift': 'PASS', 'worker_fault': 'PASS'}
