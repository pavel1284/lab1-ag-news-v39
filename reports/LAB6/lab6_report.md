# Лабораторная работа №6. AG News, вариант 39

Автор: Кузьмин Павел
Дата UTC: 2026-12-14T06:56:09.918398+00:00
Коммит кода: `b9d2e89b69b555b8cd992814579aa006ea3fd23b`
MLflow run ID: `08fd39b264c7419eb8ff1294ce84790a`
SHA256 исходных данных:
- data/raw/train.csv: `aa1eacef4c2c14b4d79ce593be6460b6bd25da42b08cbf78f84f4e9d1bcd444a`
- data/raw/test.csv: `7f524a9977e1849efd8ba1c671a1d6dfa6c841026b62a4fb86b3a85d7ea41240`

Конфигурация:
```json
{
  "host": "127.0.0.1",
  "port": 8766,
  "monitor_port": 8767,
  "seed": 39,
  "requests_per_endpoint": 100,
  "workers": 2,
  "max_batch": 64,
  "max_text_length": 100000,
  "allow_faults": false,
  "runtime": ".cache\\lab6\\runtime",
  "ml_path": "reports\\LAB2\\ml_model.joblib",
  "dl_path": "reports\\LAB3\\dl_model.pt",
  "validator_path": "reports\\LAB4\\validator_params.npz",
  "min_success": 0.999
}
```

## API
GET /health — статус; POST /predict {text: str} — класс или явный отказ; GET /metrics — счётчики; GET /models — реестр; POST /promote {version: str} — активация; POST /rollback — предыдущая версия. Ошибки схемы 422. Ошибки загрузки 409. Отказ валидатора является штатным ответом 200 с accepted=false. Пробный DL загружается до атомарной смены указателя; текущие запросы используют старый снимок модели. Валидатор ЛР4 проверяет входы обеих моделей по исходному SVM, не является калибровкой DL.

## Контракты
| case | expected | actual | status | run_id |
| --- | --- | --- | --- | --- |
| valid | 200 | 200 | PASS | 08fd39b264c7419eb8ff1294ce84790a |
| missing | 422 | 422 | PASS | 08fd39b264c7419eb8ff1294ce84790a |
| wrong_type | 422 | 422 | PASS | 08fd39b264c7419eb8ff1294ce84790a |
| blank | 422 | 422 | PASS | 08fd39b264c7419eb8ff1294ce84790a |
| too_long | 422 | 422 | PASS | 08fd39b264c7419eb8ff1294ce84790a |
| corrupt_sha | 409 + unchanged | 409, ml-v1 -> ml-v1 | PASS | 08fd39b264c7419eb8ff1294ce84790a |
| rollback_version | ml-v1 | ml-v1 | PASS | 08fd39b264c7419eb8ff1294ce84790a |
| both_versions_under_load | ml-v1, dl-v2 | dl-v2,ml-v1 | PASS | 08fd39b264c7419eb8ff1294ce84790a |

## Нагрузка и переключение
| endpoint | sent | ok | lost | success_rate | p50_ms | p95_ms | p99_ms | run_id |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| /health | 100 | 100 | 0 | 1 | 1.8394 | 2.27316 | 2.47704 | 08fd39b264c7419eb8ff1294ce84790a |
| /metrics | 100 | 100 | 0 | 1 | 2.1394 | 2.44539 | 2.66716 | 08fd39b264c7419eb8ff1294ce84790a |
| /models | 100 | 100 | 0 | 1 | 2.66875 | 3.01676 | 3.24248 | 08fd39b264c7419eb8ff1294ce84790a |
| /promote | 100 | 100 | 0 | 1 | 14.1359 | 16.8435 | 18.7417 | 08fd39b264c7419eb8ff1294ce84790a |
| /rollback | 100 | 100 | 0 | 1 | 9.06085 | 10.2354 | 12.0315 | 08fd39b264c7419eb8ff1294ce84790a |
| /predict_under_switch | 1000 | 1000 | 0 | 1 | 8.07695 | 11.1609 | 12.9239 | 08fd39b264c7419eb8ff1294ce84790a |

## Базовые задержки (HTTP, мс)
| version | sent | ok | lost | success_rate | p50_ms | p95_ms | p99_ms | run_id |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ml-v1 | 100 | 100 | 0 | 1 | 7.2909 | 7.79841 | 8.62079 | 08fd39b264c7419eb8ff1294ce84790a |
| dl-v2 | 100 | 100 | 0 | 1 | 5.77815 | 6.48249 | 7.01198 | 08fd39b264c7419eb8ff1294ce84790a |

## Мониторинг
![Снимки](monitor.png)
Отдельный HTTP-процесс, лог monitor.jsonl.

## Выводы
{'contracts': 'PASS', 'load': 'PASS', 'switch': 'PASS'}
Реестр и история переключений: registry.json.
