# Лабораторная работа №4. Модель-валидатор (вариант 39)

**Автор:** Кузьмин Павел
**Дата:** 2026-12-14T06:17:51.592632+00:00
**Коммит исходного кода:** `964337079def3719feee435ac1e619588a508c6d`
**SHA256 конфигурации:** `d014680552e612bf06f2ce9709fc7d7f5005d08a047061ae525c785ad17a6b2d`
**SHA256 рабочей ML-модели:** `40931bb0f8fb62df293d098f4c1175c627443fb4019df783cce7911c6d5fce9b`
**Режим:** AG News

## 1. Цель и исходные данные

Проверить применимость новостного текста к модели ЛР2 и достоверность предсказания. Используется замороженная модель TF-IDF + линейный SVM. Обучение классификатора не повторяется.

| Файл | Строк | SHA256 |
|---|---:|---|
| train.csv | 120000 | `aa1eacef4c2c14b4d79ce593be6460b6bd25da42b08cbf78f84f4e9d1bcd444a` |
| test.csv | 7600 | `7f524a9977e1849efd8ba1c671a1d6dfa6c841026b62a4fb86b3a85d7ea41240` |
| train (derived) | 96000 | `0d5021b0a757df1a7bd553bde9d85b69d3ae4682b904d2c06e4629ba573bb8a2` |
| val (derived) | 24000 | `cb20cf1a11d431da50b9d38803ac738fd46c2e83aef804c4f1880110ca828949` |

Источник: `split_manifest.json`, `run_environment.json`.

## 2. Схема настроек и правило отказа

```json
{
  "variant": 39,
  "seed": 39,
  "data_dir": "data\\raw",
  "manifest": "reports\\LAB1\\hash_manifest.json",
  "model_path": "reports\\LAB2\\ml_model.joblib",
  "chunk_size": 1024,
  "validation_fraction": 0.2,
  "feature_bins": 16,
  "rare_idf": 9.0,
  "std_floor": 0.02,
  "distance_tail": 0.02,
  "margin_tail": 0.02,
  "max_false_rejection": 0.05,
  "min_ood_recall": 0.9,
  "negative_per_kind": 250,
  "stats_tolerance": 1e-08,
  "memory_tolerance_mib": 32.0
}
```

Признаки: log_token_count, unique_ratio, mean_token_length, digit_ratio, letter_ratio, rare_token_mass, hash_frequency_0, hash_frequency_1, hash_frequency_2, hash_frequency_3, hash_frequency_4, hash_frequency_5, hash_frequency_6, hash_frequency_7, hash_frequency_8, hash_frequency_9, hash_frequency_10, hash_frequency_11, hash_frequency_12, hash_frequency_13, hash_frequency_14, hash_frequency_15.

На train отдельно по классам накапливаются N, сумма и сумма квадратов признаков. Из них определяются средние и диагональные дисперсии. Стандартное отклонение ограничено снизу.

Расстояние D = min по классам от max по признакам |x − mean| / std. Чем больше D, тем дальше текст от обучающего распределения.

Margin M — разница между двумя наибольшими decision scores SVM (не вероятность). Пороги D_limit и M_limit — квантили только validation; scale — std margin на validation.

Итоговый score = max(D / D_limit, 1 + (M_limit − M) / scale). Отказ при score > 1, иначе вход принят. Test не участвует в обучении или подборе порогов.

Полный режим хранит train и матрицу признаков в памяти; чанковый режим — только текущую порцию и массивы статистик фиксированного размера. В обоих режимах порядок и размер батчей одинаковы.

## 3. Метрики отказа на отложенной выборке

До прогона объявлены пороги: recall отказа ≥ 0.90; доля ложных отказов ≤ 0.05.

Положительный класс — намеренно чужеродный вход (OOD), отрицательный — исходный test AG News. Precision/Recall отказа рассчитываются по бинарным решениям, ROC-AUC — по непрерывному score. Precision зависит от соотношения OOD и ID в проверочной смеси.

| Метрика | full | chunks |
|---|---:|---:|
| rejection_precision | 0.775194 | 0.775194 |
| rejection_recall | 1 | 1 |
| false_rejection_rate | 0.0381579 | 0.0381579 |
| roc_auc | 1 | 1 |
| id_rows | 7600 | 7600 |
| ood_rows | 1000 | 1000 |
| false_rejections | 290 | 290 |
| missed_ood | 0 | 0 |

| Режим | Порог расстояния | Порог margin | MLflow run ID |
|---|---:|---:|---|
| full | 4.14625 | 0.167101 | 23cd30e12a0b4f6aa93a6d4e720d8300 |
| chunks | 4.14625 | 0.167101 | 6d17ffd80d744aa0b372c408b938f29e |

Источник: `validator_metrics.csv`; данные прогонов MLflow локально в mlruns/.

## 4. Сравнение режимов и масштабируемость

Изолированный процесс на режим. RSS измеряется с шагом 10 мс. Время и память охватывают оценивание статистик train и калибровку validation; загрузка замороженного SVM и итоговая оценка test исключены из замера.

| Режим | Секунды | Пик RSS, MiB | Прирост RSS, MiB | Run ID |
|---|---:|---:|---:|---|
| full | 23.188 | 307.336 | 69.051 | 23cd30e12a0b4f6aa93a6d4e720d8300 |
| chunks | 23.133 | 242.500 | 5.750 | 6d17ffd80d744aa0b372c408b938f29e |

| Объём train | Время, с | Пик RSS, MiB | Прирост RSS, MiB | Run ID |
|---:|---:|---:|---:|---|
| 96000 | 19.389 | 241.742 | 4.500 | 966c014a748a49d1af0b12a769408e90 |
| 192000 | 35.926 | 240.961 | 4.512 | 203f9e98cda74bf2be88cec3b7d6f5e0 |

Прирост дополнительной памяти при удвоенном логическом потоке: 0.0117188 MiB; допуск 32.0 MiB; PASS. При пробах меняется только число проходов по train.
Источники: `memory_compare.csv`, `memory_scaling.csv`.

## 5. Негативные контроли

Детерминированная подвыборка test по seed; четыре семейства повреждений: односимвольный вход, повтор текста 16 раз, случайные 12-буквенные токены, числовой шум. Каждый случай имеет ожидаемое и фактическое решение в `validator_negative.log`; принятый OOD отмечается FAIL, а не скрывается. Невалидная конфигурация отклоняется Pydantic.

| Режим | Тип OOD | Всего | Отказов | Принято | Recall |
|---|---|---:|---:|---:|---:|
| full | numeric_noise | 250 | 250 | 0 | 1.0000 |
| full | repeated_text | 250 | 250 | 0 | 1.0000 |
| full | too_short | 250 | 250 | 0 | 1.0000 |
| full | unknown_vocabulary | 250 | 250 | 0 | 1.0000 |
| chunks | numeric_noise | 250 | 250 | 0 | 1.0000 |
| chunks | repeated_text | 250 | 250 | 0 | 1.0000 |
| chunks | too_short | 250 | 250 | 0 | 1.0000 |
| chunks | unknown_vocabulary | 250 | 250 | 0 | 1.0000 |

Пороговые критерии: PASS; все негативные контроли: PASS. См. `config_negative_test.log` и `verdict.json`.

## 6. Воспроизводимость и сохранение

| Статистика | Максимальное абсолютное расхождение full/chunks |
|---|---:|
| counts | 0 |
| mean | 0 |
| variance | 0 |
| std | 0 |
| distance_limit | 0 |
| margin_limit | 0 |
| margin_scale | 0 |

Max Δ score = 0; доля различающихся решений = 0; допуск 1e-08; PASS.

Повтор загрузки NPZ и вычисления score проверен с точным совпадением.

- `validator_params.npz`: SHA256 `0cdf0c3e077623a2d2221334a6d7634b3cccc56e7880462eb311325db23c65b5`; run `23cd30e12a0b4f6aa93a6d4e720d8300`; reload PASS.
- `validator_params_chunks.npz`: SHA256 `0cdf0c3e077623a2d2221334a6d7634b3cccc56e7880462eb311325db23c65b5`; run `6d17ffd80d744aa0b372c408b938f29e`; reload PASS.

## 7. Выводы

1. Recall отказа full/chunks = 1.0000/1.0000; ложные отказы = 0.0382/0.0382.
2. Совпадение статистик и решений: PASS.
3. Масштабирование памяти: PASS; отдельные OOD-контроли: PASS.
4. Ограничения: синтетические искажения не покрывают все возможные чужеродные новости. Валидатор не гарантирует фактологическую правильность текста или метки; перевёрнутую метку без изменения входа выявить только из текста невозможно. Margin не является калиброванной вероятностью.

Все числа получены скриптом `python -m lab4.run` и связаны с run ID и таблицами выше.
