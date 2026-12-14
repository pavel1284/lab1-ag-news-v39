# Лабораторная работа №5. AG News, вариант 39

Автор: Кузьмин Павел
Дата UTC: 2026-12-14T06:34:31.536046+00:00
Коммит кода: `32c994e646c074185b8712e01005a88de86c10f4`
MLflow run ID: `0fe5ceab8c87485c8f3cefa663da0316`
SHA256 исходных данных:
- data/raw/train.csv: `aa1eacef4c2c14b4d79ce593be6460b6bd25da42b08cbf78f84f4e9d1bcd444a`
- data/raw/test.csv: `7f524a9977e1849efd8ba1c671a1d6dfa6c841026b62a4fb86b3a85d7ea41240`

Конфигурация:
```json
{
  "variant": 39,
  "mode": "similar",
  "seed": 39,
  "volume": 12000,
  "length_scale": 1.0,
  "vocabulary_shift": 0.0,
  "label_flip": 0.0,
  "class_weights": [
    0.25,
    0.25,
    0.25,
    0.25
  ],
  "token_replace": 0.04,
  "max_vocab": 1500,
  "source": ".cache\\labs23\\lab2\\work\\train.csv"
}
```

## Методика
Похожие тексты: классовый бутстрэп и мультиномиальная замена токенов. Случайные: шумовые слова. Ручки: длина, доли классов, словарь, переворот меток; сезонность не применима к P3. Референс — выборка train; тест не использован при генерации. KS/PSI рассчитаны по длинам, частотным массам и другим признакам; для label PSI использует категории.

| mode | feature | real_mean | synthetic_mean | psi | ks | status | run_id |
| --- | --- | --- | --- | --- | --- | --- | --- |
| similar | length | 37.4858 | 37.6505 | 0.000788873 | 0.0101667 | PASS | e92ea38d914045f0b3d3b8f01d6aab22 |
| similar | word_length | 5.07892 | 5.05363 | 0.00448369 | 0.0318333 | PASS | e92ea38d914045f0b3d3b8f01d6aab22 |
| similar | unique_ratio | 0.837116 | 0.842072 | 0.00770772 | 0.0328333 | PASS | e92ea38d914045f0b3d3b8f01d6aab22 |
| similar | known_mass | 0.815485 | 0.821853 | 0.00578538 | 0.0279167 | PASS | e92ea38d914045f0b3d3b8f01d6aab22 |
| similar | noise_mass | 3.98148e-06 | 0 | 0.000268234 | 0.000166667 | PASS | e92ea38d914045f0b3d3b8f01d6aab22 |
| similar | digit_ratio | 0.0117606 | 0.0120953 | 0.00111666 | 0.0165833 | PASS | e92ea38d914045f0b3d3b8f01d6aab22 |
| similar | label | 1.498 | 1.4905 | 0.000242074 | 0.00541667 | PASS | e92ea38d914045f0b3d3b8f01d6aab22 |
| random | length | 37.4858 | 62.2307 | 1.89305 | 0.52675 | PASS | 53d1bda5976647c9858dc69a23db30ff |
| random | word_length | 5.07892 | 13.0006 | 9.07352 | 1 | PASS | 53d1bda5976647c9858dc69a23db30ff |
| random | unique_ratio | 0.837116 | 1 | 9.04289 | 0.984833 | PASS | 53d1bda5976647c9858dc69a23db30ff |
| random | known_mass | 0.815485 | 0 | 9.10159 | 1 | PASS | 53d1bda5976647c9858dc69a23db30ff |
| random | noise_mass | 3.98148e-06 | 1 | 18.5567 | 1 | PASS | 53d1bda5976647c9858dc69a23db30ff |
| random | digit_ratio | 0.0117606 | 0 | 4.23976 | 0.580333 | PASS | 53d1bda5976647c9858dc69a23db30ff |
| random | label | 1.498 | 1.4905 | 0.000242074 | 0.00541667 | FAIL | 53d1bda5976647c9858dc69a23db30ff |

Доли успешных признаков: {'similar': 1.0, 'random': 0.8571428571428571}
Пороги: similar ≥ 0.8 при PSI или KS ≤ 0.1; random ≥ 0.5 при PSI ≥ 0.2.
Неизменившиеся доли классов у случайного режима ожидаемы: исходные class_weights одинаковы.

## Воспроизводимость
| mode | sha256 | repeat_sha256 | rows | status |
| --- | --- | --- | --- | --- |
| similar | 51fdbfded2c5ef1da6f705dfa17c0a6aa6bee5da6fb67c1d5dc8544224c58344 | 51fdbfded2c5ef1da6f705dfa17c0a6aa6bee5da6fb67c1d5dc8544224c58344 | 12000 | PASS |
| random | cfc65affc54957cee6d167a3618be3043fca9620cc109877038415be7350e8c3 | cfc65affc54957cee6d167a3618be3043fca9620cc109877038415be7350e8c3 | 12000 | PASS |

## Покрытие и негативные проверки
```text
............                                                             [100%]
=============================== tests coverage ================================
_______________ coverage: platform win32, python 3.14.7-final-0 _______________

Name                Stmts   Miss  Cover   Missing
-------------------------------------------------
lab5\generator.py     122      2    98%   62, 93
-------------------------------------------------
TOTAL                 122      2    98%
Required test coverage of 80% reached. Total coverage: 98.36%
12 passed in 4.09s

```

## Выводы
{'similar': 'PASS', 'random': 'PASS', 'reproducibility': 'PASS', 'tests': 'PASS'}
Прогоны: e92ea38d914045f0b3d3b8f01d6aab22, 53d1bda5976647c9858dc69a23db30ff
