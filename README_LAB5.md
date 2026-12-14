# ЛР5. Генератор синтетических новостей — AG News, вариант 39

Выполняй после ЛР4, в том же репозитории. Создаются похожие и случайные тексты, сравниваются PSI/KS, проверяются хеши повторной генерации и покрытие тестами. Не удаляй .cache/lab5/similar.csv: он нужен ЛР6.

## 1. Открой проект и распакуй архив

В PyCharm открой существующую папку `lab1_ag_news_v39`. В Terminal (PowerShell) проверь, что ты в корне репозитория и активна прежняя .venv. Не создавай новый Git-репозиторий. Перед распаковкой сохрани предыдущую работу и сделай резервную копию локальных reports и mlruns.

```powershell
cd "C:\Users\pavel\Desktop\питон 1 лаба\lab1_ag_news_v39"
git status --short
git branch --show-current
Expand-Archive -LiteralPath "$env:USERPROFILE\Downloads\AG_News_v39_LAB5.zip" -DestinationPath "." -Force
```

Если ZIP скачан в другое место, укажи его фактический путь. Если терминал уже в корне проекта, cd не требуется. Если предыдущая работа не закоммичена, сначала заверши её. Можно остаться в текущей ветке; `git push -u origin HEAD` отправит именно её. Не переключайся на старую main без новых работ.

## 2. Зависимости и тесты

```powershell
python -m pip install -r requirements-lab5.txt
python -m lab1.hashes verify
python -m pytest -q lab5/tests
```

Не переходи к следующему шагу при ошибке. Проверка данных должна быть MATCH, тесты — passed. Если отсутствуют локальные модели или данные предыдущих работ, восстанови их из своего архива. CUDA для этих запусков не требуется.

## 3. Сохрани код в Git ДО эксперимента

Это необходимо для корректного хеша коммита в отчёте. Следующая строка защищает SHA256 отчётных файлов от преобразования CRLF/LF.

```powershell
if (-not (Select-String -Path .gitattributes -SimpleMatch "reports/LAB5/** -text !eol" -Quiet)) { Add-Content -Path .gitattributes -Value "`nreports/LAB5/** -text !eol" }
git add lab5 configs/lab5.yaml README_LAB5.md reports/LAB5/README.md .github/workflows/lab5.yml .gitattributes requirements-lab5.txt
git add reports/LAB5/.gitignore
git commit -m "feat: implement LAB5 variant 39"
git log -1 --oneline
```

Если коммит блокирует pre-commit, исправь указанную проблему, не используй --no-verify. Не добавляй целиком .venv, data/raw, .cache или mlruns.

## 4. Выполни эксперимент

```powershell
$env:MLFLOW_ALLOW_FILE_STORE = "true"
python -m lab5.run --author "Кузьмин Павел"
```

Результаты записываются в `reports/LAB5`; MLflow — в локальную папку `mlruns`. Дождись завершения команды. Не редактируй измеренные числа.

## 5. Проверь результаты

```powershell
Get-Content reports/LAB5/verdict.json -Encoding UTF8
Get-Content reports/LAB5/synthetic_metrics.csv -Encoding UTF8
Get-Content reports/LAB5/generation_hashes.json -Encoding UTF8
Get-Content reports/LAB5/generator_tests.log -Encoding UTF8
```

Открой `reports/LAB5/lab5_report.md` в PyCharm. Если есть FAIL — это фактический результат, проверь причину и повтори исправленный эксперимент. Не меняй FAIL на PASS вручную. Полное выполнение методички подтверждается только реальными измерениями.

## 6. Демонстрация для защиты

Покажи `generator_tests.log`, `synthetic_metrics.csv`, `generation_hashes.json`, а также несколько строк `.cache/lab5/similar.csv` и `.cache/lab5/random.csv`. Объясни отличие PSI от KS и почему одинаковый seed даёт один хеш.

## 7. Публикация и архив для преподавателя

После проверки сохрани отчёт и метрики. Файлы больше лимита pre-commit остаются локально и попадают в архив через сборщик.

```powershell
python -m lab5.stage --lab 5
git commit -m "results: LAB5 variant 39"
git push -u origin HEAD
python -m lab5.evidence --lab 5
```

Архив появится в родительской папке: `LAB1_to_LAB5_AG_News_v39_submission.zip`. Проверь GitHub Actions и, если по курсу требуется, создай PR и после зелёных проверок объедини свою ветку. Архив включает локальные проверенные артефакты и MLflow, без исходного датасета и виртуальной среды.

Сдача: архив, ссылка на репозиторий/коммит с ЛР5, `lab5_report.md`, демонстрация по требованиям преподавателя, рецензия и собственный критический комментарий. Укажи в чек-листе использование ChatGPT для подготовки кода, не приписывай себе не выполненные измерения.
