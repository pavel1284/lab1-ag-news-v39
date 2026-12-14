# ЛР6. FastAPI: сервис моделей и переключение версий — AG News, вариант 39

Выполняй после ЛР5, в том же репозитории. Автоматически запускается локальный FastAPI-сервис и отдельный монитор, проверяются схемы, 100 запросов к endpoint, смена ML/DL и откат при нагрузке, отказ при порче копии модели. Порты 8766 и 8767 должны быть свободны.

## 1. Открой проект и распакуй архив

В PyCharm открой существующую папку `lab1_ag_news_v39`. В Terminal (PowerShell) проверь, что ты в корне репозитория и активна прежняя .venv. Не создавай новый Git-репозиторий. Перед распаковкой сохрани предыдущую работу и сделай резервную копию локальных reports и mlruns.

```powershell
cd "C:\Users\pavel\Desktop\питон 1 лаба\lab1_ag_news_v39"
git status --short
git branch --show-current
Expand-Archive -LiteralPath "$env:USERPROFILE\Downloads\AG_News_v39_LAB6.zip" -DestinationPath "." -Force
```

Если ZIP скачан в другое место, укажи его фактический путь. Если терминал уже в корне проекта, cd не требуется. Если предыдущая работа не закоммичена, сначала заверши её. Можно остаться в текущей ветке; `git push -u origin HEAD` отправит именно её. Не переключайся на старую main без новых работ.

## 2. Зависимости и тесты

```powershell
python -m pip install -r requirements-lab6.txt
python -m lab1.hashes verify
python -m pytest -q lab6/tests
```

Не переходи к следующему шагу при ошибке. Проверка данных должна быть MATCH, тесты — passed. Если отсутствуют локальные модели или данные предыдущих работ, восстанови их из своего архива. CUDA для этих запусков не требуется.

## 3. Сохрани код в Git ДО эксперимента

Это необходимо для корректного хеша коммита в отчёте. Следующая строка защищает SHA256 отчётных файлов от преобразования CRLF/LF.

```powershell
if (-not (Select-String -Path .gitattributes -SimpleMatch "reports/LAB6/** -text !eol" -Quiet)) { Add-Content -Path .gitattributes -Value "`nreports/LAB6/** -text !eol" }
git add lab6 configs/lab6.yaml README_LAB6.md reports/LAB6/README.md .github/workflows/lab6.yml .gitattributes requirements-lab6.txt
git add reports/LAB6/.gitignore
git commit -m "feat: implement LAB6 variant 39"
git log -1 --oneline
```

Если коммит блокирует pre-commit, исправь указанную проблему, не используй --no-verify. Не добавляй целиком .venv, data/raw, .cache или mlruns.

## 4. Выполни эксперимент

```powershell
$env:MLFLOW_ALLOW_FILE_STORE = "true"
python -m lab6.run --author "Кузьмин Павел"
```

Результаты записываются в `reports/LAB6`; MLflow — в локальную папку `mlruns`. Дождись завершения команды. Не редактируй измеренные числа.

## 5. Проверь результаты

```powershell
Get-Content reports/LAB6/verdict.json -Encoding UTF8
Get-Content reports/LAB6/service_load.csv -Encoding UTF8
Get-Content reports/LAB6/contract_cases.csv -Encoding UTF8
Get-Content reports/LAB6/registry.json -Encoding UTF8
```

Открой `reports/LAB6/lab6_report.md` в PyCharm. Если есть FAIL — это фактический результат, проверь причину и повтори исправленный эксперимент. Не меняй FAIL на PASS вручную. Полное выполнение методички подтверждается только реальными измерениями.

## 6. Демонстрация для защиты

В одном терминале запусти `python -m lab6.service`, открой `http://127.0.0.1:8766/docs`. Покажи GET /health, POST /predict (тело с полем text), /models, /promote и /rollback. При желании в другом терминале запусти `python -m lab6.monitor` и открой `http://127.0.0.1:8767/docs`. После демонстрации останови оба процесса Ctrl+C. Покажи результаты нагрузки из отчёта.

## 7. Публикация и архив для преподавателя

После проверки сохрани отчёт и метрики. Файлы больше лимита pre-commit остаются локально и попадают в архив через сборщик.

```powershell
python -m lab5.stage --lab 6
git commit -m "results: LAB6 variant 39"
git push -u origin HEAD
python -m lab5.evidence --lab 6
```

Архив появится в родительской папке: `LAB1_to_LAB6_AG_News_v39_submission.zip`. Проверь GitHub Actions и, если по курсу требуется, создай PR и после зелёных проверок объедини свою ветку. Архив включает локальные проверенные артефакты и MLflow, без исходного датасета и виртуальной среды.

Сдача: архив, ссылка на репозиторий/коммит с ЛР6, `lab6_report.md`, демонстрация по требованиям преподавателя, рецензия и собственный критический комментарий. Укажи в чек-листе использование ChatGPT для подготовки кода, не приписывай себе не выполненные измерения.
