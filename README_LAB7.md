# ЛР7. Параллельная обработка и мониторинг дрейфа — AG News, вариант 39

Выполняй после ЛР6, в том же репозитории. Автоматически запускается сервис с /predict/batch, сравниваются joblib threading/loky, проверяются окна дрейфа и завершение отдельного рабочего процесса. Evidently создаёт HTML и JSON; при ошибке установки не меняй результаты вручную.

## 1. Открой проект и распакуй архив

В PyCharm открой существующую папку `lab1_ag_news_v39`. В Terminal (PowerShell) проверь, что ты в корне репозитория и активна прежняя .venv. Не создавай новый Git-репозиторий. Перед распаковкой сохрани предыдущую работу и сделай резервную копию локальных reports и mlruns.

```powershell
cd "C:\Users\pavel\Desktop\питон 1 лаба\lab1_ag_news_v39"
git status --short
git branch --show-current
Expand-Archive -LiteralPath "$env:USERPROFILE\Downloads\AG_News_v39_LAB7.zip" -DestinationPath "." -Force
```

Если ZIP скачан в другое место, укажи его фактический путь. Если терминал уже в корне проекта, cd не требуется. Если предыдущая работа не закоммичена, сначала заверши её. Можно остаться в текущей ветке; `git push -u origin HEAD` отправит именно её. Не переключайся на старую main без новых работ.

## 2. Зависимости и тесты

```powershell
python -m pip install -r requirements-lab7.txt
python -m lab1.hashes verify
python -m pytest -q lab7/tests
```

Не переходи к следующему шагу при ошибке. Проверка данных должна быть MATCH, тесты — passed. Если отсутствуют локальные модели или данные предыдущих работ, восстанови их из своего архива. CUDA для этих запусков не требуется.

## 3. Сохрани код в Git ДО эксперимента

Это необходимо для корректного хеша коммита в отчёте. Следующая строка защищает SHA256 отчётных файлов от преобразования CRLF/LF.

```powershell
if (-not (Select-String -Path .gitattributes -SimpleMatch "reports/LAB7/** -text !eol" -Quiet)) { Add-Content -Path .gitattributes -Value "`nreports/LAB7/** -text !eol" }
git add lab7 configs/lab7.yaml README_LAB7.md reports/LAB7/README.md .github/workflows/lab7.yml .gitattributes requirements-lab7.txt
git add reports/LAB7/.gitignore
git commit -m "feat: implement LAB7 variant 39"
git log -1 --oneline
```

Если коммит блокирует pre-commit, исправь указанную проблему, не используй --no-verify. Не добавляй целиком .venv, data/raw, .cache или mlruns.

## 4. Выполни эксперимент

```powershell
$env:MLFLOW_ALLOW_FILE_STORE = "true"
python -m lab7.run --author "Кузьмин Павел"
```

Результаты записываются в `reports/LAB7`; MLflow — в локальную папку `mlruns`. Дождись завершения команды. Не редактируй измеренные числа.

## 5. Проверь результаты

```powershell
Get-Content reports/LAB7/verdict.json -Encoding UTF8
Get-Content reports/LAB7/drift_metrics.csv -Encoding UTF8
Get-Content reports/LAB7/parallel_benchmark.csv -Encoding UTF8
Get-Content reports/LAB7/drift_drills.csv -Encoding UTF8
```

Открой `reports/LAB7/lab7_report.md` в PyCharm. Если есть FAIL — это фактический результат, проверь причину и повтори исправленный эксперимент. Не меняй FAIL на PASS вручную. Полное выполнение методички подтверждается только реальными измерениями.

## 6. Демонстрация для защиты

Запусти `python -m lab6.service --parallel`, открой `http://127.0.0.1:8766/docs`, проверь /predict/batch. Покажи таблицы скорости, дрейфа, Evidently HTML из reports/LAB7 и worker_fault.json. После демонстрации останови сервис Ctrl+C.

## 7. Публикация и архив для преподавателя

После проверки сохрани отчёт и метрики. Файлы больше лимита pre-commit остаются локально и попадают в архив через сборщик.

```powershell
python -m lab5.stage --lab 7
git commit -m "results: LAB7 variant 39"
git push -u origin HEAD
python -m lab5.evidence --lab 7
```

Архив появится в родительской папке: `LAB1_to_LAB7_AG_News_v39_submission.zip`. Проверь GitHub Actions и, если по курсу требуется, создай PR и после зелёных проверок объедини свою ветку. Архив включает локальные проверенные артефакты и MLflow, без исходного датасета и виртуальной среды.

Сдача: архив, ссылка на репозиторий/коммит с ЛР7, `lab7_report.md`, демонстрация по требованиям преподавателя, рецензия и собственный критический комментарий. Укажи в чек-листе использование ChatGPT для подготовки кода, не приписывай себе не выполненные измерения.
