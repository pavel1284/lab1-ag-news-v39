# ЛР4. Валидатор новостей — AG News, вариант 39

Выполняй после ЛР3, в том же репозитории. Сверяются SHA256 исходных данных, модель ЛР2 и разбиение. Обучаются статистики валидатора в full/chunks, измеряется память и проверяются нормальные/чужеродные входы. Классификатор ЛР2 не переобучается.

## 1. Открой проект и распакуй архив

В PyCharm открой существующую папку `lab1_ag_news_v39`. В Terminal (PowerShell) проверь, что ты в корне репозитория и активна прежняя .venv. Не создавай новый Git-репозиторий. Перед распаковкой сохрани предыдущую работу и сделай резервную копию локальных reports и mlruns.

```powershell
cd "C:\Users\pavel\Desktop\питон 1 лаба\lab1_ag_news_v39"
git status --short
git branch --show-current
Expand-Archive -LiteralPath "$env:USERPROFILE\Downloads\AG_News_v39_LAB4.zip" -DestinationPath "." -Force
```

Если ZIP скачан в другое место, укажи его фактический путь. Если терминал уже в корне проекта, cd не требуется. Если предыдущая работа не закоммичена, сначала заверши её. Можно остаться в текущей ветке; `git push -u origin HEAD` отправит именно её. Не переключайся на старую main без новых работ.

## 2. Зависимости и тесты

```powershell
python -m pip install -r requirements-labs23.txt
python -m lab1.hashes verify
python -m pytest -q lab4/tests
```

Не переходи к следующему шагу при ошибке. Проверка данных должна быть MATCH, тесты — passed. Если отсутствуют локальные модели или данные предыдущих работ, восстанови их из своего архива. CUDA для этих запусков не требуется.

## 3. Сохрани код в Git ДО эксперимента

Это необходимо для корректного хеша коммита в отчёте. Следующая строка защищает SHA256 отчётных файлов от преобразования CRLF/LF.

```powershell
if (-not (Select-String -Path .gitattributes -SimpleMatch "reports/LAB4/** -text !eol" -Quiet)) { Add-Content -Path .gitattributes -Value "`nreports/LAB4/** -text !eol" }
git add lab4 configs/lab4.yaml README_LAB4.md reports/LAB4/README.md .github/workflows/lab4.yml .gitattributes scripts/package_lab4.py
git commit -m "feat: implement LAB4 variant 39"
git log -1 --oneline
```

Если коммит блокирует pre-commit, исправь указанную проблему, не используй --no-verify. Не добавляй целиком .venv, data/raw, .cache или mlruns.

## 4. Выполни эксперимент

```powershell
$env:MLFLOW_ALLOW_FILE_STORE = "true"
python -m lab4.run --author "Кузьмин Павел"
```

Результаты записываются в `reports/LAB4`; MLflow — в локальную папку `mlruns`. Дождись завершения команды. Не редактируй измеренные числа.

## 5. Проверь результаты

```powershell
Get-Content reports/LAB4/verdict.json -Encoding UTF8
Get-Content reports/LAB4/validator_metrics.csv -Encoding UTF8
Get-Content reports/LAB4/memory_compare.csv -Encoding UTF8
Get-Content reports/LAB4/reproducibility.json -Encoding UTF8
```

Открой `reports/LAB4/lab4_report.md` в PyCharm. Если есть FAIL — это фактический результат, проверь причину и повтори исправленный эксперимент. Не меняй FAIL на PASS вручную. Полное выполнение методички подтверждается только реальными измерениями.

## 6. Демонстрация для защиты

```powershell
python -m lab4.demo --text "The football team won the championship after a difficult match in London on Sunday, the coach told reporters."
python -m lab4.demo --text "123456789 987654321 777777777 888888888 999999999 123456789"
```
Покажи решение ACCEPT/REJECT и таблицу метрик.

## 7. Публикация и архив для преподавателя

После проверки сохрани отчёт и метрики. Файлы больше лимита pre-commit остаются локально и попадают в архив через сборщик.

```powershell
git add reports/LAB4
git commit -m "results: LAB4 variant 39"
git push -u origin HEAD
python scripts/package_lab4.py
```

Архив появится в родительской папке: `lab1_lab2_lab3_lab4_v39_submission.zip`. Проверь GitHub Actions и, если по курсу требуется, создай PR и после зелёных проверок объедини свою ветку. Архив включает локальные проверенные артефакты и MLflow, без исходного датасета и виртуальной среды.

Сдача: архив, ссылка на репозиторий/коммит с ЛР4, `lab4_report.md`, демонстрация по требованиям преподавателя, рецензия и собственный критический комментарий. Укажи в чек-листе использование ChatGPT для подготовки кода, не приписывай себе не выполненные измерения.
