# NLP-анализ отзывов покупателей

Проект по варианту B курса «Машинное обучение»: анализ тональности и классификация отзывов по товарным категориям, извлечение именованных сущностей и краткое содержание текста.

## Постановка задачи

По англоязычному тексту отзыва требуется определить тональность (`negative`, `neutral`, `positive`) и категорию товара. Дополнительные компоненты извлекают именованные сущности и строят экстрактивное краткое содержание. Сценарий применения — первичная обработка потока отзывов для аналитика: группировка по категории и эмоциональной окраске с краткой карточкой сообщения.

Основная метрика — **F1-macro**: она усредняет F1 по классам, поэтому нейтральная метка не теряется на фоне полярных классов. Дополнительно сохраняются accuracy, weighted F1, precision и recall. Целевая переменная тональности получается из звёзд: 1–2 — отрицательные, 3 — нейтральные, 4–5 — положительные.

## Данные

Используется английский split Multilingual Amazon Reviews Corpus (MARC): 200 000 обучающих записей, 5 000 validation и 5 000 test. Записи включают текст, оценку 1–5 и категорию товара. Источник, версия, правила подготовки и условия использования описаны в [data/README.md](data/README.md).

Исходный corpus не коммитится. Для модели используется только `review_body`; оценка и категория являются целями, а идентификаторы и заголовок исключены из признаков. Восемь категорий для вспомогательной задачи выбираются по частотам только из train. Выбор модели делается на validation; test используется после выбора для единственной финальной оценки.

## Результаты

Последний запуск зафиксирован в [results/evaluation.json](results/evaluation.json), таблица — [results/model_comparison.csv](results/model_comparison.csv), baseline для контрольной точки — [results/baseline.json](results/baseline.json). На validation baseline Logistic Regression получил F1-macro **0.6454**; он выбран как наиболее простой при равенстве с настроенной Logistic Regression. Дополнительный [validation-only анализ](results/validation_bootstrap.json) показывает, что LR и LinearSVC совпадают в 91,62% предсказаний; семейные bootstrap-интервалы разницы для SVC и MultinomialNB с LR содержат ноль после поправки на два сравнения. Все текстовые модели существенно превосходят majority Dummy baseline (macro-F1 **0.1905**). На единственной финальной оценке test: sentiment F1-macro **0.6406**, accuracy **0.6668**; category F1-macro **0.4907**, accuracy **0.5010**. Для интерпретации см. графики в `results/`.

## Установка и запуск

Требуется Python 3.13. Команды выполняются из корня проекта.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m spacy download en_core_web_sm
python -m src.download_dataset
python -m src.validation_analysis
python -m src.learning_curve
python -m src.train
python -m src.plot_results
```

Загрузка и обучение можно пропустить, если локальные модели `models/*.joblib` и данные уже подготовлены. Модель NER устанавливается отдельно командой spaCy. Для повторного получения таблиц и графиков выполняйте `python -m src.train`; при исследовательском повторном запуске учитывайте, что скрипт заново вычислит итоговые метрики на фиксированном test split.

Ноутбуки запускаются сверху вниз после загрузки данных и, для третьего, после обучения:

```bash
jupyter nbconvert --execute --to notebook --inplace notebooks/01_EDA.ipynb
jupyter nbconvert --execute --to notebook --inplace notebooks/02_preprocessing.ipynb
jupyter nbconvert --execute --to notebook --inplace notebooks/03_modeling.ipynb
```

Командный анализ произвольного отзыва:

```bash
python -m src.predict "I bought an Apple iPhone in London. The battery is excellent, but the case is fragile."
```

Команда вернёт JSON с тональностью, одной из восьми категорий, сущностями и экстрактивным кратким содержанием. Ввод для демо синтетический; строки MARC в артефакты и выводы не копируются.

Проверки кода и сборка PDF из LaTeX:

```bash
PYTHONPATH=. pytest -q
tectonic report.tex
tectonic presentation.tex
```

## Структура

```text
configs/project.json          параметры и seed
data/README.md                источник и правила использования данных
notebooks/01_EDA.ipynb        исследовательский анализ
notebooks/02_preprocessing.ipynb подготовка и проверка утечки
notebooks/03_modeling.ipynb   сравнение сохранённых результатов
src/preprocessing.py          очистка текста и формирование целей
src/models.py                 TF-IDF и модели классификации
src/train.py                  CV, настройка, оценка и графики
src/learning_curve.py         train/validation-кривая обучения baseline
src/validation_analysis.py    majority baseline, классовые метрики и bootstrap
src/ner.py                    NER через spaCy
src/summarization.py          экстрактивное суммирование
src/inference.py              общий интерфейс анализа отзыва
results/                      метрики, bootstrap-анализ и агрегированные графики
models/                       обученные модели (менее 50 МБ суммарно)
report.pdf, report.tex        отчёт и исходник LaTeX
presentation.pdf, presentation.tex  презентация на 6 слайдов и исходник
```

## Принятые решения и ограничения

- Сравниваются Logistic Regression, Multinomial Naive Bayes и LinearSVC на TF-IDF словных униграммах и биграммах. Гиперпараметры подбираются GridSearchCV с двумя стратифицированными fold только на train.
- Лимит обучения sentiment 12 000 строк снижает время итерации; validation и test остаются полными. Классификатор категорий обучается максимум на 1 200 строк каждого из восьми частых классов.
- Logistic Regression выбран по F1-macro validation. Настроенная версия не улучшила baseline; более сложный вариант не оправдан на этой выборке.
- Категория заметно сложнее тональности: текстовые темы частично пересекаются, а категория товара не всегда названа в отзыве. Зафиксирован результат, без искусственного улучшения за счёт test.
- NER использует предобученную модель `en_core_web_sm`; в MARC нет золотой NER-разметки, поэтому отдельная supervised-метрика не рассчитывается. Суммаризация экстрактивная, без эталонных summary.
- Корпус предоставлен для академического исследования; Amazon запрещает повторную публикацию текстов и коммерческое использование. Данные и производные сырые выгрузки исключены из Git.

## Использование LLM-ассистентов

ChatGPT/Codex с ECC использовался для структурирования проекта, подготовки кода и академических материалов. Все количественные результаты в отчёте получены запуском кода на указанном dataset revision; тексты отзывов не передавались в отчёт или презентацию.

## Контрольная точка и команда

Файл [TEAM.md](TEAM.md) содержит тему, датасет и метрику. Состав команды и куратор пока не внесены, поэтому регистрационная карточка ещё требует заполнения по [HOWTO.md](HOWTO.md). Автоматические проверки GitHub описаны курсом; файлы `.github/` не менялись.

