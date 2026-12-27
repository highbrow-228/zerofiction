# Коментарі, docstring, описи полів

Стосується всіх файлів: Python, TOML, YAML, Dockerfile, `.env.example`.

## Що писати

Код каже, що робиться. Коментар каже те, чого з коду не видно. Перевірка: прибери коментар – якщо читач нічого не втратив, він зайвий.

Коментар потрібен, коли є:

- **Причина рішення**, якої не вгадати з коду: `# Search is blocking, other requests go on in the meantime`
- **Виміряний вибір**, з числом: `# 512 cuts big tables, 8192 ranks no better than 1024`. Без коментаря наступний "покращить" значення і зламає.
- **Пастка чи обмеження** зовнішньої системи: `# LlamaIndex would download the model again into its own cache`
- **Зв'язок, якого не видно**: що ще треба змінити разом із цим рядком. `# Compose cannot read the settings, so it repeats the ports`
- **Порядок, який має значення**: `# The reason goes first, so the model compares before it decides`
- **Свідоме спрощення** з межею і умовою заміни: `# shortcut: jobs live in memory, move to Procrastinate when restarts lose work`
- **Одиниці, межі, особливі значення**, якщо їх не каже назва: сторінки з нуля, `None` означає "не надсилати".

Не пишеш:

- переказу коду: `# Loop over the chunks`, `# Return the answer`
- очевидного для розробника: що таке `HOST`, `PORT`, `127.0.0.1`
- історії змін: "was 2000 before", "fixed bug with tables", хто і коли. Це є в git.
- закоментованого коду і `TODO` без умови, коли його робити
- пояснення заплутаного коду. Спершу спрости код чи назви, коментар лишається для того, чого спростити не можна.

Коментар правиш разом із кодом. Застарілий коментар гірший за відсутній, бо йому вірять.

Короткі підписи, що розрізняють схожі блоки, потрібні: `# Dense` і `# BM25` на двох запитах до Qdrant, `# RAG agent API` в `.env.example`.

## Docstring і описи полів

- Docstring – це обіцянка тому, хто викликає: що повертає, що стається при збої, чого чекає на вході. Не як воно зроблено всередині і не повтор сигнатури.
- Docstring потрібен класу і функції, чию поведінку не видно з назви й типів. `def report_header(meta) -> str` варто показати приклад результату, гетеру docstring не потрібен.
- `Field(description=...)` каже зміст значення, одиницю і чому воно таке, якщо це виміряно: `"Chunks reranked on the CPU, 90 would take 9s."`. Опис поля схеми для LLM читає модель, тому він каже, що саме туди писати.

## Форма

- Англійською і безособово. Без "I", "we", "my", "our", "us": "The texts are sorted from longest to shortest", не "We sort the texts".
- Одна думка на рядок `#`. Без склеювання через `;` чи `:`. Довгий коментар в один рядок важко читати, а black його не переносить.
- Без крапки в кінці рядка коментаря, ніколи.
- До 79 колонок.
- Коментар стоїть над рядком, якого стосується, не в кінці рядка.

Погано:

```python
# .env is read when running locally; in Docker the values come from compose.
```

Добре:

```python
# .env is read when running locally
# in Docker the values come from compose
```
