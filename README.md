# Git Vulnerability Scanner

Сканирует публичные Git-репозитории и ищет уязвимости в коде с помощью ML-классификации.

Вводишь ссылку на репо — получаешь список проблем с описанием и советом как починить.

## Что находит

- Токены, API-ключи, пароли в открытом виде (AWS, GitHub, Stripe, Google и др.)
- Приватные PEM-ключи
- Строки подключения к базам данных
- SQL-инъекции и shell-инъекции
- Слабая криптография (MD5, SHA1)
- Debug-режим в production
- Malware и backdoors (reverse shell и т.д.)

## Как работает

1. Клонирует репозиторий через `git clone --depth 1`
2. Обходит все файлы с кодом (`.py`, `.js`, `.env`, `.yaml` и др.)
3. Проверяет каждую строку по набору regex-паттернов
4. ML-модель (RandomForest, scikit-learn) классифицирует severity: Critical / High / Medium / Low
5. Выдаёт отчёт с файлом, номером строки и советом как исправить

## Запуск

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Открывается на `http://localhost:8501`

## Стек

- Python 3.8+
- Streamlit — веб-интерфейс
- scikit-learn — RandomForest классификатор
- pandas — таблица результатов
- git (системный) — клонирование репозиториев
