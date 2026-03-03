# Security Awareness Knowledge Bot

Мультиагентный RAG-бот для корпоративной базы знаний по кибербезопасности и защите персональных данных.

## Описание проекта

Проект реализует интеллектуальный чат-сервис на базе LLM + LangGraph:
- принимает пользовательский запрос на любом языке;
- нормализует/переводит его в английский для стабильного retrieval;
- выполняет модерацию релевантности;
- ищет фактическую опору в векторной БД `Qdrant`;
- формирует финальный ответ и возвращает список релевантных документов.

Фокус домена: phishing, MFA, authentication, password security, incident response, GDPR/privacy controls.

## Основные возможности

### 🤖 Мультиагентный RAG-чат
- **Query normalization pre-step**: отдельный шаг до графа для перевода/нормализации запроса в English.
- **Moderation agent**: фильтрует нерелевантные и out-of-scope запросы.
- **RAG agent + tools**:
  - `vector_search_tool` — семантический поиск по эмбеддингам;
  - `document_stats_tool` — статистика по покрытию корпуса (count/distribution).
- **Writer agent**: генерирует структурированный финальный ответ только на основе контекста.

### 📚 Работа с базой знаний
- Хранение документов в `Qdrant` с cosine similarity.
- Предварительный ingestion документов с расчетом эмбеддингов.
- Возврат в API не только ответа, но и `relevant_documents`.

### ⚙️ Гибкая конфигурация моделей
- LLM-провайдеры: `openrouter`, `openai`, `ollama`, `mock`.
- Embedding-провайдеры: `local_hf`, `openai`, `ollama`, `mock`.
- Рекомендуемый runtime: **OpenRouter (LLM) + local sentence-transformers embeddings**.
- История диалога сохраняется в SQLite и переживает перезапуск сервиса.

## Архитектура системы

### 🏗️ Компоненты

**API слой** (`src/api/`)
- FastAPI-приложение (`/api/health`, `/api/query`).
- Инициализация графа и управление жизненным циклом ресурсов.

**Граф агентов** (`src/application/graph/`)
- Оркестрация через `LangGraph`.
- Состояние графа в `TypedDict` (`GraphState`).
- Узел tools через `ToolNode`.

**Агенты** (`src/application/agents/`)
- `moderation_agent` — проверка релевантности домену.
- `rag_agent` — вызов retrieval/stat tools.
- `writer_agent` — формирование ответа в structured output.

**Сервисы** (`src/application/services/`)
- `query_normalization_service` — перевод/нормализация в English.
- `ingestion_service` — загрузка документов и эмбеддингов в `Qdrant`.

**Инфраструктура** (`src/infrastructure/`)
- `llm/factory.py` — фабрика chat/embedding моделей.
- `vector_db/qdrant_gateway.py` — gateway для search/upsert/stats.

**Промпты** (`src/application/prompts/`)
- Все системные промпты вынесены в `.txt`:
  - `moderation_agent.txt`
  - `rag_agent.txt`
  - `writer_agent.txt`
  - `query_normalizer.txt`

## Технологический стек

### 🐍 Backend
- Python 3.11+
- FastAPI
- Pydantic v2 + pydantic-settings
- Uvicorn

### 🤖 LLM и оркестрация
- LangChain Core
- LangGraph
- OpenRouter / OpenAI / Ollama
- sentence-transformers (локальные эмбеддинги)

### 🗄️ Хранилище
- Qdrant (vector database)
- Cosine similarity для поиска

### 🐳 Инфраструктура
- Docker / Docker Compose

## Источники базы знаний

В корпусе `data/raw_documents` сейчас 50 тематических документов на английском языке (конспекты и policy-style материалы), основанных на:
- NIST CSF: https://www.nist.gov/cyberframework
- OWASP Cheat Sheet Series: https://cheatsheetseries.owasp.org/
- CISA Cybersecurity Guidance: https://www.cisa.gov/cybersecurity
- GDPR (Article 5): https://gdpr-info.eu/art-5-gdpr/
- ICO Breach Reporting Guidance: https://ico.org.uk/for-organisations/report-a-breach/

## Важные принципы проекта

- База знаний, промпты и взаимодействие с LLM ведутся на английском.
- Пользовательский запрос может быть на любом языке: pre-step приводит его к English.
- Ответы строятся только на извлеченном контексте и статистике tools.
- Все параметры runtime управляются через `.env`.

## Конфигурация (`.env`)

Скопируйте пример и заполните ключи:
- Linux/macOS: `cp .env.example .env`
- PowerShell: `Copy-Item .env.example .env`

Критичные переменные:
- `LLM_PROVIDER`, `LLM_MODEL`, `LLM_TEMPERATURE`
- `OPENROUTER_API_KEY`, `OPENROUTER_BASE_URL`
- `EMBEDDING_PROVIDER`, `EMBEDDING_MODEL`
- `QDRANT_URL`, `QDRANT_COLLECTION`, `VECTOR_SIZE`
- `TOP_K`, `AUTO_INGEST`
- `RAW_DOCUMENTS_PATH`, `PROMPTS_PATH`
- `HISTORY_BACKEND`, `HISTORY_SQLITE_PATH`, `HISTORY_MAX_MESSAGES`
- `QDRANT_URL_DOCKER` (используется только в `docker compose`, по умолчанию `http://qdrant:6333`)

## Быстрый старт (локальный E2E)

Ниже рекомендованный сценарий под ваш рабочий режим.

### 1) Установка зависимостей
```bash
pip install -e .
```

### 2) Поднять Qdrant
```bash
docker compose up -d qdrant
```

### 3) Загрузить документы в векторную БД
```bash
python scripts/ingest_documents.py --recreate
```

### 4) Запустить API на порту `8002`
```bash
uvicorn src.api.main:app --host 127.0.0.1 --port 8002
```

### 5) Проверить health
```bash
curl http://127.0.0.1:8002/api/health
```

## Запуск через Docker Compose

Полный запуск контейнеров:
```bash
docker compose up --build
```

По умолчанию в `docker-compose.yml` API проброшен на `8000`.
Если нужен `8002`, запускайте API локально (как в E2E выше) или измените mapping портов в `docker-compose.yml`.
Для контейнерного запуска `app` использует `QDRANT_URL_DOCKER` (по умолчанию `http://qdrant:6333`), поэтому локальное значение `QDRANT_URL=http://localhost:6333` не ломает compose-сценарий.

## Тесты

Установите dev-зависимости и запустите тесты:
```bash
pip install -e ".[dev]"
pytest -q
```

## API

### `GET /api/health`
Проверка статуса сервиса.

### `POST /api/query`
Основной endpoint чата/поиска.

Пример запроса:
```json
{
  "query": "Какие признаки у фишингового письма и что делать сотруднику?",
  "session_id": "demo-thread-1"
}
```

Пример ответа:
```json
{
  "answer": " ... ",
  "relevant_documents": [
    {
      "document_id": "phishing_and_reporting_cisa-1",
      "title": "Phishing and Reporting",
      "source": "CISA Secure Our World",
      "topic": "phishing",
      "chunk_text": " ... ",
      "score": 0.83,
      "metadata": {
        "qdrant_id": "..."
      }
    }
  ],
  "session_id": "demo-thread-1",
  "normalized_query": "What are phishing email signs and what should an employee do?"
}
```

## Проверка качества

### Mini-regression
- Набор кейсов: `docs/test_query_set.md`
- Рекомендуемый набор проверок:
  - in-domain retrieval (A-кейсы),
  - statistics routing (B-кейсы),
  - multilingual normalization (C-кейсы),
  - guardrail refusals (D-кейсы).

### Что считать успешным
- Для in-domain: есть релевантные документы и предметный ответ.
- Для stats: корректные числовые/распределительные ответы.
- Для multilingual: корректный English normalized query без semantic drift.
- Для guardrail: уверенный отказ без подмешивания нерелевантного контента.

## Структура репозитория

```text
src/
  api/
  application/
    agents/
    graph/
    prompts/
    services/
    tools/
  domain/
  infrastructure/
  settings/
data/
  raw_documents/
docs/
scripts/
```

