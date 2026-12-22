# Compliance ToS RAG — OpenRouter + LangGraph

Поиск по условиям использования и политикам сервисов с указанием источников и их редакций. FastAPI, LangGraph, парсинг файлов, BM25 и векторный индекс работают на компьютере с приложением. OpenRouter генерирует ответы и эмбеддинги.

## Быстрый запуск для защиты

Нужны Python 3.12 и подключение к интернету.

```bash
git clone --branch colab-qwen3-fixes https://github.com/DmitryLiashenko29/Compliance-RAG.git
cd Compliance-RAG
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp -n .env.example .env
```

1. Войдите в OpenRouter. На странице [API Keys](https://openrouter.ai/settings/keys) нажмите **Create Key**, назовите ключ `Compliance-RAG` и скопируйте его. Полный ключ показывается при создании. [Документация по ключам](https://openrouter.ai/docs/api_reference/authentication).
2. Откройте `.env` рядом с `app.py` и заполните `OPENROUTER_API_KEY`. Для новой установки остальные значения можно оставить из [.env.example](.env.example). Если у вас сохранились настройки предыдущего запуска, уберите `LOCAL_LLM_BACKEND` и `LOCAL_EMBED_BACKEND` из `.env` и окружения для выбора OpenRouter.
3. Выполните `python app.py` и откройте [веб-интерфейс](http://127.0.0.1:8000). Нажмите кнопку загрузки демо или загрузите свой публичный файл PDF, Markdown, HTML или TXT. Демо также можно добавить при старте командой `python app.py --seed-demo`.
4. С демо-корпусом спросите «Разрешает ли Reddit по редакции R2 использовать псевдоним?» и откройте источник из ответа. Для проверки обеих настроенных моделей откройте [конфигурацию](http://127.0.0.1:8000/api/config).

OpenRouter принимает одним ключом запросы чата и эмбеддингов. В шаблоне выбраны [Gemma 4 31B](https://openrouter.ai/google/gemma-4-31b-it:free) и [Nemotron 3.5 Embed 1B](https://openrouter.ai/nvidia/nemotron-3.5-embed-1b:free). На 22 декабря 2026 года обе модели были в бесплатном каталоге. Базовый бесплатный тариф указывает 20 запросов в минуту и 50 в день. Доступность модели и лимиты могут меняться. Один вопрос может потребовать несколько запросов чата и эмбеддингов, поэтому стоит заранее проверить несколько вопросов для защиты. [Тарифы OpenRouter](https://openrouter.ai/pricing).

Провайдер получает тексты индексируемых фрагментов, вопросы и контекст диалога. Используйте публичные материалы для демо, поскольку по условиям бесплатного сервиса NVIDIA входные данные могут журналироваться. [Условия модели эмбеддингов](https://openrouter.ai/nvidia/nemotron-3.5-embed-1b:free).

## 1. Обзор архитектуры

```mermaid
flowchart TD
    DOCS["Официальные политики (.pdf / .md / .txt / .html)"] --> DA["Data Agent (LegalChunker + метаданные)"]
    DA --> JSON["Канонический JSON + manifest.json"]
    JSON --> IDX["Индекс ToSStore (векторное хранилище + кэш BM25Okapi)"]

    Q["Вопрос пользователя по комплаенсу"] --> P["Planner Agent (DAG-декомпозиция + version_mode)"]
    P --> R["Retriever Agent (гибридный Vector + BM25 RRF + маршрутизатор версий)"]
    IDX --> R
    R --> C["Critic Agent (проверка достаточности и конфликтов версий)"]
    C -->|"search_more (попыток < 2)"| R
    C -->|"pass / clarify / insufficient"| A["Answer Agent (обоснованный синтез + ссылки [1], [2])"]
    A --> OUT["Ответ со ссылками и аудитом версий"]
```

---

### Проверки Критика

[Критик](compliance_rag/critic_agent/critic_agent.py) проверяет найденные доказательства перед синтезом ответа. Он получает вопрос, недавний диалог, план поиска, область выборки и фрагменты документов. Модель оценивает смысл, исключения и противоречия. Код на Python валидирует вердикт, покрытие шагов, идентификаторы цитат и явные метки редакций (`R1`/`Y2`/`v3` или полный SHA коммита). Для сравнения версий требуются две редакции одного документа. Одни лишь метаданные не могут доказать истинность утверждения.

Граф сохраняет исходную нумерацию ссылок и фильтрует контекст ответа по подтверждённым идентификаторам. Он допускает один дополнительный поиск с сохранением фильтров компании и документа. Неразрешённый конфликт блокирует окончательный ответ. Запрос на уточнение показывается напрямую пользователю. Оба чат-эндпоинта возвращают `confirmed_parts`, `missing_info`, `missing_step_ids`, `clarification_question` и `critic_trace` (решения, уточняющие запросы и тайминги по попыткам).

```bash
# Проверить все 12 фиксированных кейсов офлайн, без вызова модели
python -m compliance_rag.critic_agent.benchmark_runner

# Запустить с моделью, настроенной в .env (см. раздел 5)
python -m compliance_rag.critic_agent.benchmark_runner --run --output critic-report.json
```

Корпус по умолчанию содержит сокращённые демо-разделы. Для оригинальных диапазонов добавьте `--evidence path/to/source_evidence.json`. Этот локальный файл использует массивы `sources` и `evidence` из бенчмарка с дополнительным полем `text` для каждого диапазона. Скрипт проверяет идентификатор источника, коммит и номера строк и останавливается при отсутствующих ID. Отчёты разделяют решения, отношения версий, ложные пропуски (false pass) и ложные блокировки (false block). Офлайн-заглушки проверяют только маршрутизацию. В 12 кейсах нет подтверждённого неразрешимого конфликта, поэтому полнота выявления конфликтов требует отдельной разметки.

## 2. Навигация по папкам и файлам

```text
Compliance-RAG-main/
├── app.py                                      # Веб-сервер FastAPI + CLI-загрузчик корпуса
├── static/index.html                           # Веб-интерфейс: загрузка документов (.pdf/.md/.txt/.html), просмотр JSON, Q&A и трассировка
├── requirements.txt                            # Зависимости для OpenRouter API на Python 3.12
├── requirements-local.txt                      # Опциональные зависимости для локальных моделей
├── data/                                       # Постоянное локальное хранилище
│   ├── uploads/                                # Исходные загруженные документы компаний
│   ├── processed/                              # Канонические JSON-файлы и manifest.json от DocumentAgent
│   ├── chunks.jsonl                            # Проиндексированные чанки
│   └── vectorstore.json                        # Кэшированные эмбеддинги
├── compliance_rag/
│   ├── llm.py                                  # Единый клиент LLM и эмбеддингов (OpenRouter / HuggingFace / Ollama)
│   ├── graph.py                                # LangGraph StateGraph, объединяющий 4 разделённых агента
│   │
│   ├── data_agent/                             # [Часть 1: Document Agent, Legal Chunker и индексация]
│   │   ├── schemas.py                          # ChunkingConfig, LoadedFile, DocumentMetadata, Chunk, DocumentPackageJSON
│   │   ├── file_converter.py                   # Загрузчик PDF (pymupdf4llm) / MD / TXT / HTML + парсер заголовков и пунктов
│   │   ├── chunker.py                          # LegalChunker: оценка токенов UTF-8 BPE, таблицы, списки, дедупликация, юридические признаки
│   │   ├── document_agent.py                   # DocumentAgent: обработка файлов -> кэшированные JSON-файлы + manifest.json
│   │   ├── metadata.py                         # Детерминированные метаданные + опциональный MetadataAgent на LLM
│   │   ├── embedding.py                        # ToSStore: ленивые эмбеддинги, переиспользование векторов, кэш BM25Okapi, ingest_json()
│   │   ├── pipeline.py                         # Утилиты и CLI для загрузки отдельных файлов и папок
│   │   ├── corpus.py                           # CLI для истории git OpenTermsArchive (pga-versions) и diff разделов
│   │   └── demo_corpus.py                      # Встроенный бенчмарк-корпус Reddit (R1/R2) и YouTube (Y1/Y2)
│   │
│   ├── planner_agent/                          # [Часть 2a: декомпозиция запросов и разрешение истории]
│   │   └── planner_agent.py                    # PlannerAgent: валидация DAG, _topo_sort, version_mode ("latest"|"all")
│   │
│   ├── retriever_agent/                        # [Часть 2b: маршрутизация версий и гибридный поиск]
│   │   ├── retriever_agent.py                  # RetrieverAgent (+ RetrieverAgent.from_json(path), фильтр min_score)
│   │   ├── baseline_rag.py                     # Неагентный базовый RAG для сравнительной оценки
│   │   └── calibrate.py                        # Калибровка порога схожести (0.10..0.90) -> eval/results/calibration.json
│   │
│   ├── critic_agent/                           # [Часть 3a: критик достаточности и версий]
│   │   ├── critic_agent.py                     # CriticAgent + CriticVerdict (pass | search_more | clarify | insufficient)
│   │   ├── benchmark.json                      # 30 вопросов бенчмарка и 12 кейсов Критика
│   │   └── benchmark_runner.py                 # Оценка CriticAgent на critic_cases из critic_agent/benchmark.json
│   │
│   └── answer_agent/                           # [Часть 3b: синтез ответа с цитированием пунктов]
│       └── answer_agent.py                     # AnswerAgent: строго обоснованный ответ со ссылками [1], [2]
├── eval/                                       # Оценка качества, бенчмарки и анализ ошибок
│   ├── metrics.py                              # Метрики поиска, символьных спанов, цитирования, достоверности, конфликтов и отказов
│   ├── run_evaluation.py                       # 3-режимный запуск оценки -> summary.json, per_question.csv, metrics_table.md, failure_analysis.md
│   ├── run_legalbench_rag.py                   # Оценка на LegalBench-RAG-mini (PrivacyQA) в сравнении с бейзлайнами статьи
│   └── results/                                # Артефакты оценки и кривая калибровки
└── tests/
    ├── test_pipeline.py                        # Сквозные тесты пайплайна, JSON-контракта и веб-API
    ├── test_metrics.py                         # Модульные тесты всех метрик из eval/metrics.py (офлайн)
    └── test_agents.py                          # Модульные тесты Planner/Critic/Router, калибровки и 3-режимный смоук-тест (офлайн)
```

---

## 3. Проверки и бенчмарки

Офлайн-проверки работают без API-ключа.

```bash
python -m unittest discover -s tests -v
node --test tests/test_ui_operations.cjs
python -m compliance_rag.critic_agent.benchmark_runner
python -m eval.run_evaluation --limit 2 --offline-mock
python -m compliance_rag.retriever_agent.calibrate --embeddings hash
python -m eval.run_legalbench_rag --fixture --embeddings hash
```

При наличии настроенного ключа начните с одного запроса на режим. Если уже есть индекс демо-документов, оценка использует его из `COMPLIANCE_DATA_DIR`. Укажите `--store-dir` для другого корпуса.

```bash
python -m eval.run_evaluation --modes no_critic full_agentic --limit 1 --output-dir eval/runs/api-smoke
```

Для трёх режимов добавьте `baseline` к `--modes`. Для оценки всех 30 вопросов уберите `--limit` после проверки квоты. `--use-llm-judge` добавляет запросы модели. Запуск `python -m compliance_rag.critic_agent.benchmark_runner --run --output eval/runs/critic_report.json` делает отдельные вызовы для фиксированных кейсов. Реальная оценка LegalBench-RAG через `python -m eval.run_legalbench_rag` индексирует весь набор PrivacyQA перед оценкой. `--limit` ограничивает число вопросов, а объём индексации остаётся прежним.

Новые отчёты по умолчанию сохраняются в `eval/runs/`. В `summary.json` есть конфигурация моделей и метрики, в `per_question.csv` есть время, логические вызовы чата, токены при наличии данных от API и причины решений критика. Логические вызовы не включают повторы внутри SDK. Сохранённые в `eval/results/` результаты относятся к прежнему эксперименту.

Для защиты сформулируйте наблюдение точно. В прогоне Qwen на Q01–Q10 режим `full_agentic` дал 7 отказов на вопросы с ожидаемым ответом. Архив содержит выдачу поиска и итоговое решение, а сырой ответ модели и подробная трассировка отсутствуют. Причину каждого отказа нужно подтвердить отдельным прогоном. Текущая проверка формата сообщает об ошибке вердикта отдельно. Проверки ID, редакций, покрытия шагов и лимит одного повторного поиска действуют как прежде.

---

## 4. JSON-контракт передачи данных Document Agent

При обработке документа через `DocumentAgent`, `python -m compliance_rag.data_agent.pipeline` или загрузку в веб-интерфейсе (`POST /api/upload`) агент сохраняет канонический JSON-файл по пути `data/processed/<company>/<document>__<version>.json` и регистрирует его в `data/processed/manifest.json`:

```json
{
  "schema_version": "1.0",
  "document": { "doc_id": "...", "company": "...", "version": "...", "is_latest": true, "..." : "..." },
  "stats": { "total_sections": 8, "total_chunks": 10, "estimated_tokens": 1820, "deduplicated_chunks": 0, "processing_ms": 4.5 },
  "chunks": [
    {
      "chunk_id": "...",
      "prev_chunk_id": null,
      "next_chunk_id": "...",
      "clause": "4.2",
      "heading_path": ["Terms of Service", "4.2 Refunds"],
      "line_start": 12,
      "line_end": 18,
      "defined_terms": ["Service"],
      "cross_references": ["Section 2.1"],
      "keywords": ["refund", "days", "purchase"],
      "content_type": "pricing",
      "text": "..."
    }
  ]
}
```

Нижележащие агенты используют эти JSON-файлы напрямую:
- `ToSStore.ingest_json(json_path)`
- `RetrieverAgent.from_json(json_path)`
- Веб-интерфейс / API: `GET /api/document-json?doc_id=<doc_id>`

---

## 5. Настройки моделей и индекса

- `LLM_MODEL` и `EMBEDDING_MODEL` задают модели OpenRouter. `LLM_TEMPERATURE`, `LLM_MAX_TOKENS`, `LLM_TIMEOUT` и `LLM_MAX_RETRIES` настраивают запросы. Для отдельных ролей веб-приложения доступны `PLANNER_LLM_MODEL`, `RETRIEVER_LLM_MODEL`, `CRITIC_LLM_MODEL`, `ANSWER_LLM_MODEL` и `DOCUMENT_LLM_MODEL`. Трёхрежимная оценка использует общую модель для сравнимости. Отдельный бенчмарк критика учитывает `CRITIC_LLM_MODEL`.
- `DOCUMENT_AGENT_USE_LLM=0` оставляет локальное извлечение текста и метаданных. `1` включает дополнительные запросы для обогащения документов.
- Для API-эмбеддингов по умолчанию используется `~/.compliance-rag/data`. `COMPLIANCE_DATA_DIR` переопределяет этот путь. Векторы хранятся вместе с провайдером, адресом, моделью и размерностью. Для смены модели эмбеддингов укажите новую папку и загрузите документы заново. Индексы старого формата тоже требуют явной переиндексации в новой папке. Тексты и старые индексы сохраняются. Смена чат-модели не требует пересборки индекса.
- После изменения `.env` перезапустите приложение. Настройки из окружения терминала имеют приоритет над `.env`.
- Для другого OpenAI-совместимого сервиса явно задайте `LOCAL_LLM_BACKEND=openai_compatible`, `LLM_BASE_URL`, `LLM_API_KEY`, `LOCAL_LLM_MODEL` и `LOCAL_EMBED_MODEL`. Для отдельного сервера эмбеддингов используйте `EMBED_BASE_URL` и `EMBED_API_KEY`.

### Публичная ссылка (для команды / защиты)

Добавьте `--share` (или запустите `.\share_public.ps1`), чтобы автоматически открыть временный публичный URL `https://....trycloudflare.com`, который можно открыть в любом браузере:

```powershell
# Вариант 1: локальный Ollama на вашем ПК
.\share_public.ps1

# Вариант 2: туннель Ollama из Google Colab
.\share_public.ps1 -OllamaUrl "https://YOUR-COLAB-TUNNEL.trycloudflare.com"

# Вариант 3: прямой запуск Python (работает на Windows и в Google Colab)
.\.venv\Scripts\python.exe app.py --share
```

---

## 6. Запуск в Google Colab (GPU T4 / L4 / A100)

Используйте эту опциональную конфигурацию для воспроизведения экспериментов с локальными моделями Qwen. Перед загрузкой корпуса задайте чистую папку хранилища.

```python
!pip install -q -r requirements-local.txt

import os, subprocess, time
os.environ["LOCAL_LLM_BACKEND"] = "huggingface"
os.environ["LOCAL_LLM_MODEL"] = "Qwen/Qwen3-4B"          # или "Qwen/Qwen3-1.7B"
os.environ["LOCAL_EMBED_BACKEND"] = "huggingface"
os.environ["LOCAL_EMBED_MODEL"] = "Qwen/Qwen3-Embedding-0.6B"
os.environ["COMPLIANCE_DATA_DIR"] = "/content/compliance-rag-qwen"

subprocess.Popen(["python", "app.py", "--host", "0.0.0.0", "--port", "8000", "--seed-demo"])
time.sleep(3)

from google.colab import output
output.serve_kernel_port_as_window(8000)
```

Запуск полного набора бенчмарков на GPU в Colab:

```python
# 1. Калибровка порога отказа от ответа (abstention)
!python -m compliance_rag.retriever_agent.calibrate --apply

# 2. 3-режимная абляция (30 вопросов: baseline vs no_critic vs full_agentic)
!python -m eval.run_evaluation --modes baseline no_critic full_agentic --dataset compliance_rag/critic_agent/benchmark.json --output-dir eval/runs/colab --seed 42

# 3. Отдельный бенчмарк Критика (12 кейсов)
!python -m compliance_rag.critic_agent.benchmark_runner --run --output eval/runs/critic_report.json

# 4. Внешний бенчмарк LegalBench-RAG-mini (PrivacyQA)
!python -m eval.run_legalbench_rag
```

---

## 7. Последние метрики бенчмарка (Colab L4 — `qwen3:30b-a3b` + `qwen3-embedding:0.6b`)

- **Набор данных:** `compliance_rag/critic_agent/benchmark.json` (`--limit 10`, seed `42`, top-k `4`, судья `heuristic`)
- **Полные артефакты:** `eval/results/metrics_table.md`, `eval/results/summary.json`, `eval/results/per_question.csv`, `eval/results/failure_analysis.md`

| Метрика | Baseline | No Critic | Full Agentic | Цель КП1 |
| --- | ---: | ---: | ---: | ---: |
| Precision@4 | 25.00% | 27.50% | 27.50% | — |
| Recall@4 | 80.00% | 90.00% | 90.00% | — |
| Recall@5 | 80.00% | 95.00% | 95.00% | — |
| Recall@8 | 80.00% | 95.00% | 95.00% | — |
| MRR | 0.850 | 0.825 | 0.783 | — |
| nDCG@5 | 0.792 | 0.822 | 0.792 | — |
| Точность маршрутизации версий (Version Routing Accuracy) | 87.50% | 78.75% | 83.81% | > baseline |
| Точность цитирования (Exact) | 75.00% | 95.00% | 30.00% | — |
| Точность цитирования (Relaxed) | 77.50% | 95.00% | 30.00% | >= 80% |
| Citation Precision | 93.33% | 47.50% | 5.00% | — |
| Citation Recall | 75.00% | 95.00% | 25.00% | — |
| Доля устаревших ссылок (Stale Citation Rate) | 17.50% | 5.00% | 0.00% | 0% |
| Достоверность (Faithfulness) | 0.908 | 0.802 | 0.550 | >= 0.85 |
| Доля галлюцинаций (Hallucination Rate) | 0.092 | 0.198 | 0.450 | <= 0.15 |
| Корректность ответа (Answer Correctness) | 0.616 | 0.616 | 0.372 | — |
| Средняя задержка (Mean Latency, с) | 11.012s | 37.391s | 80.977s | — |
| P95 задержка (P95 Latency, с) | 16.600s | 67.038s | 121.357s | — |
| Среднее число вызовов LLM на запрос | 1.00 | 2.00 | 3.10 | — |
| Доля повторных поисков Критика (Critic Retry Rate) | 0.00% | 0.00% | 70.00% | — |

*(Метрики `Version Conflict` и `Abstention F1` равны `0.00` при `--limit 10`, так как вопросы Q01–Q10 относятся только к типам `direct` и `multi_evidence`; вопросы на сравнение версий и безответные вопросы находятся в диапазоне Q11–Q30.)*
