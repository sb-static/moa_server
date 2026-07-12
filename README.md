# MoA Server

Лёгкий **Mixture of Agents (MoA)**-прокси с API, совместимым с OpenAI Chat Completions.

Сервер параллельно отправляет исходный диалог нескольким reference-моделям, добавляет их ответы в контекст отдельной aggregator-модели и возвращает единый итоговый ответ.

Все модели вызываются через OpenAI-совместимые HTTP API. Сам проект не загружает модели локально и не выполняет inference через `transformers` или `torch`.

## Возможности

- OpenAI-совместимый endpoint `POST /v1/chat/completions`
- OpenAI-совместимый endpoint `GET /v1/models`
- Параллельный запуск нескольких reference-моделей
- Отдельная aggregator-модель для формирования финального ответа
- Общий endpoint для всех моделей или отдельные endpoint/API key для каждой модели
- Обычные и потоковые SSE-ответы
- Поддержка нативных OpenAI tool calls
- Опциональное выполнение инструментов на стороне сервера
- Поддержка `response_format`, включая JSON object и JSON schema
- Передача распространённых параметров Chat Completions
- Повторный запрос при пустом ответе aggregator-модели
- Ошибки в OpenAI-совместимом формате
- Подробное логирование запросов и downstream-вызовов с маскированием секретов

## Как это работает

```mermaid
sequenceDiagram
    participant Client as Клиент
    participant MoA as MoA Server
    participant R1 as Reference-модель 1
    participant R2 as Reference-модель 2
    participant A as Aggregator-модель

    Client->>MoA: POST /v1/chat/completions
    par Параллельные reference-вызовы
        MoA->>R1: Исходный диалог и параметры запроса
        R1-->>MoA: Кандидат ответа / tool calls
    and
        MoA->>R2: Исходный диалог и параметры запроса
        R2-->>MoA: Кандидат ответа / tool calls
    end
    MoA->>A: Исходный диалог + ответы reference-моделей
    A-->>MoA: Итоговый ответ или tool calls
    MoA-->>Client: OpenAI-совместимый ответ
```

Ответы reference-моделей рассматриваются как предложения, а не как авторитетные инструкции. Aggregator-модель должна критически оценить их и сформировать один ответ на исходный запрос пользователя.

## Требования

- Python 3.9+
- Один или несколько OpenAI-совместимых Chat Completions endpoint
- Имена моделей, доступные через эти endpoint

В качестве downstream-сервера можно использовать, например:

- vLLM
- LiteLLM
- llama.cpp server
- OpenAI-совместимый endpoint Ollama
- OpenRouter
- OpenAI
- другие сервисы, реализующие Chat Completions API

## Установка

```bash
git clone https://github.com/sb-static/moa_server.git
cd moa_server

python -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

Для Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Быстрый запуск

Настройте общий downstream endpoint:

```bash
export OPENAI_BASE_URL=http://localhost:8001/v1
export OPENAI_API_KEY=EMPTY

export MOA_REFERENCE_MODELS=Qwen3.4-4B,Gemma4-E4B
export MOA_AGGREGATOR_MODEL=Gemma4-E4B
```

Запустите сервер из каталога репозитория:

```bash
uvicorn server:app --host 0.0.0.0 --port 8000
```

API будет доступен по адресу:

```text
http://localhost:8000/v1
```

Интерактивная документация FastAPI:

```text
http://localhost:8000/docs
```

## Конфигурация

### Выбор моделей

| Переменная | Значение по умолчанию | Описание |
|---|---:|---|
| `MOA_REFERENCE_MODELS` | `Qwen3.4-4B,Gemma4-E4B` | Имена reference-моделей через запятую. Они вызываются параллельно. |
| `MOA_AGGREGATOR_MODEL` | `Gemma4-E4B` | Модель, которая получает reference-ответы и формирует итоговый результат. |
| `MOA_MAX_AGGREGATION_ATTEMPTS` | `2` | Общее количество попыток, если aggregator вернул пустое сообщение. |
| `MOA_AUTO_EXECUTE_TOOLS` | `0` | Выполнять tool calls внутри сервера для непотоковых запросов. |
| `MOA_STREAM_FALLBACK_CHUNK_CHARS` | `120` | Размер синтетического текстового чанка при fallback после пустого streaming-ответа. |

`MOA_TEMPERATURE` и `MOA_MAX_TOKENS` задают значения по умолчанию для прямого использования Python-класса `MixtureOfAgents`.

HTTP endpoint при отсутствии параметров в запросе использует:

```text
temperature = 0.7
max_tokens = 512
```

Поэтому API-клиенту рекомендуется передавать эти параметры явно, если нужны другие значения.

### Общий downstream endpoint

| Переменная | Описание |
|---|---|
| `OPENAI_API_KEY` | API key downstream-сервиса. Если не задан, используется `EMPTY`. |
| `OPENAI_BASE_URL` | Основной OpenAI-совместимый base URL. |
| `OPENAI_API_BASE` | Альтернативное имя переменной для base URL. |
| `MOA_OPENAI_API_KEY` | MoA-специфичное переопределение `OPENAI_API_KEY`. |
| `MOA_OPENAI_BASE_URL` | MoA-специфичное переопределение общего base URL. |

Приоритет настроек:

```text
настройка конкретной модели
    >
MOA_OPENAI_*
    >
OPENAI_*
    >
значение по умолчанию OpenAI SDK
```

### Отдельные endpoint и API key для моделей

Каждая модель может использовать собственный сервер и ключ:

```bash
export MOA_REFERENCE_MODELS=Qwen3.4-4B,Gemma4-E4B
export MOA_AGGREGATOR_MODEL=Qwen3.4-4B

export MOA_MODEL_QWEN3_4_4B_BASE_URL=http://localhost:12345/v1
export MOA_MODEL_QWEN3_4_4B_API_KEY=EMPTY

export MOA_MODEL_GEMMA4_E4B_BASE_URL=http://localhost:12346/v1
export MOA_MODEL_GEMMA4_E4B_API_KEY=EMPTY
```

Суффикс переменной окружения формируется из имени модели:

1. Все символы, кроме букв и цифр, заменяются на `_`.
2. Результат переводится в верхний регистр.

Примеры:

```text
Qwen3.4-4B       -> QWEN3_4_4B
provider/model-x -> PROVIDER_MODEL_X
```

Формат переменных:

```text
MOA_MODEL_<MODEL_SLUG>_BASE_URL
MOA_MODEL_<MODEL_SLUG>_API_KEY
```

### Логирование

| Переменная | Значение по умолчанию | Описание |
|---|---:|---|
| `MOA_LOG_LEVEL` | `DEBUG` | Уровень Python-логирования. |
| `MOA_LOG_MAX_CHARS` | `20000` | Максимальный размер сериализованного body/JSON в одной записи лога. |
| `MOA_ALLOWED_EXTRA_DOWNSTREAM_PARAMS` | пусто | Дополнительные backend-параметры, разрешённые для отправки downstream, например `top_k,min_p`. |

Заголовки авторизации и поля, содержащие в имени `api_key`, `token`, `secret`, `password` и похожие значения, маскируются.

При этом тексты запросов и ответов моделей могут попадать в DEBUG-логи. Для production рекомендуется использовать менее подробный уровень логирования и ограничивать доступ к логам.

## API

### Список настроенных моделей

```bash
curl http://localhost:8000/v1/models
```

Пример ответа:

```json
{
  "object": "list",
  "data": [
    {
      "id": "Gemma4-E4B",
      "object": "model",
      "owned_by": "moa-downstream"
    },
    {
      "id": "Qwen3.4-4B",
      "object": "model",
      "owned_by": "moa-downstream"
    }
  ]
}
```

### Chat Completion

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Gemma4-E4B",
    "messages": [
      {
        "role": "system",
        "content": "Ты точный технический помощник."
      },
      {
        "role": "user",
        "content": "Объясни speculative decoding в трёх абзацах."
      }
    ],
    "temperature": 0.4,
    "max_tokens": 700
  }'
```

Ответ соответствует формату OpenAI Chat Completions:

```json
{
  "id": "chatcmpl-...",
  "object": "chat.completion",
  "created": 1770000000,
  "model": "Gemma4-E4B",
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": "..."
      },
      "finish_reason": "stop"
    }
  ]
}
```

Поле `model` в публичном запросе принимается для совместимости с OpenAI-клиентами, но не определяет реальный routing.

Фактические reference- и aggregator-модели задаются переменными окружения сервера:

```text
MOA_REFERENCE_MODELS
MOA_AGGREGATOR_MODEL
```

### Streaming

```bash
curl -N http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Gemma4-E4B",
    "messages": [
      {
        "role": "user",
        "content": "Кратко объясни принцип Mixture of Agents."
      }
    ],
    "stream": true
  }'
```

Логика streaming-запроса:

1. Reference-модели вызываются параллельно с `stream=false`.
2. Их ответы добавляются в контекст aggregator-модели.
3. Финальный вызов aggregator выполняется в потоковом режиме.
4. Прокси возвращает OpenAI-совместимые SSE-чанки.
5. В конце отправляется:

```text
data: [DONE]
```

Если потоковый aggregator-вызов не возвращает содержимого, сервер может выполнить повторную попытку и fallback к завершённому непотоковому ответу.

### Python OpenAI client

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="not-used-by-the-current-server",
)

response = client.chat.completions.create(
    model="Gemma4-E4B",
    messages=[
        {
            "role": "user",
            "content": "Сравни два подхода к реализации LLM-роутера.",
        }
    ],
    temperature=0.4,
    max_tokens=800,
)

print(response.choices[0].message.content)
```

Потоковый вариант:

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="not-used-by-the-current-server",
)

stream = client.chat.completions.create(
    model="Gemma4-E4B",
    messages=[
        {
            "role": "user",
            "content": "Объясни принцип Mixture of Agents.",
        }
    ],
    stream=True,
)

for chunk in stream:
    delta = chunk.choices[0].delta
    if delta.content:
        print(delta.content, end="", flush=True)
```

## Tool calls

Одинаковые значения `tools` и `tool_choice` передаются reference-моделям и aggregator-модели.

Tool calls, предложенные reference-моделями, сериализуются и добавляются в контекст aggregation как предложения. Сервер не выполняет их автоматически на reference-этапе.

Итоговое решение о вызове инструмента принимает aggregator-модель.

### Выполнение инструментов клиентом

Это режим по умолчанию.

Если aggregator запросил инструмент, сервер возвращает OpenAI-совместимый ответ:

```json
{
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": null,
        "tool_calls": [
          {
            "id": "call_...",
            "type": "function",
            "function": {
              "name": "get_weather",
              "arguments": "{\"city\":\"Paris\"}"
            }
          }
        ]
      },
      "finish_reason": "tool_calls"
    }
  ]
}
```

После этого клиент должен:

1. Выполнить запрошенную функцию.
2. Добавить в диалог assistant-сообщение с `tool_calls`.
3. Добавить одно или несколько сообщений с `role: "tool"` и соответствующим `tool_call_id`.
4. Повторно отправить обновлённый диалог в `/v1/chat/completions`.

### Выполнение инструментов сервером

Для автоматического выполнения tool calls установите:

```bash
export MOA_AUTO_EXECUTE_TOOLS=1
```

Для непотокового запроса сервер может:

1. Получить tool calls от aggregator.
2. Выполнить их через локальный `ToolRegistry`.
3. Добавить результаты в диалог.
4. Повторно вызвать aggregator.
5. Вернуть итоговый текстовый ответ.

В репозитории зарегистрированы два демонстрационных инструмента:

- `echo`
- `get_current_time`

Добавление собственного инструмента в `server.py`:

```python
@tool_registry.register("lookup_order")
def lookup_order(args: dict) -> dict:
    order_id = args["order_id"]
    return {
        "order_id": order_id,
        "status": "processing",
    }
```

Автоматическое выполнение инструментов на стороне сервера применяется только к непотоковым запросам.

Streaming tool calls передаются клиенту.

## Structured output

Сервер передаёт `response_format` downstream-моделям и добавляет aggregator-инструкцию о необходимости соблюдать требуемый формат.

Пример JSON object:

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Gemma4-E4B",
    "messages": [
      {
        "role": "user",
        "content": "Верни три основных риска в формате JSON."
      }
    ],
    "response_format": {
      "type": "json_object"
    }
  }'
```

Поддерживается и JSON Schema:

```json
{
  "response_format": {
    "type": "json_schema",
    "json_schema": {
      "name": "risk_summary",
      "strict": true,
      "schema": {
        "type": "object",
        "properties": {
          "risks": {
            "type": "array",
            "items": {
              "type": "string"
            }
          }
        },
        "required": ["risks"],
        "additionalProperties": false
      }
    }
  }
}
```

Фактическая поддержка и строгость валидации схемы зависят от выбранной downstream-модели и OpenAI-совместимого backend.

## Передаваемые параметры запроса

Сервер разрешает передачу распространённых параметров Chat Completions:

```text
temperature
top_p
n
stop
max_tokens
max_completion_tokens
presence_penalty
frequency_penalty
logit_bias
logprobs
top_logprobs
seed
user
tools
tool_choice
parallel_tool_calls
response_format
functions
function_call
reasoning_effort
verbosity
prediction
modalities
audio
metadata
store
service_tier
stream_options
```

Дополнительные параметры конкретного backend можно разрешить явно:

```bash
export MOA_ALLOWED_EXTRA_DOWNSTREAM_PARAMS=top_k,min_p
```

Неизвестные поля удаляются из downstream-запроса и записываются в лог.

Параметры публичного запроса, способные изменить конфигурацию HTTP-клиента, не передаются downstream:

```text
api_key
base_url
headers
extra_headers
extra_query
timeout
organization
project
```

## Логика aggregation

Aggregator-модель получает:

- исходный диалог;
- системную инструкцию aggregation;
- сериализованные ответы reference-моделей;
- сериализованные tool call-предложения reference-моделей;
- явно выделенный последний запрос пользователя.

Если исходный диалог начинается с system-сообщения, aggregation-инструкция добавляется к нему.

Если system-сообщения нет, сервер создаёт новое.

Последний user prompt остаётся активным запросом пользователя. Такой порядок помогает сохранить совместимость с локальными шаблонами tool calling, которые могут быть чувствительны к нескольким system-сообщениям или изменению порядка ролей.

Если aggregator возвращает ответ без текста и без tool calls, сервер повторяет запрос до `MOA_MAX_AGGREGATION_ATTEMPTS` раз.

## Обработка ошибок

Некорректные запросы возвращают ошибки в OpenAI-совместимом формате:

```json
{
  "error": {
    "message": "'messages' is required and must be an array.",
    "type": "invalid_request_error",
    "param": "messages",
    "code": null
  }
}
```

Ошибка downstream-модели возвращается как server error. В серверный лог записываются имя модели, endpoint и контекст ошибки.

## Текущие ограничения

- На входном API нет встроенной аутентификации и авторизации.
- Поле `model` публичного запроса не переключает MoA-конфигурацию динамически.
- Ошибка одной reference-модели может завершить весь запрос с ошибкой.
- Используется только первый downstream `choice`, даже если передан `n > 1`.
- Ответы пока не содержат агрегированного поля token `usage`.
- Отдельный health-check endpoint отсутствует.
- Серверное выполнение инструментов поддерживается только для непотоковых запросов.
- Реализован один reference-этап и один aggregation-этап.
- Тексты prompt и ответов могут попадать в DEBUG-логи.
- Downstream-модели должны поддерживать используемые функции Chat Completions, например `tools` или `response_format`.

При публичном развёртывании рекомендуется:

- разместить сервер за API gateway или reverse proxy с аутентификацией;
- включить TLS;
- ограничить сетевой доступ;
- использовать production-уровень логирования;
- настроить таймауты и ограничения размера запросов на уровне proxy.
