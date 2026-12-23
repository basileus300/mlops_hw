# mnist-oip

Сервис распознавания рукописных цифр по [Open Inference Protocol V2](https://github.com/kserve/open-inference-protocol) (REST).

Модель: [onnxmodelzoo/mnist-12](https://huggingface.co/onnxmodelzoo/mnist-12), ONNX, 26 КБ. Скачивается при сборке образа с зафиксированного коммита.

## Запуск

```bash
docker run --rm -p 8080:8080 ghcr.io/<владелец>/<репозиторий>:latest
```

Собрать локально: `docker build -t mnist-oip .`

Пример запроса:

```bash
python3 - <<'PY' | curl -s localhost:8080/v2/models/mnist-12/infer -H 'Content-Type: application/json' -d @-
import json
print(json.dumps({"id": "42", "inputs": [{"name": "Input3", "shape": [1, 1, 28, 28],
                                          "datatype": "FP32", "data": [0.0] * 784}]}))
PY
```

Вход: изображение 28x28, белая цифра на черном фоне, значения от 0 до 1. Выход: 10 логитов, индекс максимума и есть цифра.

## Эндпоинты

| Метод | Путь | Назначение |
|---|---|---|
| GET | `/v2/health/live`, `/v2/health/ready` | Пробы |
| GET | `/v2` | Метаданные сервера |
| GET | `/v2/models` | Список моделей (расширение протокола) |
| GET | `/v2/models/mnist-12[/versions/1]` | Сигнатура модели |
| GET | `/v2/models/mnist-12[/versions/1]/ready` | Готовность модели |
| POST | `/v2/models/mnist-12[/versions/1]/infer` | Инференс |

Схема: `/openapi.json`, Swagger UI: `/docs`.

## Решения

- **Инференс без onnxruntime.** Его нет в списке разрешенных зависимостей, поэтому граф исполняет `onnx.reference`. Медленные Conv и MaxPool заменены numpy-версиями (`app/ops.py`): 0,7 мс вместо 7,6 мс на запрос. Тест сверяет их с эталоном.
- **Схема строится из модели.** Имя, форма, тип и диапазон чисел попадают в OpenAPI, поэтому фаззер видит те же ограничения, которые проверяет сервис.
- **Ошибки в формате протокола**, `{"error": "..."}`: 400 для неверного запроса, 404 для неизвестной модели, 413 для тела больше 1 МиБ.
- **NaN, Infinity и числа вне FP32 отклоняются.** Если допустимый вход переполнит вычисления, выход насыщается до границ FP32.
- **Батч не поддерживается**: форма входа модели фиксирована, `[1, 1, 28, 28]`.

## CI/CD

`.github/workflows/ci.yml`: тесты, сборка, проверка размера и пакетов, запуск с лимитами 4 CPU и 16 ГБ, фаззинг, нагрузочный тест, публикация в GHCR вместе с SBOM. В pull request публикации нет.

## Разработка

```bash
pip install -r requirements-dev.txt
python -m pytest -q
python scripts/load_test.py --url http://localhost:8080
```

Нагрузочный тест: [docs/load-test.md](docs/load-test.md).
