# syntax=docker/dockerfile:1

# Модель: https://huggingface.co/onnxmodelzoo/mnist-12, ревизия зафиксирована коммитом.
FROM scratch AS model
ADD --chmod=444 https://huggingface.co/onnxmodelzoo/mnist-12/resolve/1cd752f4a3d818fa215aa621c78b8a10a4a1a3a5/mnist-12.onnx /mnist-12.onnx

FROM python:3.13-slim AS deps
COPY requirements.txt .
RUN python -m venv --without-pip /venv \
    && pip --python /venv/bin/python install --no-cache-dir -r requirements.txt

FROM python:3.13-slim
# pip в рантайме не нужен и только добавил бы лишнюю запись в SBOM.
RUN pip uninstall -y pip && useradd --system --uid 10001 app
COPY --from=deps /venv /venv
COPY --from=model /mnist-12.onnx /model/mnist-12.onnx
COPY app /srv/app
WORKDIR /srv
# Один поток BLAS на процесс: параллельность дают 4 воркера на 4 CPU.
ENV PATH=/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    OPENBLAS_NUM_THREADS=1 \
    MODEL_PATH=/model/mnist-12.onnx \
    MODEL_NAME=mnist-12 \
    MODEL_VERSION=1
USER 10001
EXPOSE 8080
HEALTHCHECK --interval=10s --timeout=3s --start-period=20s \
    CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://127.0.0.1:8080/v2/health/ready', timeout=2)"]
CMD ["uvicorn", "app.main:app", "--factory", "--host", "0.0.0.0", "--port", "8080", "--workers", "4", "--no-access-log"]
