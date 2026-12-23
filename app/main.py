"""HTTP-сервер по Open Inference Protocol V2."""

import json
import os
from http import HTTPStatus
from typing import Annotated

import numpy as np
from fastapi import FastAPI, HTTPException, Path, Request
from fastapi.responses import JSONResponse, Response
from pydantic import ValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException

from app import schemas as s
from app.model import Model

SERVER_VERSION = "1.0.0"
MAX_BODY_BYTES = 1024 * 1024

ERRORS = {
    400: {"model": s.ErrorResponse, "description": "Запрос не соответствует сигнатуре модели"},
    404: {"model": s.ErrorResponse, "description": "Нет такой модели или версии"},
    413: {"model": s.ErrorResponse, "description": "Тело запроса больше 1 МиБ"},
}


async def read_body(request: Request) -> bytes:
    """Читает тело, не давая клиенту занять всю память."""
    chunks, size = [], 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > MAX_BODY_BYTES:
            raise HTTPException(413, f"request body exceeds {MAX_BODY_BYTES} bytes")
        chunks.append(chunk)
    return b"".join(chunks)


def describe(error: ValidationError) -> str:
    items = error.errors(include_url=False, include_input=False, include_context=False)
    return "; ".join(
        f"{'.'.join(str(p) for p in e['loc']) or 'body'}: {e['msg']}" for e in items[:3]
    )


def create_app(model: Model) -> FastAPI:
    request_model, example = s.build_request_model(model)
    app = FastAPI(
        title=f"Open Inference Protocol: {model.name}",
        version=SERVER_VERSION,
        redirect_slashes=False,
    )

    @app.exception_handler(StarletteHTTPException)
    async def http_error(_: Request, exc: StarletteHTTPException):
        return JSONResponse({"error": str(exc.detail)}, exc.status_code, headers=exc.headers)

    @app.exception_handler(Exception)
    async def internal_error(_: Request, exc: Exception):
        return JSONResponse({"error": HTTPStatus.INTERNAL_SERVER_ERROR.phrase}, 500)

    def check_model(name: str, version: str | None) -> None:
        if name != model.name:
            raise HTTPException(404, "model not found")
        if version is not None and version != model.version:
            raise HTTPException(404, "model version not found")

    @app.get("/v2/health/live", summary="Server Live")
    async def live() -> s.LiveResponse:
        return s.LiveResponse(live=True)

    # Модель загружается до старта сервера, поэтому отвечающий сервер всегда готов.
    @app.get("/v2/health/ready", summary="Server Ready")
    async def ready() -> s.ReadyResponse:
        return s.ReadyResponse(live=True, ready=True)

    @app.get("/v2", include_in_schema=False)
    @app.get("/v2/", summary="Server Metadata")
    async def server_metadata() -> s.ServerMetadata:
        return s.ServerMetadata(name="mnist-oip", version=SERVER_VERSION, extensions=[])

    @app.get("/v2/models", summary="List Models")
    async def list_models() -> s.ModelList:
        return s.ModelList(models=[model.name])

    base = "/v2/models/{model_name}"
    versioned = base + "/versions/{model_version}"
    not_found = {404: ERRORS[404]}

    # enum в схеме подсказывает фаззеру существующие имена. Без него он перебирает
    # случайные строки, получает 404 и не доходит до инференса.
    allowed = {"model_name": [model.name], "model_version": [model.version]}
    ModelName = Annotated[str, Path(json_schema_extra={"enum": allowed["model_name"]})]
    ModelVersion = Annotated[str, Path(json_schema_extra={"enum": allowed["model_version"]})]

    def tensor_metadata(t) -> s.TensorMetadata:
        return s.TensorMetadata(name=t.name, datatype=t.datatype, shape=list(t.shape))

    metadata = s.ModelMetadata(
        name=model.name,
        versions=[model.version],
        platform="onnx_onnxv1",
        inputs=[tensor_metadata(model.input)],
        outputs=[tensor_metadata(t) for t in model.outputs],
    )

    @app.get(base, summary="Model Metadata", responses=not_found)
    async def model_metadata(model_name: ModelName) -> s.ModelMetadata:
        check_model(model_name, None)
        return metadata

    @app.get(versioned, summary="Model Metadata (version)", responses=not_found)
    async def model_version_metadata(
        model_name: ModelName, model_version: ModelVersion
    ) -> s.ModelMetadata:
        check_model(model_name, model_version)
        return metadata

    @app.get(base + "/ready", summary="Model Ready", responses=not_found)
    async def model_ready(model_name: ModelName) -> s.ModelReadyResponse:
        check_model(model_name, None)
        return s.ModelReadyResponse(name=model.name, ready=True)

    @app.get(versioned + "/ready", summary="Model Ready (version)", responses=not_found)
    async def model_version_ready(
        model_name: ModelName, model_version: ModelVersion
    ) -> s.ModelReadyResponse:
        check_model(model_name, model_version)
        return s.ModelReadyResponse(name=model.name, ready=True)

    async def infer(request: Request) -> Response:
        path = request.path_params
        check_model(path["model_name"], path.get("model_version"))
        body = await read_body(request)
        try:
            payload = request_model.model_validate_json(body)
        except ValidationError as exc:
            raise HTTPException(400, describe(exc)) from None

        x = np.asarray(payload.inputs[0].data, dtype=np.float32).reshape(model.input.shape)
        results = model.predict(x)
        wanted = {o.name for o in payload.outputs or []} or set(results)
        response = {"model_name": model.name, "model_version": model.version}
        if payload.id is not None:
            response["id"] = payload.id
        response["outputs"] = [
            {
                "name": t.name,
                "shape": list(t.shape),
                "datatype": t.datatype,
                "data": results[t.name].ravel().tolist(),
            }
            for t in model.outputs
            if t.name in wanted
        ]
        return Response(json.dumps(response, allow_nan=False), media_type="application/json")

    # Тело разбирается вручную: нужен лимит размера и ошибки в формате протокола.
    # Схему при этом описываем явно, чтобы она была в /openapi.json.
    def path_param(name: str) -> dict:
        schema = {"type": "string", "enum": allowed[name]}
        return {"name": name, "in": "path", "required": True, "schema": schema}

    request_ref = {"$ref": "#/components/schemas/InferenceRequest"}
    for route, params, title in (
        (base + "/infer", ["model_name"], "Inference"),
        (versioned + "/infer", ["model_name", "model_version"], "Inference (version)"),
    ):
        app.add_api_route(
            route,
            infer,
            methods=["POST"],
            summary=title,
            operation_id=title.lower().replace(" (", "_").rstrip(")"),
            responses={200: {"model": s.InferenceResponse}, **ERRORS},
            openapi_extra={
                "parameters": [path_param(p) for p in params],
                "requestBody": {
                    "required": True,
                    "content": {"application/json": {"schema": request_ref, "example": example}},
                },
            },
        )

    default_openapi = app.openapi

    def openapi() -> dict:
        if app.openapi_schema is None:
            spec = default_openapi()
            schema = request_model.model_json_schema(ref_template="#/components/schemas/{model}")
            components = spec.setdefault("components", {}).setdefault("schemas", {})
            components.update(schema.pop("$defs", {}))
            components["InferenceRequest"] = schema
        return app.openapi_schema

    app.openapi = openapi
    return app


def app() -> FastAPI:
    """Фабрика для uvicorn --factory."""
    return create_app(
        Model(
            os.environ.get("MODEL_PATH", "/model/mnist-12.onnx"),
            name=os.environ.get("MODEL_NAME", "mnist-12"),
            version=os.environ.get("MODEL_VERSION", "1"),
        )
    )
