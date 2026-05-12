# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


from fastapi import APIRouter, FastAPI, Query, Request
from fastapi.responses import JSONResponse, Response

import vllm.envs as envs
from vllm.engine.protocol import EngineClient
from vllm.logger import init_logger

logger = init_logger(__name__)

router = APIRouter()


def engine_client(request: Request) -> EngineClient:
    return request.app.state.engine_client


def has_kv_connector(engine: EngineClient) -> bool:
    kv_transfer_config = engine.vllm_config.kv_transfer_config
    return (
        kv_transfer_config is not None
        and kv_transfer_config.is_kv_transfer_instance
    )


@router.post("/reset_prefix_cache")
async def reset_prefix_cache(
    raw_request: Request,
    reset_running_requests: bool = Query(default=False),
    reset_external: bool = Query(default=False),
):
    """
    Reset the local prefix cache.

    Optionally, if the query parameter `reset_external=true`
    also resets the external (connector-managed) prefix cache.

    Note that we currently do not check if the prefix cache
    is successfully reset in the API server.

    Example:
       POST /reset_prefix_cache?reset_external=true
    """
    logger.info("Resetting prefix cache...")

    await engine_client(raw_request).reset_prefix_cache(
        reset_running_requests, reset_external
    )
    return Response(status_code=200)


@router.get("/freekv")
async def free_kv_cache(raw_request: Request):
    """
    Release all KV cache blocks.

    Running requests are preempted so their KV blocks can be returned to the
    block pool before the prefix cache is cleared. If KV offloading or another
    KV connector is configured, also ask the connector to clear its cache.
    """
    engine = engine_client(raw_request)
    reset_external = has_kv_connector(engine)

    logger.info("Freeing KV cache blocks...")
    reset_successful = await engine.reset_prefix_cache(
        reset_running_requests=True,
        reset_connector=reset_external,
    )
    status_code = 200 if reset_successful else 409
    return JSONResponse(
        content={
            "status": "ok" if reset_successful else "failed",
            "reset_external": reset_external,
        },
        status_code=status_code,
    )


@router.post("/reset_mm_cache")
async def reset_mm_cache(raw_request: Request):
    """
    Reset the multi-modal cache. Note that we currently do not check if the
    multi-modal cache is successfully reset in the API server.
    """
    logger.info("Resetting multi-modal cache...")
    await engine_client(raw_request).reset_mm_cache()
    return Response(status_code=200)


@router.post("/reset_encoder_cache")
async def reset_encoder_cache(raw_request: Request):
    """
    Reset the encoder cache. Note that we currently do not check if the
    encoder cache is successfully reset in the API server.
    """
    logger.info("Resetting encoder cache...")
    await engine_client(raw_request).reset_encoder_cache()
    return Response(status_code=200)


def attach_router(app: FastAPI):
    if not envs.VLLM_SERVER_DEV_MODE:
        return
    app.include_router(router)
