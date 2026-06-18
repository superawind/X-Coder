import os
from typing import AsyncIterator, Dict, Iterable, List, Optional, Tuple

import httpx
from fastapi import FastAPI, Request, Response
from fastapi.responses import StreamingResponse


HOP_BY_HOP_HEADERS = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
}


def _normalize_upstream(raw: str) -> str:
    raw = raw.strip()
    if not raw:
        raise ValueError("upstream is empty")
    if "://" not in raw:
        raw = "http://" + raw
    return raw.rstrip("/")


def _filtered_incoming_headers(headers: Iterable[Tuple[str, str]]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for k, v in headers:
        lk = k.lower()
        if lk in HOP_BY_HOP_HEADERS or lk in {"host", "content-length"}:
            continue
        out[k] = v
    return out


def _filtered_outgoing_headers(headers: httpx.Headers) -> List[Tuple[str, str]]:
    out: List[Tuple[str, str]] = []
    for k, v in headers.items():
        lk = k.lower()
        if lk in HOP_BY_HOP_HEADERS:
            continue
        if lk in {"content-encoding", "content-length"}:
            # let Starlette compute these
            continue
        out.append((k, v))
    return out


def _select_upstreams(request: Request, primary: str, secondary: Optional[str]) -> List[str]:
    """
    Selection rule (simple + explicit):
    - If header `x-upstream: primary|secondary|<url>` is provided, obey it.
    - Else default to primary, with optional failover to secondary.
    """
    hint = request.headers.get("x-upstream", "").strip()
    if hint:
        if hint.lower() == "primary":
            return [primary] + ([secondary] if secondary else [])
        if hint.lower() == "secondary":
            return ([secondary] if secondary else []) + [primary]
        return [_normalize_upstream(hint)]
    return [primary] + ([secondary] if secondary else [])


async def _iter_stream(resp: httpx.Response) -> AsyncIterator[bytes]:
    async for chunk in resp.aiter_bytes():
        if chunk:
            yield chunk


def create_app() -> FastAPI:
    primary = _normalize_upstream(os.getenv("PRIMARY_UPSTREAM", "10.16.80.1:8018"))
    secondary_env = os.getenv("SECONDARY_UPSTREAM", "10.202.1.2:8018").strip()
    secondary = _normalize_upstream(secondary_env) if secondary_env else None
    timeout_s = float(os.getenv("UPSTREAM_TIMEOUT_S", "300"))

    app = FastAPI(title="OpenAI Relay Proxy", version="0.1.0")

    limits = httpx.Limits(max_connections=200, max_keepalive_connections=50)
    client = httpx.AsyncClient(timeout=httpx.Timeout(timeout_s), limits=limits)

    @app.on_event("shutdown")
    async def _shutdown() -> None:
        await client.aclose()

    @app.api_route("/{full_path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"])
    async def relay(full_path: str, request: Request) -> Response:
        # Preserve original path and query.
        path = "/" + full_path.lstrip("/")
        query = request.url.query

        headers = _filtered_incoming_headers(request.headers.items())

        body = await request.body()
        method = request.method.upper()

        upstreams = _select_upstreams(request, primary=primary, secondary=secondary)
        last_exc: Optional[BaseException] = None

        for upstream in upstreams:
            url = f"{upstream}{path}"
            if query:
                url = f"{url}?{query}"
            try:
                upstream_req = client.build_request(method, url, headers=headers, content=body)
                resp = await client.send(upstream_req, stream=True)

                content_type = resp.headers.get("content-type", "")
                is_stream = "text/event-stream" in content_type.lower()

                if is_stream:
                    return StreamingResponse(
                        _iter_stream(resp),
                        status_code=resp.status_code,
                        headers=_filtered_outgoing_headers(resp.headers),
                        media_type=content_type,
                        background=httpx.BackgroundTask(resp.aclose),
                    )

                data = await resp.aread()
                out_headers = _filtered_outgoing_headers(resp.headers)
                await resp.aclose()
                return Response(content=data, status_code=resp.status_code, headers=dict(out_headers), media_type=content_type)
            except (httpx.TimeoutException, httpx.NetworkError, httpx.ProtocolError) as e:
                last_exc = e
                continue

        detail = f"all upstreams failed; last_error={type(last_exc).__name__}: {last_exc}" if last_exc else "all upstreams failed"
        return Response(content=detail.encode("utf-8"), status_code=502, media_type="text/plain")

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    host = os.getenv("LISTEN_HOST", "0.0.0.0")
    port = int(os.getenv("LISTEN_PORT", "8018"))
    uvicorn.run("openai_relay:app", host=host, port=port, log_level=os.getenv("LOG_LEVEL", "info"))

