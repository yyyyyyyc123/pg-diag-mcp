"""Request guard of the web console: what keeps other web pages and other machines out of it.

The console has no user accounts. It runs on the user's own machine, with their model API key and
database role, so any request that reaches it acts as the user. Three things are checked:

* Host header. A page on another site can make the browser talk to 127.0.0.1 by pointing its own
  domain name at it (DNS rebinding); the browser then sends that domain as Host. Only loopback
  names (with or without a port) and the address the console was started on are accepted.
* Origin of API requests. A form or fetch() from another site can POST to the console (text/plain
  needs no CORS preflight), and an <img> or no-cors fetch can GET an endpoint whose handler queries
  the database even though the page cannot read the answer. Every request to /api/* and every
  non-GET/HEAD/OPTIONS request that carries an Origin, or a Sec-Fetch-Site other than
  same-origin/none, must come from the console's own origin. Requests without either header come
  from non-browser clients, which a web page cannot forge. Opening the page itself from a link on
  another site stays possible: it has no side effects.
* Access token, when one is set (the console was started on a non-loopback address with
  --insecure-network). It is accepted from the `token` query parameter, which is exchanged for an
  HttpOnly SameSite=Strict cookie and a redirect to the same URL without it (so it does not stay in
  the address bar, history or Referer; GET/HEAD only, other methods are served directly), from that cookie, or from an `Authorization: Bearer`
  header. With a token, any Host is accepted: the token is the boundary. The console speaks plain
  HTTP: on a network you do not trust, put it behind a TLS proxy.

Every response, refusals and redirects included, also carries SECURITY_HEADERS: no page may frame
the console (a transparent <iframe> could otherwise trick the user into clicking "start" on a
same-origin POST /api/runs), no MIME sniffing, no Referer to other sites, and a Content Security
Policy under which the page can load nothing but itself and its fonts, nor connect anywhere else.
"""

from __future__ import annotations

import hmac
import json
from collections.abc import Awaitable, Callable, MutableMapping
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit

Scope = MutableMapping[str, Any]
Message = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]
ASGIApp = Callable[[Scope, Receive, Send], Awaitable[None]]

LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})
TOKEN_COOKIE = "pgdiag_token"
# The page is one file: an inline script, inline styles and Google Fonts. Nothing else may load,
# and fetch / EventSource reach only the console itself, so even an XSS could not send data out.
CONTENT_SECURITY_POLICY = "; ".join([
    "default-src 'self'",
    "script-src 'unsafe-inline'",
    "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com",
    "font-src 'self' https://fonts.gstatic.com",
    "img-src 'self' data:",
    "connect-src 'self'",
    "object-src 'none'",
    "base-uri 'none'",
    "form-action 'none'",
    "frame-ancestors 'none'",
])
SECURITY_HEADERS: tuple[tuple[bytes, bytes], ...] = (
    (b"x-frame-options", b"DENY"),
    (b"content-security-policy", CONTENT_SECURITY_POLICY.encode()),
    (b"x-content-type-options", b"nosniff"),
    (b"referrer-policy", b"no-referrer"),
)
_SECURITY_HEADER_NAMES = frozenset(name for name, _ in SECURITY_HEADERS)


def is_loopback(host: str) -> bool:
    return split_host(host)[0] in LOOPBACK_HOSTS


def split_host(value: str) -> tuple[str, str | None]:
    """'Host'-header form -> (lower-case hostname without brackets, port or None)."""
    value = value.strip().lower()
    if value.startswith("["):  # [::1] or [::1]:8765
        end = value.find("]")
        if end == -1:
            return value, None
        rest = value[end + 1:]
        return value[1:end], (rest[1:] if rest.startswith(":") else None)
    if value.count(":") == 1:  # name:port
        name, port = value.split(":", 1)
        return name, port
    return value, None  # bare name, or a bare IPv6 address (bind address, not a Host header)


class RequestGuard:
    def __init__(self, app: ASGIApp, *, bind_host: str = "127.0.0.1", token: str | None = None) -> None:
        self.app = app
        self.token = token or None
        bound = split_host(bind_host)[0]
        self.allowed_hosts = set(LOOPBACK_HOSTS)
        if bound not in {"0.0.0.0", "::", ""}:
            self.allowed_hosts.add(bound)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        send = _with_security_headers(send)
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers", [])}
        host = headers.get("host", "")

        if self.token is None and split_host(host)[0] not in self.allowed_hosts:
            await _deny(send, 421, "不接受的 Host：控制台只通过本机地址访问")
            return

        checked = scope["method"] not in SAFE_METHODS or scope.get("path", "").startswith("/api/")
        if checked and not self._same_origin(headers, host):
            await _deny(send, 403, "跨站请求被拒绝")
            return

        if self.token is not None:
            pairs = parse_qsl(scope.get("query_string", b"").decode("latin-1"), keep_blank_values=True)
            from_query = next((v for k, v in pairs if k == "token"), "")
            presented = from_query or _cookie(headers.get("cookie", ""), TOKEN_COOKIE) or _bearer(headers)
            if not presented or not hmac.compare_digest(presented.encode(), self.token.encode()):
                await _deny(send, 401, "需要访问令牌：使用启动时打印的完整链接打开控制台")
                return
            if from_query and scope["method"] in {"GET", "HEAD"}:
                # Trade the URL token for the cookie, then drop it from the URL. Only for GET/HEAD:
                # a 303 would turn a POST into a GET. The path is re-rooted so that a request for
                # //evil.example cannot yield a protocol-relative Location (an open redirect).
                rest = urlencode([(k, v) for k, v in pairs if k != "token"])
                path = "/" + scope.get("path", "/").lstrip("/")
                location = path + (f"?{rest}" if rest else "")
                cookie = f"{TOKEN_COOKIE}={self.token}; Path=/; HttpOnly; SameSite=Strict"
                await send({"type": "http.response.start", "status": 303, "headers": [
                    (b"location", location.encode("latin-1")), (b"set-cookie", cookie.encode("latin-1")),
                    (b"cache-control", b"no-store"), (b"content-length", b"0")]})
                await send({"type": "http.response.body", "body": b""})
                return

        await self.app(scope, receive, send)

    @staticmethod
    def _same_origin(headers: dict[str, str], host: str) -> bool:
        site = headers.get("sec-fetch-site")
        if site is not None and site not in {"same-origin", "none"}:
            return False
        origin = headers.get("origin")
        if origin is None:
            return True  # not sent by a browser for this request
        if origin == "null":
            return False
        parts = urlsplit(origin)
        return parts.netloc.lower() == host.strip().lower() and parts.scheme in {"http", "https"}


def _with_security_headers(send: Send) -> Send:
    """Add SECURITY_HEADERS to the response start, replacing any the app set itself."""

    async def wrapped(message: Message) -> None:
        if message["type"] == "http.response.start":
            kept = [(k, v) for k, v in message.get("headers", []) if k.lower() not in _SECURITY_HEADER_NAMES]
            message = {**message, "headers": [*kept, *SECURITY_HEADERS]}
        await send(message)

    return wrapped


def _cookie(header: str, name: str) -> str:
    for part in header.split(";"):
        key, _, value = part.strip().partition("=")
        if key == name:
            return value
    return ""


def _bearer(headers: dict[str, str]) -> str:
    auth = headers.get("authorization", "")
    return auth[7:].strip() if auth.lower().startswith("bearer ") else ""


async def _deny(send: Send, status: int, error: str) -> None:
    body = json.dumps({"ok": False, "error": error}, ensure_ascii=False).encode()
    await send({"type": "http.response.start", "status": status,
                "headers": [(b"content-type", b"application/json; charset=utf-8"),
                            (b"content-length", str(len(body)).encode())]})
    await send({"type": "http.response.body", "body": body})
