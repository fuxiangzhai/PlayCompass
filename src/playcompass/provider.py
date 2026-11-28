import base64
import random
import json
import io
import os
import time
import threading
import uuid
import hashlib
from pathlib import Path
import httpx
from .schema import normalize_probe_actions
from PIL import Image, UnidentifiedImageError
from .util import ROOT, digest
from .json_contract import SCHEMA_PROTOCOL, compile_schema, parse_object, validate_object
from .ledger import LEDGER_PROTOCOL, append_event, reported_usage

# Model of every agent role unless PLAYCOMPASS_MODEL or a role variable is set (an official Codex model ID).
DEFAULT_MODEL = "gpt-5.6-sol"


class APIConfigurationError(RuntimeError):
    pass

class Gateway:
    _last_request = 0.0
    _request_lock = threading.Lock()
    _global_slots = threading.BoundedSemaphore(20)
    def __init__(self, cfg, ledger):
        self.cfg, self.ledger, self.calls = cfg, Path(ledger), 0
        self._slots = threading.BoundedSemaphore(max(1, min(20, int(cfg["api"].get("max_concurrency", 1)))))

    def _post(self, url, body, cfg, state):
        # Budget applies to actual HTTP attempts, not local validation or diagnostics.
        with Gateway._global_slots, self._slots:
            with Gateway._request_lock:
                if self.calls >= cfg["max_calls"]:
                    raise RuntimeError("API call budget exhausted")
                interval = max(0.0, float(cfg.get("min_interval_s", 0.0)))
                delay = interval - (time.monotonic() - Gateway._last_request)
                if delay > 0:
                    time.sleep(delay)
                Gateway._last_request = time.monotonic()
                self.calls += 1
            state["start"] = time.monotonic()
            append_event(self.ledger, {**state["record"], "event": "attempt_started", "status": "in_flight"})
            headers = {"Authorization": "Bearer " + os.environ[cfg["key_env"]]}
            if cfg.get("stream"):
                return _stream_post(url, body, headers, cfg)
            return httpx.post(url, json=body, headers=headers, timeout=cfg["timeout_s"])

    def model(self, role):
        fallback = "PLAYCOMPASS_CODE_MODEL" if role in ("developer", "designer", "rubric", "meta") else "PLAYCOMPASS_VISION_MODEL"
        return os.environ.get(self.cfg["roles"][role]) or os.environ.get("PLAYCOMPASS_MODEL") or os.environ.get(fallback) or DEFAULT_MODEL

    def identity(self, roles=None):
        return {"schema_protocol": SCHEMA_PROTOCOL, "ledger_protocol": LEDGER_PROTOCOL, "requested_models": {role:self.model(role) for role in (roles or self.cfg["roles"])},
                "endpoint_hash":digest(os.environ.get(self.cfg["api"]["base_url_env"],"")),
                "max_output_tokens":self.cfg["api"]["max_output_tokens"],
                "max_concurrency":self.cfg["api"].get("max_concurrency",1),
                "min_interval_s":self.cfg["api"].get("min_interval_s",0)}

    def missing(self, roles=None):
        api = self.cfg["api"]
        missing = [name for name in (api["base_url_env"], api["key_env"]) if not os.environ.get(name)]
        for role in roles or self.cfg["roles"]:
            name = self.cfg["roles"][role]
            if not self.model(role):
                missing.append("PLAYCOMPASS_CODE_MODEL" if role in ("developer", "designer", "rubric", "meta") else "PLAYCOMPASS_VISION_MODEL")
        return sorted(set(missing))

    def request(self, role, instructions, payload, schema, images=None, validator=None, image_labels=None):
        missing = self.missing([role])
        if missing:
            raise APIConfigurationError("Missing configuration: " + ", ".join(missing))
        cfg = self.cfg["api"]
        shape = schema.model_json_schema() if hasattr(schema, "model_json_schema") else schema
        local_schema = compile_schema(shape)
        image_content, image_hashes = [], []
        paths = list(images or [])
        if len(paths) > cfg["max_images"]:
            raise ValueError("Image budget exceeded; select evidence explicitly before requesting")
        if image_labels is not None and len(image_labels) != len(paths):
            raise ValueError("Each image must have exactly one evidence label")
        for index, path in enumerate(paths):
            path = Path(path).resolve()
            if not any(path.is_relative_to((ROOT / folder).resolve()) for folder in ("runs", "data")):
                raise ValueError("Image must be inside project runs/ or data/")
            if path.suffix.lower() not in (".png", ".jpg", ".jpeg"):
                raise ValueError("Only PNG/JPEG image evidence is accepted")
            if not path.is_file() or path.stat().st_size > 8 * 1024 * 1024:
                raise ValueError("Image is missing or exceeds 8 MiB budget")
            raw = path.read_bytes()
            try:
                with Image.open(io.BytesIO(raw)) as picture:
                    if picture.format not in ("PNG", "JPEG") or picture.width * picture.height > 16000000:
                        raise ValueError("Invalid image format or excessive dimensions")
                    mime = "image/png" if picture.format == "PNG" else "image/jpeg"
                    picture.verify()
            except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
                raise ValueError("Evidence is not a valid PNG/JPEG image") from exc
            image_hashes.append(hashlib.sha256(raw).hexdigest())
            if image_labels is not None:
                image_content.append({"type": "text", "text": "Evidence image: " + image_labels[index]})
            image_content.append({"type": "image_url", "image_url": {"url": "data:" + mime + ";base64," + base64.b64encode(raw).decode()}})
        user_text = json.dumps(payload, ensure_ascii=False, allow_nan=False)
        system = instructions + "\nReturn ONLY a JSON object matching this schema: " + json.dumps(shape)
        body = {"model": self.model(role), "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": [{"type": "text", "text": user_text}] + image_content}
        ], cfg["token_parameter"]: cfg["max_output_tokens"]}
        if cfg.get("json_mode"):
            body["response_format"] = {"type": "json_object"}
        for extra in (cfg.get("extra_body", {}), cfg.get("role_extra_body", {}).get(role, {})):
            if {"messages", "model"} & extra.keys():
                raise ValueError("API extra_body must not replace messages or role model")
            body.update(extra)
        url = os.environ[cfg["base_url_env"]].rstrip("/") + "/chat/completions"
        if not url.startswith(("https://", "http://127.0.0.1:", "http://localhost:")):
            raise APIConfigurationError("Use HTTPS or an explicitly local API endpoint")
        request_id = uuid.uuid4().hex
        request_hash = digest({"instructions": instructions, "payload": payload, "schema": shape,
                               "image_hashes": image_hashes, "image_labels": image_labels, "model": body["model"]})
        # Format failures and transport/rate-limit failures have separate budgets. Defaults keep the
        # original behaviour; experiments may set api.http_retries / api.http_backoff_s for rate limits.
        invalid_tries, http_tries, attempt, outage_started = 0, 0, 0, None
        http_limit = cfg.get("http_retries", cfg["retries"])
        timeouts = 0
        while True:
            # Engineering-only transport settings: the request body (body_hash) is identical in every mode.
            attempt_cfg = {**cfg, "timeout_s": _attempt_timeout(cfg, timeouts)}
            record = {"request_id": request_id, "attempt_id": uuid.uuid4().hex, "role": role,
                "model": body["model"], "attempt": attempt, "request_hash": request_hash,
                "body_hash": digest(body), "image_count": len(paths), "image_label_count": len(image_labels or []),
                "schema_protocol": SCHEMA_PROTOCOL, "reasoning_effort": body.get("reasoning_effort"),
                **({"stream": True} if cfg.get("stream") else {}),
                **({"timeout_s": attempt_cfg["timeout_s"]} if attempt_cfg["timeout_s"] != cfg["timeout_s"] else {})}
            state = {"start": None, "record": record}
            status, usage, response_model, http_status = "client_error", {}, None, None
            failure, feedback, retryable, transport_kind, retry_after = None, None, False, None, None
            answer = None
            try:
                response = self._post(url, body, attempt_cfg, state)
                http_status = response.status_code
                if http_status != 200:
                    status = "http_error"
                    too_long = _context_exceeded(response)
                    retryable = http_status in (429, 500, 502, 503, 504) and not too_long
                    retry_after = _retry_after(response)
                    failure = RuntimeError(f"API HTTP {http_status}; " + (
                        "the request exceeds the model context window (not retried)" if too_long else
                        "endpoint response body withheld to avoid secret leakage"))
                else:
                    data = response.json()
                    if not isinstance(data, dict):
                        raise ValueError("API response envelope must be an object")
                    usage = reported_usage(data.get("usage"))
                    response_model = data.get("model") if isinstance(data.get("model"), str) else None
                    choices = data.get("choices")
                    if (not isinstance(choices, list) or not choices or not isinstance(choices[0], dict)
                            or not isinstance(choices[0].get("message"), dict)):
                        raise ValueError("API response must contain a message object")
                    content = choices[0]["message"].get("content")
                    if not isinstance(content, str):
                        raise ValueError("API returned no JSON text content")
                    answer = content
                    text = content.strip()
                    if text.startswith("```"):
                        text = text.split("\n", 1)[1].rsplit("```", 1)[0]
                    result = normalize_probe_actions(parse_object(text))
                    if hasattr(schema, "model_validate"):
                        result = schema.model_validate(result)
                    else:
                        validate_object(local_schema, result)
                    if validator is not None:
                        validator(result)
                    status = "ok"
            except (ValueError, KeyError, TypeError, IndexError) as exc:
                status, retryable = "invalid_response", True
                failure = RuntimeError(f"API response failed JSON/schema validation after {attempt + 1} attempts ({type(exc).__name__})")
                if hasattr(exc, "errors"):
                    feedback = str(exc.errors(include_input=False, include_url=False))[:4000]
                else:
                    feedback = f"{type(exc).__name__}: {exc}"[:1000]
            except httpx.TransportError as exc:
                status, retryable, transport_kind = "transport_error", True, type(exc).__name__
                if isinstance(exc, httpx.TimeoutException):
                    timeouts += 1
                failure = RuntimeError("API transport failed; check endpoint/connectivity")
            finally:
                if state["start"] is not None:
                    append_event(self.ledger, {**record, "event": "attempt_finished", "status": status,
                        "http_status": http_status, "response_model": response_model, "usage": usage,
                        "usage_available": "total_tokens" in usage,
                        "seconds": round(time.monotonic() - state["start"], 3),
                        **({"transport_error": transport_kind} if transport_kind else {}),
                        **({"retry_after_s": retry_after} if retry_after is not None else {}),
                        # Validation messages describe the model output only (no request or secrets).
                        **({"validation_error": feedback[:2000]} if status == "invalid_response" and feedback else {})})
            if failure is None:
                return result
            if not retryable:
                raise failure from None
            if status == "invalid_response":
                # Per-role format-retry budget (api.role_retries), default api.retries.
                if invalid_tries >= cfg.get("role_retries", {}).get(role, cfg["retries"]):
                    raise failure from None
                invalid_tries += 1
                # Show the previous answer so the model corrects it instead of regenerating from scratch.
                body["messages"] = body["messages"][:2] + ([{"role": "assistant", "content": answer[:60000]}]
                                                           if answer else []) + [{"role": "user", "content":
                    "Your previous response failed local validation. Return a complete corrected JSON object matching the schema. "
                    "For any probe, sum all action frames and keep the total <= 450. Validation details: " + feedback}]
            else:
                if http_tries >= http_limit:
                    # Gateway outage mode (opt-in: api.outage_wait_s): after the normal retries, keep probing at a
                    # slow fixed interval instead of failing the run, so a gateway outage pauses work rather than
                    # invalidating it. Every probe is a normal ledger attempt.
                    wait_cap = float(cfg.get("outage_wait_s") or 0)
                    if outage_started is None:
                        outage_started = time.monotonic()
                    if time.monotonic() - outage_started >= wait_cap:
                        raise failure from None
                    probe = float(cfg.get("outage_probe_s", 300))
                    time.sleep(min(probe * random.uniform(0.8, 1.2), max(0.0, wait_cap - (time.monotonic() - outage_started))))
                    attempt += 1
                    continue
                http_tries += 1
                base = cfg.get("http_backoff_s")
                delay = min(base * 2 ** (http_tries - 1), 120) * random.uniform(0.75, 1.25) if base else min(2 ** attempt, 8)
                # A server-sent Retry-After (429/503) is honoured as a lower bound, capped at 5 minutes.
                time.sleep(max(delay, min(retry_after or 0.0, 300.0)))
            attempt += 1


_CONTEXT_MARKERS = ("context window", "context_length_exceeded", "maximum context length")


def _context_exceeded(response):
    """The error says the input is too long for the model: deterministic, so never retried ."""
    if response.headers.get("x-playcompass-context-exceeded") == "1":
        return True
    try:
        text = response.text[:4000].lower()
    except Exception:
        return False
    return any(marker in text for marker in _CONTEXT_MARKERS)


def _retry_after(response):
    """Seconds from a numeric Retry-After header, else None (HTTP-date forms are ignored)."""
    try:
        value = float(response.headers.get("retry-after", ""))
    except (TypeError, ValueError, AttributeError):
        return None
    return value if 0 <= value < 86400 else None


def _attempt_timeout(cfg, timeouts):
    """Client timeout for the next attempt. Opt-in api.timeout_retry_factor (> 1) lengthens it after each timed-out
    attempt of the same request, up to api.timeout_max_s, so a long generation that exceeded timeout_s can finish
    on retry instead of timing out again. Default (absent or 1): always timeout_s, as before."""
    factor = float(cfg.get("timeout_retry_factor") or 1.0)
    if factor <= 1.0 or not timeouts:
        return cfg["timeout_s"]
    cap = float(cfg.get("timeout_max_s") or cfg["timeout_s"] * factor ** 2)
    return min(cfg["timeout_s"] * factor ** timeouts, max(cap, cfg["timeout_s"]))


def _stream_post(url, body, headers, cfg):
    """Opt-in (api.stream): the same request with server-sent events, so proxies that drop idle long requests
    keep receiving bytes. timeout_s bounds connect and each gap between chunks; api.stream_deadline_s (default
    1800) bounds the whole response. Returns an ordinary chat-completion envelope as an httpx.Response."""
    import httpx as _httpx
    wire = {**body, "stream": True, "stream_options": {"include_usage": True}}
    deadline = time.monotonic() + float(cfg.get("stream_deadline_s", 1800))
    parts, model, usage, finish = [], None, None, None
    with _httpx.stream("POST", url, json=wire, headers=headers, timeout=cfg["timeout_s"]) as response:
        if response.status_code != 200:
            response.read()
            headers = dict(response.headers)
            try:
                text = response.text[:4000].lower()
            except Exception:
                text = ""
            if any(marker in text for marker in _CONTEXT_MARKERS):
                headers["x-playcompass-context-exceeded"] = "1"
            return _httpx.Response(response.status_code, headers=headers, content=b"")
        for line in response.iter_lines():
            if time.monotonic() > deadline:
                raise _httpx.ReadTimeout("stream deadline exceeded")
            line = line.strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            chunk = json.loads(data)
            if not isinstance(chunk, dict):
                raise ValueError("Stream chunk must be an object")
            if isinstance(chunk.get("model"), str):
                model = chunk["model"]
            if isinstance(chunk.get("usage"), dict):
                usage = chunk["usage"]
            for choice in chunk.get("choices") or []:
                delta = choice.get("delta") or {}
                if isinstance(delta.get("content"), str):
                    parts.append(delta["content"])
                finish = choice.get("finish_reason") or finish
    envelope = {"model": model, "choices": [{"message": {"role": "assistant", "content": "".join(parts)},
                                             "finish_reason": finish}],
                **({"usage": usage} if usage is not None else {})}
    return _httpx.Response(200, json=envelope)
