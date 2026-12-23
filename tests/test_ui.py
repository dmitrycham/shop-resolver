import json
import re
import shutil
import subprocess
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app import main as main_module
from app.api.dependencies import get_health_service
from app.main import INDEX_HTML_PATH, STATIC_DIR, create_app
from app.main import app as module_app
from app.schemas.health import HealthResponse
from tests.test_docker_config import (
    _extract_final_stage,
    _find_copy_instruction_offset,
    _get_effective_non_root_user_match,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
FORBIDDEN_SECRET_PREFIXES = ("sk-", "pk-lf-", "sk-lf-", "AIza")
SEEDED_CUSTOMERS = ("user-42", "cust-101", "cust-102", "cust-103", "cust-104")
EXPECTED_SSE_EVENTS = ("token", "replace", "meta", "done", "error")
NODE_BIN = shutil.which("node")


class _HtmlSecurityInspector(HTMLParser):
    """Collect structural tags, external resource attributes, and inline handlers."""

    def __init__(self) -> None:
        super().__init__()
        self.tags: set[str] = set()
        self.external_urls: list[tuple[str, str, str]] = []
        self.inline_event_handlers: list[tuple[str, str]] = []
        self.input_names: set[str] = set()
        self.element_ids: set[str] = set()
        self.option_values: set[str] = set()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        lower_tag = tag.lower()
        self.tags.add(lower_tag)
        for attr_name, attr_value in attrs:
            lower_attr = attr_name.lower()
            value = attr_value or ""
            if lower_attr.startswith("on"):
                self.inline_event_handlers.append((lower_tag, lower_attr))
            if lower_attr in {"src", "href"} and re.match(r"^(?:https?:)?//", value.strip(), re.I):
                self.external_urls.append((lower_tag, lower_attr, value))
            if lower_attr == "id" and value:
                self.element_ids.add(value)
            if lower_tag in {"input", "select", "textarea"} and lower_attr == "name" and value:
                self.input_names.add(value)
            if lower_tag == "option" and lower_attr == "value":
                self.option_values.add(value)


def _extract_script_text(html_text: str) -> str:
    matches = re.findall(
        r"<script\b[^>]*>(.*?)</script>", html_text, flags=re.IGNORECASE | re.DOTALL
    )
    assert matches, "static/index.html must include an inline <script> block"
    return "\n".join(matches)


def _extract_style_text(html_text: str) -> str:
    matches = re.findall(r"<style\b[^>]*>(.*?)</style>", html_text, flags=re.IGNORECASE | re.DOTALL)
    assert matches, "static/index.html must include an inline <style> block"
    return "\n".join(matches)


def test_main_exports_static_paths_and_app_factory() -> None:
    expected_exports = {"INDEX_HTML_PATH", "STATIC_DIR", "app", "create_app", "lifespan"}
    assert expected_exports.issubset(set(main_module.__all__))
    assert STATIC_DIR == REPO_ROOT / "static"
    assert INDEX_HTML_PATH == STATIC_DIR / "index.html"
    assert INDEX_HTML_PATH.is_file()


def test_root_serves_demo_ui_with_expected_headers_and_body() -> None:
    application = create_app()
    expected_html = INDEX_HTML_PATH.read_text(encoding="utf-8")

    with TestClient(application) as client:
        response = client.get("/")

    assert response.status_code == 200
    content_type = response.headers.get("content-type", "")
    assert content_type.lower().startswith("text/html")
    assert "charset=utf-8" in content_type.lower()
    assert response.headers.get("cache-control") == "no-cache"
    assert response.headers.get("x-content-type-options") == "nosniff"
    assert response.text == expected_html


def test_root_serves_custom_index_html_path(tmp_path: Path) -> None:
    custom_html = "<!DOCTYPE html><html><body>Custom UI</body></html>"
    custom_file = tmp_path / "custom_index.html"
    custom_file.write_text(custom_html, encoding="utf-8")

    application = create_app(index_html_path=custom_file)
    with TestClient(application) as client:
        response = client.get("/")

    assert response.status_code == 200
    assert response.headers.get("content-type", "").lower().startswith("text/html")
    assert response.headers.get("cache-control") == "no-cache"
    assert response.headers.get("x-content-type-options") == "nosniff"
    assert response.text == custom_html


def test_root_returns_404_when_index_html_missing_without_leaking_path(tmp_path: Path) -> None:
    missing_path = tmp_path / "private-subdir" / "missing.html"
    application = create_app(index_html_path=missing_path)

    with TestClient(application) as client:
        response = client.get("/")

    assert response.status_code == 404
    assert response.json() == {"detail": "Demo UI asset is unavailable."}
    assert str(tmp_path) not in response.text
    assert "private-subdir" not in response.text
    assert "missing.html" not in response.text


def test_root_returns_404_when_index_html_path_is_directory(tmp_path: Path) -> None:
    application = create_app(index_html_path=tmp_path)

    with TestClient(application) as client:
        response = client.get("/")

    assert response.status_code == 404
    assert response.json() == {"detail": "Demo UI asset is unavailable."}
    assert str(tmp_path) not in response.text


@pytest.mark.parametrize("method", ["POST", "PUT", "DELETE", "PATCH"])
def test_root_rejects_unsupported_http_methods(method: str) -> None:
    application = create_app()

    with TestClient(application) as client:
        response = client.request(method, "/")

    assert response.status_code == 405


def test_root_is_excluded_from_openapi_and_api_routes_remain_registered() -> None:
    application = create_app()

    with TestClient(application) as client:
        openapi_response = client.get("/openapi.json")
        docs_response = client.get("/docs")
        redoc_response = client.get("/redoc")

    assert openapi_response.status_code == 200
    assert docs_response.status_code == 200
    assert redoc_response.status_code == 200

    paths = openapi_response.json().get("paths", {})
    assert "/" not in paths

    expected_api_paths = {
        "/health",
        "/api/v1/tickets",
        "/api/v1/chat",
        "/api/v1/chat/stream",
        "/api/v1/threads/{thread_id}/history",
    }
    assert expected_api_paths.issubset(set(paths.keys()))


def test_static_index_html_is_valid_self_contained_utf8_document() -> None:
    assert INDEX_HTML_PATH.is_file(), "static/index.html must exist"
    html_text = INDEX_HTML_PATH.read_text(encoding="utf-8")

    assert html_text.lstrip().startswith("<!DOCTYPE html>")
    inspector = _HtmlSecurityInspector()
    inspector.feed(html_text)
    inspector.close()

    assert {"html", "head", "body", "style", "script"}.issubset(inspector.tags)
    assert inspector.external_urls == [], (
        f"static/index.html must not load external resources: {inspector.external_urls}"
    )
    assert inspector.inline_event_handlers == [], (
        f"static/index.html must not use inline event handlers: {inspector.inline_event_handlers}"
    )


def test_static_index_html_references_backend_endpoints() -> None:
    script_text = _extract_script_text(INDEX_HTML_PATH.read_text(encoding="utf-8"))

    assert "/health" in script_text
    assert "/api/v1/health" not in script_text
    assert "/api/v1/chat/stream" in script_text
    assert "/api/v1/threads/" in script_text
    assert "/history" in script_text
    assert "/api/v1/tickets" in script_text


@pytest.mark.parametrize("event_type", EXPECTED_SSE_EVENTS)
def test_static_index_html_handles_each_sse_event_type(event_type: str) -> None:
    script_text = _extract_script_text(INDEX_HTML_PATH.read_text(encoding="utf-8"))
    assert re.search(rf'case\s+["\']{re.escape(event_type)}["\']\s*:', script_text) is not None


def test_static_index_html_supports_incremental_streaming_and_abort_controller() -> None:
    script_text = _extract_script_text(INDEX_HTML_PATH.read_text(encoding="utf-8"))

    assert "AbortController" in script_text
    assert ".abort()" in script_text
    assert "getReader" in script_text
    assert "TextDecoder" in script_text


def test_static_index_html_exposes_session_controls_scenarios_and_metadata_ui() -> None:
    html_text = INDEX_HTML_PATH.read_text(encoding="utf-8")
    inspector = _HtmlSecurityInspector()
    inspector.feed(html_text)
    inspector.close()

    assert {"customer_id", "thread_id"}.issubset(inspector.input_names)
    assert set(SEEDED_CUSTOMERS).issubset(inspector.option_values)
    assert "__custom__" in inspector.option_values
    assert {
        "health-pill",
        "new-thread-btn",
        "load-history-btn",
        "send-btn",
        "stop-btn",
        "tickets-list",
        "scenario-list",
    }.issubset(inspector.element_ids)

    script_text = _extract_script_text(html_text)
    assert "user-42" in script_text
    assert "SR-2026-1001" in script_text
    assert "Returns Policy" in script_text
    assert "Catalog Search" in script_text
    assert "Order Status" in script_text
    assert "Create Support Ticket" in script_text
    assert "Out of Scope" in script_text

    assert "inline-citation" in html_text
    assert "intent-badge" in script_text
    assert "ticket-badge" in script_text
    assert "ticket_code" in script_text
    assert "source-list" in script_text


@pytest.mark.parametrize(
    "forbidden_pattern",
    [
        r"\binnerHTML\b",
        r"\bouterHTML\b",
        r"\binsertAdjacentHTML\b",
        r"\bdocument\.write\s*\(",
        r"\beval\s*\(",
        r"\bnew\s+Function\s*\(",
        r"dangerouslySetInnerHTML",
        r"javascript:",
    ],
)
def test_static_index_html_contains_zero_unsafe_dom_sinks(forbidden_pattern: str) -> None:
    html_text = INDEX_HTML_PATH.read_text(encoding="utf-8")
    assert re.search(forbidden_pattern, html_text) is None, (
        f"Forbidden unsafe DOM/JS sink matched in static/index.html: {forbidden_pattern}"
    )


def test_static_index_html_has_no_external_urls_or_secret_prefixes() -> None:
    html_text = INDEX_HTML_PATH.read_text(encoding="utf-8")
    style_text = _extract_style_text(html_text)

    assert (
        re.search(r"(?:src|href)\s*=\s*['\"]?(?:https?:)?//", html_text, flags=re.IGNORECASE)
        is None
    )
    assert (
        re.search(r"@import\s+(?:url\()?['\"]?(?:https?:)?//", style_text, flags=re.IGNORECASE)
        is None
    )
    assert re.search(r"url\(\s*['\"]?(?:https?:)?//", style_text, flags=re.IGNORECASE) is None

    for prefix in FORBIDDEN_SECRET_PREFIXES:
        assert prefix not in html_text


def test_dockerfile_copies_static_before_chown_and_non_root_user() -> None:
    dockerfile_text = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
    runtime_stage = _extract_final_stage(dockerfile_text)

    static_offset = _find_copy_instruction_offset(
        runtime_stage,
        expected_source="static",
        expected_dest="./static",
    )
    user_match = _get_effective_non_root_user_match(runtime_stage)
    chown_match = re.search(r"chown\s+-R\s+appuser:appuser\s+/app", runtime_stage)

    assert static_offset is not None, "Dockerfile must copy static/ to ./static"
    assert chown_match is not None, "Dockerfile must chown /app to appuser"
    assert static_offset < chown_match.start(), "COPY static ./static must run before chown"
    assert static_offset < user_match.start(), "COPY static ./static must run before USER appuser"


def test_dockerignore_does_not_exclude_static_directory() -> None:
    entries = {
        line.strip().rstrip("/")
        for line in (REPO_ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    assert "static" not in entries
    assert "static/index.html" not in entries


def test_module_level_app_singleton_serves_demo_ui() -> None:
    expected_html = INDEX_HTML_PATH.read_text(encoding="utf-8")

    with TestClient(module_app) as client:
        response = client.get("/")

    assert response.status_code == 200
    assert response.headers.get("content-type", "").lower().startswith("text/html")
    assert response.headers.get("cache-control") == "no-cache"
    assert response.headers.get("x-content-type-options") == "nosniff"
    assert response.text == expected_html


def test_root_returns_404_if_index_html_removed_after_app_creation(tmp_path: Path) -> None:
    temp_html = tmp_path / "ephemeral_ui.html"
    temp_html.write_text("<!DOCTYPE html><html><body>Temporary</body></html>", encoding="utf-8")
    application = create_app(index_html_path=temp_html)

    with TestClient(application) as client:
        first_response = client.get("/")
        assert first_response.status_code == 200

        temp_html.unlink()
        second_response = client.get("/")

    assert second_response.status_code == 404
    assert second_response.json() == {"detail": "Demo UI asset is unavailable."}
    assert str(tmp_path) not in second_response.text
    assert "ephemeral_ui.html" not in second_response.text


def test_root_and_health_route_coexist_cleanly() -> None:
    class _HealthyServiceStub:
        def check_health(self) -> HealthResponse:
            return HealthResponse(status="ok", db="connected")

    application = create_app()
    application.dependency_overrides[get_health_service] = lambda: _HealthyServiceStub()

    with TestClient(application) as client:
        ui_response = client.get("/")
        health_response = client.get("/health")

    assert ui_response.status_code == 200
    assert ui_response.headers.get("content-type", "").lower().startswith("text/html")
    assert health_response.status_code == 200
    assert health_response.json() == {"status": "ok", "db": "connected"}


_NODE_DOM_HARNESS = r"""
const fs = require("node:fs");
const vm = require("node:vm");

const payload = JSON.parse(fs.readFileSync(0, "utf8"));

class FakeClassList {
  constructor(el) {
    this._el = el;
  }
  _classes() {
    return (this._el._className || "").split(/\s+/).filter(Boolean);
  }
  _set(list) {
    this._el._className = list.join(" ");
  }
  add(...names) {
    const set = new Set(this._classes());
    for (const n of names) {
      if (n) set.add(n);
    }
    this._set([...set]);
  }
  remove(...names) {
    const removeSet = new Set(names);
    this._set(this._classes().filter((c) => !removeSet.has(c)));
  }
  toggle(name, force) {
    const has = this.contains(name);
    const shouldHave = force === undefined ? !has : Boolean(force);
    if (shouldHave) {
      this.add(name);
    } else {
      this.remove(name);
    }
    return shouldHave;
  }
  contains(name) {
    return this._classes().includes(name);
  }
}

class FakeTextNode {
  constructor(text) {
    this.nodeType = 3;
    this.textContent = String(text);
    this.parentNode = null;
  }
}

class FakeElement {
  constructor(tagName, id = "") {
    this.nodeType = 1;
    this.tagName = String(tagName).toUpperCase();
    this.id = id;
    this._className = "";
    this.classList = new FakeClassList(this);
    this.attributes = Object.create(null);
    if (id) {
      this.attributes.id = id;
    }
    this.childNodes = [];
    this.parentNode = null;
    this.listeners = Object.create(null);
    this.value = "";
    this.disabled = false;
    this.type = "";
    this.scrollTop = 0;
    this.scrollHeight = 100;
    this.focused = false;
    this.selected = false;
  }
  get className() {
    return this._className;
  }
  set className(val) {
    this._className = String(val || "");
  }
  get children() {
    return this.childNodes.filter((n) => n.nodeType === 1);
  }
  get textContent() {
    return this.childNodes.map((n) => n.textContent).join("");
  }
  set textContent(val) {
    this.childNodes = [];
    const str = String(val ?? "");
    if (str.length > 0) {
      this.appendChild(new FakeTextNode(str));
    }
  }
  setAttribute(name, val) {
    this.attributes[String(name)] = String(val);
    if (name === "id") {
      this.id = String(val);
    }
  }
  getAttribute(name) {
    return Object.prototype.hasOwnProperty.call(this.attributes, name)
      ? this.attributes[name]
      : null;
  }
  appendChild(node) {
    node.parentNode = this;
    this.childNodes.push(node);
    return node;
  }
  replaceChildren(...nodes) {
    for (const child of this.childNodes) {
      child.parentNode = null;
    }
    this.childNodes = [];
    for (const node of nodes) {
      this.appendChild(node);
    }
  }
  addEventListener(type, fn) {
    if (!this.listeners[type]) {
      this.listeners[type] = [];
    }
    this.listeners[type].push(fn);
  }
  dispatchEvent(type, eventObj = {}) {
    const evt = Object.assign(
      {
        type,
        preventDefault() {
          this.defaultPrevented = true;
        },
        defaultPrevented: false,
      },
      eventObj
    );
    const fns = this.listeners[type] || [];
    for (const fn of fns) {
      fn.call(this, evt);
    }
    return evt;
  }
  click() {
    if (this.disabled) {
      return;
    }
    this.dispatchEvent("click");
  }
  focus() {
    this.focused = true;
  }
  select() {
    this.selected = true;
  }
  querySelectorAll(selector) {
    const results = [];
    const matchNode = (el) => {
      if (selector.startsWith(".")) {
        return el.classList.contains(selector.slice(1));
      }
      if (selector.startsWith("[") && selector.endsWith("]")) {
        const inner = selector.slice(1, -1);
        const eqIdx = inner.indexOf("=");
        if (eqIdx === -1) {
          return el.getAttribute(inner) !== null;
        }
        const attr = inner.slice(0, eqIdx).trim();
        const rawVal = inner.slice(eqIdx + 1).trim().replace(/^["']|["']$/g, "");
        return el.getAttribute(attr) === rawVal;
      }
      return el.tagName === selector.toUpperCase();
    };
    const walk = (node) => {
      for (const child of node.childNodes) {
        if (child.nodeType === 1) {
          if (matchNode(child)) {
            results.push(child);
          }
          walk(child);
        }
      }
    };
    walk(this);
    return results;
  }
  querySelector(selector) {
    return this.querySelectorAll(selector)[0] || null;
  }
}

const elementsById = Object.create(null);
function registerElement(tag, id, init = {}) {
  const el = new FakeElement(tag, id);
  Object.assign(el, init);
  elementsById[id] = el;
  return el;
}

registerElement("button", "theme-toggle-btn", { className: "theme-toggle" });
registerElement("button", "health-pill", { className: "health-pill" });
registerElement("span", "health-label");
registerElement("select", "customer-preset", { value: "user-42" });
registerElement("input", "customer-id-input", { value: "user-42" });
registerElement("input", "thread-id-input", { value: "" });
registerElement("button", "new-thread-btn");
registerElement("button", "load-history-btn");
registerElement("div", "scenario-list");
registerElement("button", "refresh-tickets-btn");
registerElement("div", "tickets-list");
registerElement("span", "active-customer-display", { textContent: "user-42" });
registerElement("span", "active-thread-display");
registerElement("span", "stream-indicator", { className: "stream-indicator hidden" });
registerElement("div", "banner-area");
registerElement("div", "transcript");
registerElement("form", "composer-form");
registerElement("textarea", "message-input", { value: "" });
registerElement("button", "send-btn");
registerElement("button", "stop-btn", { disabled: true });

const documentElement = new FakeElement("html");
documentElement.setAttribute("data-theme", "dark");

const storageMap = new Map();
const localStorageStub = {
  getItem(key) {
    return storageMap.has(String(key)) ? storageMap.get(String(key)) : null;
  },
  setItem(key, val) {
    storageMap.set(String(key), String(val));
  },
  removeItem(key) {
    storageMap.delete(String(key));
  },
};

const documentStub = {
  documentElement,
  getElementById(id) {
    return elementsById[id] || null;
  },
  createElement(tag) {
    return new FakeElement(tag);
  },
  createTextNode(text) {
    return new FakeTextNode(text);
  },
};

function createDeferred() {
  let resolve;
  let reject;
  const promise = new Promise((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

async function flushMicrotasks(rounds = 4) {
  for (let i = 0; i < rounds; i += 1) {
    await new Promise((resolve) => setImmediate(resolve));
  }
}

function makeJsonResponse(status, body) {
  return {
    ok: status >= 200 && status < 300,
    status,
    async json() {
      return body;
    },
    async text() {
      return JSON.stringify(body);
    },
  };
}

function makeStreamResponse(chunks, signal, { holdAfterChunk = -1, gate = null } = {}) {
  const encoder = new TextEncoder();
  let idx = 0;
  return {
    ok: true,
    status: 200,
    body: {
      getReader() {
        return {
          async read() {
            if (signal && signal.aborted) {
              const err = new Error("Aborted");
              err.name = "AbortError";
              throw err;
            }
            if (holdAfterChunk >= 0 && idx === holdAfterChunk && gate) {
              await new Promise((resolve, reject) => {
                const onAbort = () => {
                  const err = new Error("Aborted");
                  err.name = "AbortError";
                  reject(err);
                };
                if (signal) {
                  if (signal.aborted) {
                    onAbort();
                    return;
                  }
                  signal.addEventListener("abort", onAbort, { once: true });
                }
                gate.promise.then(() => {
                  if (signal) {
                    signal.removeEventListener("abort", onAbort);
                  }
                  resolve();
                });
              });
            }
            if (idx >= chunks.length) {
              return { done: true, value: undefined };
            }
            const chunk = chunks[idx];
            idx += 1;
            return { done: false, value: encoder.encode(chunk) };
          },
        };
      },
    },
  };
}

const fetchCalls = [];
let fetchHandler = async (url) => {
  if (url === "/health") {
    return makeJsonResponse(200, { status: "ok", db: "connected" });
  }
  if (url.startsWith("/api/v1/tickets")) {
    return makeJsonResponse(200, []);
  }
  return makeJsonResponse(404, { detail: "Not mocked: " + url });
};

const sandbox = {
  document: documentStub,
  window: { crypto: globalThis.crypto, localStorage: localStorageStub },
  console,
  AbortController,
  TextDecoder,
  TextEncoder,
  Uint8Array,
  URL,
  encodeURIComponent,
  setTimeout,
  clearTimeout,
  fetch: (url, options = {}) => {
    fetchCalls.push({ url, options });
    return fetchHandler(url, options);
  },
};
sandbox.globalThis = sandbox;

const helpers = {
  elementsById,
  documentElement,
  localStorage: localStorageStub,
  fetchCalls,
  setFetchHandler(fn) {
    fetchHandler = fn;
  },
  bootUi() {
    vm.runInNewContext(payload.uiScript, sandbox, { filename: "static/index.html" });
  },
  createDeferred,
  flushMicrotasks,
  makeJsonResponse,
  makeStreamResponse,
};

const scenarioFn = new Function(
  "helpers",
  "return (async () => {\n" + payload.scenarioScript + "\n})();"
);

scenarioFn(helpers)
  .then((result) => {
    process.stdout.write(JSON.stringify({ ok: true, result: result ?? null }));
  })
  .catch((err) => {
    process.stderr.write(String(err && err.stack ? err.stack : err));
    process.exit(1);
  });
"""


def _run_ui_js_scenario(scenario_script: str) -> dict[str, Any]:
    """Execute a behavioral scenario against static/index.html's inline script in Node."""
    assert NODE_BIN is not None, "node runtime is required for JS behavioral tests"
    ui_script = _extract_script_text(INDEX_HTML_PATH.read_text(encoding="utf-8"))
    stdin_payload = json.dumps({"uiScript": ui_script, "scenarioScript": scenario_script})
    completed = subprocess.run(
        [NODE_BIN, "-e", _NODE_DOM_HARNESS],
        input=stdin_payload,
        text=True,
        capture_output=True,
        check=False,
        timeout=15,
    )
    assert completed.returncode == 0, (
        f"Node UI scenario failed (exit {completed.returncode}):\n"
        f"STDERR:\n{completed.stderr}\nSTDOUT:\n{completed.stdout}"
    )
    parsed: dict[str, Any] = json.loads(completed.stdout)
    assert parsed.get("ok") is True
    result = parsed.get("result")
    return result if isinstance(result, dict) else {}


@pytest.mark.skipif(NODE_BIN is None, reason="node runtime is not available")
def test_static_index_html_inline_script_has_valid_javascript_syntax(tmp_path: Path) -> None:
    assert NODE_BIN is not None
    script_file = tmp_path / "inline_ui.js"
    script_file.write_text(
        _extract_script_text(INDEX_HTML_PATH.read_text(encoding="utf-8")),
        encoding="utf-8",
    )
    completed = subprocess.run(
        [NODE_BIN, "--check", str(script_file)],
        text=True,
        capture_output=True,
        check=False,
        timeout=10,
    )
    assert completed.returncode == 0, f"Invalid JS syntax in static/index.html:\n{completed.stderr}"


@pytest.mark.skipif(NODE_BIN is None, reason="node runtime is not available")
def test_ui_js_sse_streaming_all_events_chunk_splits_citations_and_xss_safety() -> None:
    result = _run_ui_js_scenario(
        r"""
        let ticketFetchCount = 0;
        let lastStreamRequest = null;

        helpers.setFetchHandler(async (url, options) => {
          if (url === "/health") {
            return helpers.makeJsonResponse(200, { status: "ok", db: "connected" });
          }
          if (url.startsWith("/api/v1/tickets")) {
            ticketFetchCount += 1;
            return helpers.makeJsonResponse(200, [
              {
                ticket_code: "TKT-9001",
                category: "return",
                status: "open",
                order_number: "SR-2026-1001",
                summary: "Defective <img src=x onerror=alert(1)> earcup",
                created_at: "2026-03-01T12:00:00Z",
              },
            ]);
          }
          if (url === "/api/v1/chat/stream") {
            lastStreamRequest = JSON.parse(options.body);
            const replaceData = JSON.stringify({
              content:
                "Final policy [returns_policy.md] and " +
                "[manual_voltcore_powerbank_20k.pdf (page 3)] <img src=x onerror=alert(1)>",
            });
            const metaData = JSON.stringify({
              intent: "order_support",
              ticket_code: "TKT-9001",
              sources: [
                "returns_policy.md",
                "manual_voltcore_powerbank_20k.pdf (page 3)",
              ],
            });
            // Split frames across awkward boundaries: mid-JSON, split \r\n\r\n, heartbeat
            const chunks = [
              ": keepalive heartbeat\r\n\r",
              "\nevent: token\ndata: {\"content\":\"Draft \"}\n\n",
              "event: token\ndata: {\"con",
              "tent\":\"answer\"}\r\n\r\n",
              "event: replace\ndata: " + replaceData + "\n\n",
              "event: meta\ndata: " + metaData + "\n\n",
              "event: done\ndata: {}\n\n",
            ];
            return helpers.makeStreamResponse(chunks, options.signal);
          }
          return helpers.makeJsonResponse(404, { detail: "Unexpected URL" });
        });

        helpers.bootUi();
        await helpers.flushMicrotasks();

        const ticketsBeforeStream = ticketFetchCount;
        const msgInput = helpers.elementsById["message-input"];
        msgInput.value = "Open return ticket for SR-2026-1001";
        helpers.elementsById["composer-form"].dispatchEvent("submit");
        await helpers.flushMicrotasks(20);

        const transcript = helpers.elementsById["transcript"];
        const assistantBody = transcript.querySelector(".assistant-body");
        const citations = assistantBody
          .querySelectorAll(".inline-citation")
          .map((n) => n.textContent);
        const imgs = transcript.querySelectorAll("img");
        const intentBadge = transcript.querySelector('[data-testid="intent-badge"]');
        const ticketBadge = transcript.querySelector('[data-testid="ticket-badge"]');
        const sourceChips = transcript
          .querySelectorAll(".source-chip")
          .map((n) => n.textContent);

        return {
          lastStreamRequest,
          bodyText: assistantBody.textContent,
          stillStreamingClass: assistantBody.classList.contains("is-streaming"),
          citations,
          imgCount: imgs.length,
          intentText: intentBadge ? intentBadge.textContent : null,
          intentAttr: intentBadge ? intentBadge.getAttribute("data-intent") : null,
          ticketBadgeText: ticketBadge ? ticketBadge.textContent : null,
          sourceChips,
          ticketsRefreshedAfterMeta: ticketFetchCount > ticketsBeforeStream,
          sendDisabled: helpers.elementsById["send-btn"].disabled,
          stopDisabled: helpers.elementsById["stop-btn"].disabled,
          streamIndicatorHidden:
            helpers.elementsById["stream-indicator"].classList.contains("hidden"),
          ticketSummaryText: helpers.elementsById["tickets-list"].textContent,
        };
        """
    )

    assert result["lastStreamRequest"]["customer_id"] == "user-42"
    assert result["lastStreamRequest"]["message"] == "Open return ticket for SR-2026-1001"
    assert result["lastStreamRequest"]["thread_id"].startswith("demo-user-42-")
    assert result["bodyText"] == (
        "Final policy [returns_policy.md] and [manual_voltcore_powerbank_20k.pdf (page 3)] "
        "<img src=x onerror=alert(1)>"
    )
    assert result["citations"] == [
        "[returns_policy.md]",
        "[manual_voltcore_powerbank_20k.pdf (page 3)]",
    ]
    assert result["imgCount"] == 0
    assert result["intentText"] == "Intent: order_support"
    assert result["intentAttr"] == "order_support"
    assert result["ticketBadgeText"] == "Ticket: TKT-9001"
    assert result["sourceChips"] == [
        "returns_policy.md",
        "manual_voltcore_powerbank_20k.pdf (page 3)",
    ]
    assert result["ticketsRefreshedAfterMeta"] is True
    assert result["stillStreamingClass"] is False
    assert result["sendDisabled"] is False
    assert result["stopDisabled"] is True
    assert result["streamIndicatorHidden"] is True
    assert "<img src=x onerror=alert(1)>" in result["ticketSummaryText"]


@pytest.mark.skipif(NODE_BIN is None, reason="node runtime is not available")
def test_ui_js_sse_error_event_and_http_error_responses_preserve_prior_turns() -> None:
    result = _run_ui_js_scenario(
        r"""
        let streamAttempt = 0;

        helpers.setFetchHandler(async (url, options) => {
          if (url === "/health") {
            return helpers.makeJsonResponse(200, { status: "ok", db: "connected" });
          }
          if (url.startsWith("/api/v1/tickets")) {
            return helpers.makeJsonResponse(200, []);
          }
          if (url === "/api/v1/chat/stream") {
            streamAttempt += 1;
            if (streamAttempt === 1) {
              return helpers.makeStreamResponse(
                [
                  "event: token\ndata: {\"content\":\"First turn ok\"}\n\n",
                  "event: done\ndata: {}\n\n",
                ],
                options.signal
              );
            }
            if (streamAttempt === 2) {
              return helpers.makeStreamResponse(
                ["event: error\ndata: {\"detail\":\"Upstream model timed out\"}\n\n"],
                options.signal
              );
            }
            if (streamAttempt === 3) {
              return helpers.makeJsonResponse(422, {
                detail: [
                  {
                    loc: ["body", "message"],
                    msg: "String should have at least 1 character",
                  },
                ],
              });
            }
            return helpers.makeJsonResponse(403, {
              detail: "Thread belongs to another customer.",
            });
          }
          return helpers.makeJsonResponse(404, { detail: "Unexpected" });
        });

        helpers.bootUi();
        await helpers.flushMicrotasks();

        const form = helpers.elementsById["composer-form"];
        const input = helpers.elementsById["message-input"];

        input.value = "First turn";
        form.dispatchEvent("submit");
        await helpers.flushMicrotasks(16);

        input.value = "Trigger SSE error";
        form.dispatchEvent("submit");
        await helpers.flushMicrotasks(16);

        input.value = "Trigger 422";
        form.dispatchEvent("submit");
        await helpers.flushMicrotasks(16);
        const bannerAfter422 = helpers.elementsById["banner-area"].textContent;

        input.value = "Trigger 403";
        form.dispatchEvent("submit");
        await helpers.flushMicrotasks(16);
        const bannerAfter403 = helpers.elementsById["banner-area"].textContent;

        const transcript = helpers.elementsById["transcript"];
        const turnErrors = transcript.querySelectorAll(".turn-error").map((n) => n.textContent);
        const assistantBodies = transcript
          .querySelectorAll(".assistant-body")
          .map((n) => n.textContent);

        return {
          turnErrors,
          assistantBodies,
          bannerAfter422,
          bannerAfter403,
        };
        """
    )

    assert result["assistantBodies"][0] == "First turn ok"
    assert len(result["assistantBodies"]) == 4
    assert result["turnErrors"] == [
        "Upstream model timed out",
        "body.message: String should have at least 1 character",
        "Thread belongs to another customer.",
    ]
    assert "body.message: String should have at least 1 character" in result["bannerAfter422"]
    assert "Thread belongs to another customer." in result["bannerAfter403"]


@pytest.mark.skipif(NODE_BIN is None, reason="node runtime is not available")
def test_ui_js_stream_cancellation_with_stop_button() -> None:
    result = _run_ui_js_scenario(
        r"""
        const gate = helpers.createDeferred();
        let capturedSignal = null;

        helpers.setFetchHandler(async (url, options) => {
          if (url === "/health") {
            return helpers.makeJsonResponse(200, { status: "ok", db: "connected" });
          }
          if (url.startsWith("/api/v1/tickets")) {
            return helpers.makeJsonResponse(200, []);
          }
          if (url === "/api/v1/chat/stream") {
            capturedSignal = options.signal;
            return helpers.makeStreamResponse(
              [
                "event: token\ndata: {\"content\":\"Partial response\"}\n\n",
                "event: token\ndata: {\"content\":\" should not appear\"}\n\n",
              ],
              options.signal,
              { holdAfterChunk: 1, gate }
            );
          }
          return helpers.makeJsonResponse(404, {});
        });

        helpers.bootUi();
        await helpers.flushMicrotasks();

        helpers.elementsById["message-input"].value = "Stream and stop";
        helpers.elementsById["composer-form"].dispatchEvent("submit");
        await helpers.flushMicrotasks(12);

        const stopEnabledMidStream = !helpers.elementsById["stop-btn"].disabled;
        const sendDisabledMidStream = helpers.elementsById["send-btn"].disabled;

        helpers.elementsById["stop-btn"].click();
        await helpers.flushMicrotasks(16);

        const transcript = helpers.elementsById["transcript"];
        const turnNote = transcript.querySelector(".turn-note");
        const turnError = transcript.querySelector(".turn-error");

        return {
          stopEnabledMidStream,
          sendDisabledMidStream,
          signalAborted: capturedSignal ? capturedSignal.aborted : false,
          bodyText: transcript.querySelector(".assistant-body").textContent,
          turnNoteText: turnNote ? turnNote.textContent : null,
          hasTurnError: turnError !== null,
          bannerText: helpers.elementsById["banner-area"].textContent,
          stopDisabledAfter: helpers.elementsById["stop-btn"].disabled,
          sendDisabledAfter: helpers.elementsById["send-btn"].disabled,
        };
        """
    )

    assert result["stopEnabledMidStream"] is True
    assert result["sendDisabledMidStream"] is True
    assert result["signalAborted"] is True
    assert result["bodyText"] == "Partial response"
    assert result["turnNoteText"] == "Stream stopped by user."
    assert result["hasTurnError"] is False
    assert result["bannerText"] == ""
    assert result["stopDisabledAfter"] is True
    assert result["sendDisabledAfter"] is False


@pytest.mark.skipif(NODE_BIN is None, reason="node runtime is not available")
def test_ui_js_stale_history_fetch_does_not_clobber_new_thread_or_active_stream() -> None:
    result = _run_ui_js_scenario(
        r"""
        const historyDeferred1 = helpers.createDeferred();
        const historyDeferred2 = helpers.createDeferred();
        const streamGate = helpers.createDeferred();
        let historyCallCount = 0;
        const historySignals = [];

        helpers.setFetchHandler(async (url, options) => {
          if (url === "/health") {
            return helpers.makeJsonResponse(200, { status: "ok", db: "connected" });
          }
          if (url.startsWith("/api/v1/tickets")) {
            return helpers.makeJsonResponse(200, []);
          }
          if (url.startsWith("/api/v1/threads/")) {
            historyCallCount += 1;
            historySignals.push(options.signal);
            if (historyCallCount === 1) {
              return historyDeferred1.promise;
            }
            return historyDeferred2.promise;
          }
          if (url === "/api/v1/chat/stream") {
            return helpers.makeStreamResponse(
              [
                "event: token\ndata: {\"content\":\"Live token 1 \"}\n\n",
                "event: token\ndata: {\"content\":\"Live token 2\"}\n\n",
                "event: done\ndata: {}\n\n",
              ],
              options.signal,
              { holdAfterChunk: 1, gate: streamGate }
            );
          }
          return helpers.makeJsonResponse(404, {});
        });

        helpers.bootUi();
        await helpers.flushMicrotasks();

        // Scenario A: Load History for thread-A, then New Thread before it resolves
        helpers.elementsById["thread-id-input"].value = "thread-A";
        helpers.elementsById["load-history-btn"].click();
        await helpers.flushMicrotasks(4);

        helpers.elementsById["new-thread-btn"].click();
        const newThreadId = helpers.elementsById["active-thread-display"].textContent;

        // Even if thread-A's response resolves late (past fetch), it must be ignored
        historyDeferred1.resolve(
          helpers.makeJsonResponse(200, [
            { role: "user", content: "Old thread A user" },
            { role: "assistant", content: "Old thread A reply" },
          ])
        );
        await helpers.flushMicrotasks(12);

        const afterStaleHistoryNewThread = {
          signalAborted: historySignals[0].aborted,
          activeThread: helpers.elementsById["active-thread-display"].textContent,
          expectedThread: newThreadId,
          hasEmptyState: helpers.elementsById["transcript"].querySelector(".empty-state") !== null,
          transcriptText: helpers.elementsById["transcript"].textContent,
        };

        // Scenario B: Click Load History for thread-old, then click Quick Demo Scenario to stream
        helpers.elementsById["thread-id-input"].value = "thread-old";
        helpers.elementsById["load-history-btn"].click();
        await helpers.flushMicrotasks(4);

        const scenarioButtons = helpers.elementsById["scenario-list"].querySelectorAll("button");
        scenarioButtons[0].click();
        await helpers.flushMicrotasks(12);

        // Stale history returns empty while streaming: must NOT wipe/detach live stream
        historyDeferred2.resolve(helpers.makeJsonResponse(200, []));
        await helpers.flushMicrotasks(12);

        // Now deliver remaining streaming tokens and finish
        streamGate.resolve();
        await helpers.flushMicrotasks(16);

        const liveAssistantBody = helpers.elementsById["transcript"].querySelector(
          ".assistant-body"
        );
        const bannerText = helpers.elementsById["banner-area"].textContent;

        return {
          afterStaleHistoryNewThread,
          secondHistorySignalAborted: historySignals[1].aborted,
          liveStreamTextInDom: liveAssistantBody ? liveAssistantBody.textContent : null,
          liveTranscriptHasOldNotice: bannerText.includes("thread-old"),
        };
        """
    )

    scenario_a = result["afterStaleHistoryNewThread"]
    assert scenario_a["signalAborted"] is True
    assert scenario_a["activeThread"] == scenario_a["expectedThread"]
    assert scenario_a["activeThread"] != "thread-A"
    assert scenario_a["hasEmptyState"] is True
    assert "Old thread A" not in scenario_a["transcriptText"]

    assert result["secondHistorySignalAborted"] is True
    assert result["liveStreamTextInDom"] == "Live token 1 Live token 2"
    assert result["liveTranscriptHasOldNotice"] is False


@pytest.mark.skipif(NODE_BIN is None, reason="node runtime is not available")
def test_ui_js_thread_transitions_clear_transcript_and_preserve_context_on_failed_history() -> None:
    result = _run_ui_js_scenario(
        r"""
        let historyMode = "fail-500";

        helpers.setFetchHandler(async (url, options) => {
          if (url === "/health") {
            return helpers.makeJsonResponse(200, { status: "ok", db: "connected" });
          }
          if (url.startsWith("/api/v1/tickets")) {
            return helpers.makeJsonResponse(200, []);
          }
          if (url === "/api/v1/chat/stream") {
            const body = JSON.parse(options.body);
            const tokenData = JSON.stringify({ content: "Reply for " + body.thread_id });
            return helpers.makeStreamResponse(
              [
                "event: token\ndata: " + tokenData + "\n\n",
                "event: done\ndata: {}\n\n",
              ],
              options.signal
            );
          }
          if (url.startsWith("/api/v1/threads/")) {
            if (historyMode === "fail-500") {
              return helpers.makeJsonResponse(500, { detail: "Checkpointer unavailable" });
            }
            if (historyMode === "network-error") {
              throw new Error("Socket closed");
            }
            return helpers.makeJsonResponse(200, [
              { role: "user", content: "History user prompt" },
              { role: "assistant", content: "History answer [returns_policy.md]" },
            ]);
          }
          return helpers.makeJsonResponse(404, {});
        });

        helpers.bootUi();
        await helpers.flushMicrotasks();

        // Populate thread-A with a real turn
        const initialThreadId = helpers.elementsById["active-thread-display"].textContent;
        helpers.elementsById["message-input"].value = "Hello on initial thread";
        helpers.elementsById["composer-form"].dispatchEvent("submit");
        await helpers.flushMicrotasks(16);

        // Attempt Load History for thread-B when server returns 500
        helpers.elementsById["thread-id-input"].value = "thread-B";
        helpers.elementsById["load-history-btn"].click();
        await helpers.flushMicrotasks(12);

        const after500 = {
          activeThread: helpers.elementsById["active-thread-display"].textContent,
          transcriptText: helpers.elementsById["transcript"].textContent,
          bannerText: helpers.elementsById["banner-area"].textContent,
        };

        // Attempt Load History for thread-B on network failure
        historyMode = "network-error";
        helpers.elementsById["load-history-btn"].click();
        await helpers.flushMicrotasks(12);

        const afterNetworkErr = {
          activeThread: helpers.elementsById["active-thread-display"].textContent,
          transcriptText: helpers.elementsById["transcript"].textContent,
          bannerText: helpers.elementsById["banner-area"].textContent,
        };

        // Now succeed loading thread-B history
        historyMode = "ok";
        helpers.elementsById["load-history-btn"].click();
        await helpers.flushMicrotasks(12);

        const afterSuccess = {
          activeThread: helpers.elementsById["active-thread-display"].textContent,
          transcriptText: helpers.elementsById["transcript"].textContent,
          citations: helpers.elementsById["transcript"]
            .querySelectorAll(".inline-citation")
            .map((n) => n.textContent),
          bannerText: helpers.elementsById["banner-area"].textContent,
        };

        // Change thread via threadInput change event -> must clear previous transcript
        helpers.elementsById["thread-id-input"].value = "thread-C";
        helpers.elementsById["thread-id-input"].dispatchEvent("change");

        const afterThreadChange = {
          activeThread: helpers.elementsById["active-thread-display"].textContent,
          hasEmptyState: helpers.elementsById["transcript"].querySelector(".empty-state") !== null,
          transcriptText: helpers.elementsById["transcript"].textContent,
        };

        // Send a turn on thread-C, then change threadInput directly to thread-D and send
        helpers.elementsById["message-input"].value = "Message on C";
        helpers.elementsById["composer-form"].dispatchEvent("submit");
        await helpers.flushMicrotasks(16);

        helpers.elementsById["thread-id-input"].value = "thread-D";
        helpers.elementsById["message-input"].value = "Message on D";
        helpers.elementsById["composer-form"].dispatchEvent("submit");
        await helpers.flushMicrotasks(16);

        const afterSendOnNewThread = {
          activeThread: helpers.elementsById["active-thread-display"].textContent,
          transcriptText: helpers.elementsById["transcript"].textContent,
        };

        return {
          initialThreadId,
          after500,
          afterNetworkErr,
          afterSuccess,
          afterThreadChange,
          afterSendOnNewThread,
        };
        """
    )

    initial_thread = result["initialThreadId"]
    assert result["after500"]["activeThread"] == initial_thread
    assert f"Reply for {initial_thread}" in result["after500"]["transcriptText"]
    assert "Checkpointer unavailable" in result["after500"]["bannerText"]

    assert result["afterNetworkErr"]["activeThread"] == initial_thread
    assert f"Reply for {initial_thread}" in result["afterNetworkErr"]["transcriptText"]
    assert "Network error" in result["afterNetworkErr"]["bannerText"]

    assert result["afterSuccess"]["activeThread"] == "thread-B"
    assert "History user prompt" in result["afterSuccess"]["transcriptText"]
    assert f"Reply for {initial_thread}" not in result["afterSuccess"]["transcriptText"]
    assert result["afterSuccess"]["citations"] == ["[returns_policy.md]"]
    assert "Loaded 2 message(s)" in result["afterSuccess"]["bannerText"]

    assert result["afterThreadChange"]["activeThread"] == "thread-C"
    assert result["afterThreadChange"]["hasEmptyState"] is True
    assert "History user prompt" not in result["afterThreadChange"]["transcriptText"]

    assert result["afterSendOnNewThread"]["activeThread"] == "thread-D"
    assert "Reply for thread-D" in result["afterSendOnNewThread"]["transcriptText"]
    assert "Reply for thread-C" not in result["afterSendOnNewThread"]["transcriptText"]
    assert "Message on C" not in result["afterSendOnNewThread"]["transcriptText"]


@pytest.mark.skipif(NODE_BIN is None, reason="node runtime is not available")
def test_ui_js_tickets_loading_placeholder_and_out_of_order_protection() -> None:
    result = _run_ui_js_scenario(
        r"""
        const cust101Req1 = helpers.createDeferred();
        const cust101Req2 = helpers.createDeferred();
        let cust101Calls = 0;
        const cust101Signals = [];

        helpers.setFetchHandler(async (url, options) => {
          if (url === "/health") {
            return helpers.makeJsonResponse(200, { status: "ok", db: "connected" });
          }
          if (url.startsWith("/api/v1/tickets?customer_id=user-42")) {
            return helpers.makeJsonResponse(200, [
              {
                ticket_code: "TKT-USER42-1",
                category: "warranty",
                status: "open",
                summary: "User 42 initial ticket",
              },
            ]);
          }
          if (url.startsWith("/api/v1/tickets?customer_id=cust-101")) {
            cust101Calls += 1;
            cust101Signals.push(options.signal);
            if (cust101Calls === 1) {
              return cust101Req1.promise;
            }
            return cust101Req2.promise;
          }
          return helpers.makeJsonResponse(404, {});
        });

        helpers.bootUi();
        await helpers.flushMicrotasks(12);

        const initialTicketsText = helpers.elementsById["tickets-list"].textContent;

        // Switch customer to cust-101: stale user-42 tickets must disappear immediately
        helpers.elementsById["customer-preset"].value = "cust-101";
        helpers.elementsById["customer-preset"].dispatchEvent("change");

        const loadingTicketsText = helpers.elementsById["tickets-list"].textContent;

        // Trigger a second tickets request for cust-101 before the first returns
        helpers.elementsById["refresh-tickets-btn"].click();
        await helpers.flushMicrotasks(4);

        const firstSignalAborted = cust101Signals[0].aborted;

        // Resolve newer request #2 first, then resolve stale request #1 late
        cust101Req2.resolve(
          helpers.makeJsonResponse(200, [
            {
              ticket_code: "TKT-CUST101-NEW",
              category: "return",
              status: "resolved",
              summary: "Latest ticket state",
            },
          ])
        );
        await helpers.flushMicrotasks(12);
        const afterNewerResolved = helpers.elementsById["tickets-list"].textContent;

        cust101Req1.resolve(
          helpers.makeJsonResponse(200, [
            {
              ticket_code: "TKT-CUST101-STALE",
              category: "return",
              status: "open",
              summary: "Stale ticket state",
            },
          ])
        );
        await helpers.flushMicrotasks(12);
        const afterStaleResolved = helpers.elementsById["tickets-list"].textContent;

        return {
          initialTicketsText,
          loadingTicketsText,
          firstSignalAborted,
          afterNewerResolved,
          afterStaleResolved,
        };
        """
    )

    assert "TKT-USER42-1" in result["initialTicketsText"]
    assert "TKT-USER42-1" not in result["loadingTicketsText"]
    assert "Loading tickets for cust-101" in result["loadingTicketsText"]
    assert result["firstSignalAborted"] is True
    assert "TKT-CUST101-NEW" in result["afterNewerResolved"]
    assert "TKT-CUST101-NEW" in result["afterStaleResolved"]
    assert "TKT-CUST101-STALE" not in result["afterStaleResolved"]


@pytest.mark.skipif(NODE_BIN is None, reason="node runtime is not available")
def test_ui_js_health_states_scenario_customer_switch_and_input_validation() -> None:
    result = _run_ui_js_scenario(
        r"""
        let healthCall = 0;
        let lastStreamPayload = null;
        let historyFetchAttempted = false;

        helpers.setFetchHandler(async (url, options) => {
          if (url === "/health") {
            healthCall += 1;
            if (healthCall === 1) {
              return helpers.makeJsonResponse(200, { status: "ok", db: "connected" });
            }
            if (healthCall === 2) {
              return helpers.makeJsonResponse(503, { status: "error", db: "disconnected" });
            }
            throw new Error("Connection refused");
          }
          if (url.startsWith("/api/v1/tickets")) {
            return helpers.makeJsonResponse(200, []);
          }
          if (url.startsWith("/api/v1/threads/")) {
            historyFetchAttempted = true;
            return helpers.makeJsonResponse(200, []);
          }
          if (url === "/api/v1/chat/stream") {
            lastStreamPayload = JSON.parse(options.body);
            return helpers.makeStreamResponse(
              ["event: done\ndata: {}\n\n"],
              options.signal
            );
          }
          return helpers.makeJsonResponse(404, {});
        });

        helpers.bootUi();
        await helpers.flushMicrotasks(10);

        const healthyState = {
          label: helpers.elementsById["health-label"].textContent,
          isHealthy: helpers.elementsById["health-pill"].classList.contains("is-healthy"),
        };

        helpers.elementsById["health-pill"].click();
        await helpers.flushMicrotasks(10);
        const degradedState = {
          label: helpers.elementsById["health-label"].textContent,
          isDegraded: helpers.elementsById["health-pill"].classList.contains("is-degraded"),
        };

        helpers.elementsById["health-pill"].click();
        await helpers.flushMicrotasks(10);
        const offlineState = {
          label: helpers.elementsById["health-label"].textContent,
          isOffline: helpers.elementsById["health-pill"].classList.contains("is-offline"),
        };

        // Invalid thread ID with '/' must be rejected before calling fetch
        helpers.elementsById["thread-id-input"].value = "bad/thread";
        helpers.elementsById["load-history-btn"].click();
        await helpers.flushMicrotasks(6);
        const invalidThreadBanner = helpers.elementsById["banner-area"].textContent;

        // Switch to cust-101, then click a user-42 demo scenario -> auto-switches to user-42
        helpers.elementsById["customer-preset"].value = "cust-101";
        helpers.elementsById["customer-preset"].dispatchEvent("change");
        const cust101Thread = helpers.elementsById["active-thread-display"].textContent;

        const scenarioButtons = helpers.elementsById["scenario-list"].querySelectorAll("button");
        scenarioButtons[0].click();
        await helpers.flushMicrotasks(12);

        return {
          healthyState,
          degradedState,
          offlineState,
          historyFetchAttempted,
          invalidThreadBanner,
          cust101Thread,
          scenarioStreamPayload: lastStreamPayload,
          activeCustomerAfterScenario: helpers.elementsById["active-customer-display"].textContent,
        };
        """
    )

    assert result["healthyState"]["isHealthy"] is True
    assert "API Healthy" in result["healthyState"]["label"]
    assert result["degradedState"]["isDegraded"] is True
    assert "API Degraded" in result["degradedState"]["label"]
    assert result["offlineState"]["isOffline"] is True
    assert "API Offline" in result["offlineState"]["label"]
    assert result["historyFetchAttempted"] is False
    assert "cannot contain" in result["invalidThreadBanner"]
    assert result["cust101Thread"].startswith("demo-cust-101-")
    assert result["activeCustomerAfterScenario"] == "user-42"
    assert result["scenarioStreamPayload"]["customer_id"] == "user-42"
    assert result["scenarioStreamPayload"]["thread_id"] != result["cust101Thread"]
    assert "return window" in result["scenarioStreamPayload"]["message"].lower()


def test_static_index_html_defaults_to_dark_theme_and_defines_light_theme_tokens() -> None:
    html_text = INDEX_HTML_PATH.read_text(encoding="utf-8")
    style_text = _extract_style_text(html_text)

    assert '<html lang="en" data-theme="dark">' in html_text
    assert 'id="theme-toggle-btn"' in html_text
    assert ':root[data-theme="dark"]' in style_text
    assert ':root[data-theme="light"]' in style_text
    assert "color-scheme: dark;" in style_text
    assert "color-scheme: light;" in style_text


def test_ui_theme_toggle_persists_dark_and_light_preference() -> None:
    result = _run_ui_js_scenario(
        """
        helpers.bootUi();
        await helpers.flushMicrotasks(6);

        const initialTheme = helpers.documentElement.getAttribute("data-theme");
        const initialLabel = helpers.elementsById["theme-toggle-btn"].textContent;

        helpers.elementsById["theme-toggle-btn"].click();
        const afterFirstToggle = helpers.documentElement.getAttribute("data-theme");
        const storedAfterFirst = helpers.localStorage.getItem("shop-resolver-theme");
        const labelAfterFirst = helpers.elementsById["theme-toggle-btn"].textContent;

        helpers.elementsById["theme-toggle-btn"].click();
        const afterSecondToggle = helpers.documentElement.getAttribute("data-theme");
        const storedAfterSecond = helpers.localStorage.getItem("shop-resolver-theme");
        const labelAfterSecond = helpers.elementsById["theme-toggle-btn"].textContent;

        return {
          initialTheme,
          initialLabel,
          afterFirstToggle,
          storedAfterFirst,
          labelAfterFirst,
          afterSecondToggle,
          storedAfterSecond,
          labelAfterSecond,
        };
        """
    )

    assert result["initialTheme"] == "dark"
    assert result["initialLabel"] == "Light Mode"
    assert result["afterFirstToggle"] == "light"
    assert result["storedAfterFirst"] == "light"
    assert result["labelAfterFirst"] == "Dark Mode"
    assert result["afterSecondToggle"] == "dark"
    assert result["storedAfterSecond"] == "dark"
    assert result["labelAfterSecond"] == "Light Mode"
