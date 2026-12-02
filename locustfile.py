"""Enterprise SaaS & RAG Locust workload exercising all core platform endpoints.

Personas and weighted endpoints:
    SaaSAdminControlPlaneUser (2) — tenant registration, JWT login, /auth/me,
                                    API-key CRUD, usage ledger, audit logs
    WorkspaceAttorneyUser    (4) — hybrid /search, /documents, /history,
                                    conversation CRUD, /feedback
    LegalRAGGenerationUser   (1) — /ask, /ask/stream (SSE), multi-turn
                                    /conversations/{id}/messages
    PlatformSREProbeUser     (1) — /health, /health/ready, /metrics

Run headless:
    uv run locust -f locustfile.py --host http://127.0.0.1:8000 \
        --headless -u 50 -r 5 -t 2m --html reports/locust_report.html
Interactive UI:
    docker compose --profile metrics up -d locust-ui  # http://localhost:8089
"""

import json
import os
import random
import uuid
from pathlib import Path

from locust import HttpUser, between, events, task

PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_PATH = PROJECT_ROOT / "data" / "eval" / "qa_dataset.jsonl"

DEFAULT_EMAIL = os.getenv("LOCUST_USER_EMAIL", "admin@legalrag.io")
DEFAULT_PASSWORD = os.getenv("LOCUST_USER_PASSWORD", "LegalRagAdmin!2026")

FALLBACK_QUESTIONS = [
    "What is a contract according to the Egyptian Civil Code?",
    "What does article 147 say about unforeseen circumstances?",
    "How are house rents secured by a privilege?",
    "What are the provisions for the sale of an immovable?",
    "What is the legal position of a co-owner after partition?",
]

QUESTIONS: list[str] = []
QUESTION_WEIGHTS: list[float] = []


@events.init.add_listener
def _load_questions(environment, **kwargs):
    global QUESTIONS, QUESTION_WEIGHTS
    dataset = []
    if DATASET_PATH.is_file():
        dataset = [
            json.loads(line)
            for line in DATASET_PATH.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    if dataset:
        QUESTIONS = [item["question"] for item in dataset]
        QUESTION_WEIGHTS = [1.0 / max(len(q), 20) for q in QUESTIONS]
        print(f"locust: loaded {len(QUESTIONS)} questions from {DATASET_PATH}")
    else:
        QUESTIONS = FALLBACK_QUESTIONS
        QUESTION_WEIGHTS = [1.0] * len(QUESTIONS)
        print("locust: using built-in fallback questions")


def _pick_question() -> str:
    return random.choices(QUESTIONS, weights=QUESTION_WEIGHTS, k=1)[0]


def _login_bearer(client, email: str, password: str) -> dict[str, str]:
    resp = client.post(
        "/api/v1/auth/login",
        json={"email": email, "password": password},
        name="/api/v1/auth/login",
    )
    if resp.status_code == 200:
        token = resp.json().get("access_token", "")
        if token:
            return {"Authorization": f"Bearer {token}"}
    return {}


class SaaSAdminControlPlaneUser(HttpUser):
    """Multi-tenant org provisioning, JWT auth, API keys, billing & audit trail."""

    weight = 2
    wait_time = between(1.0, 3.0)

    def on_start(self):
        uid = uuid.uuid4().hex[:10]
        self.email = f"owner+{uid}@loadtest.legalrag.io"
        self.password = "LoadTest!2026#"
        reg = self.client.post(
            "/api/v1/auth/register",
            json={
                "org_name": f"Load Org {uid}",
                "email": self.email,
                "password": self.password,
                "full_name": "Load Test Owner",
                "plan": "pro",
            },
            name="/api/v1/auth/register",
        )
        token = reg.json().get("access_token", "") if reg.status_code == 201 else ""
        self.headers = {"Authorization": f"Bearer {token}"} if token else {}
        if self.headers:
            self.headers = _login_bearer(self.client, self.email, self.password) or self.headers

    @task(3)
    def profile(self):
        self.client.get("/api/v1/auth/me", headers=self.headers, name="/api/v1/auth/me")

    @task(2)
    def api_key_lifecycle(self):
        created = self.client.post(
            "/api/v1/tenants/api-keys",
            json={"name": f"ci-key-{uuid.uuid4().hex[:6]}", "scopes": ["read", "write"]},
            headers=self.headers,
            name="/api/v1/tenants/api-keys",
        )
        self.client.get(
            "/api/v1/tenants/api-keys",
            headers=self.headers,
            name="/api/v1/tenants/api-keys",
        )
        if created.status_code == 201:
            key_id = created.json().get("id")
            if key_id:
                self.client.delete(
                    f"/api/v1/tenants/api-keys/{key_id}",
                    headers=self.headers,
                    name="/api/v1/tenants/api-keys/{key_id}",
                )

    @task(3)
    def usage_ledger(self):
        self.client.get(
            "/api/v1/tenants/usage",
            headers=self.headers,
            name="/api/v1/tenants/usage",
        )

    @task(2)
    def audit_logs(self):
        self.client.get(
            "/api/v1/tenants/audit-logs?limit=25",
            headers=self.headers,
            name="/api/v1/tenants/audit-logs",
        )


class WorkspaceAttorneyUser(HttpUser):
    """Attorney workspace: hybrid search, documents, conversations, history & feedback."""

    weight = 4
    wait_time = between(1.0, 3.0)

    def on_start(self):
        self.bearer_headers = _login_bearer(self.client, DEFAULT_EMAIL, DEFAULT_PASSWORD)
        self.api_headers = dict(self.bearer_headers)
        self.key_id = None
        if self.bearer_headers:
            resp = self.client.post(
                "/api/v1/tenants/api-keys",
                json={"name": f"attorney-{uuid.uuid4().hex[:6]}", "scopes": ["read", "write"]},
                headers=self.bearer_headers,
                name="/api/v1/tenants/api-keys",
            )
            if resp.status_code == 201:
                data = resp.json()
                self.key_id = data.get("id")
                api_key = data.get("api_key")
                if api_key:
                    self.api_headers = {"X-API-Key": api_key}

    def on_stop(self):
        if self.key_id and self.bearer_headers:
            self.client.delete(
                f"/api/v1/tenants/api-keys/{self.key_id}",
                headers=self.bearer_headers,
                name="/api/v1/tenants/api-keys/{key_id}",
            )

    @task(4)
    def search(self):
        self.client.post(
            "/api/v1/search",
            json={"question": _pick_question(), "top_k": 5},
            headers=self.api_headers,
            name="/api/v1/search",
        )

    @task(2)
    def list_documents(self):
        self.client.get(
            "/api/v1/documents",
            headers=self.api_headers,
            name="/api/v1/documents",
        )

    @task(2)
    def chat_history(self):
        self.client.get(
            "/api/v1/history?limit=20",
            headers=self.api_headers,
            name="/api/v1/history",
        )

    @task(2)
    def conversation_crud(self):
        created = self.client.post(
            "/api/v1/conversations",
            json={"title": f"Research {uuid.uuid4().hex[:6]}"},
            headers=self.api_headers,
            name="/api/v1/conversations",
        )
        self.client.get(
            "/api/v1/conversations",
            headers=self.api_headers,
            name="/api/v1/conversations",
        )
        if created.status_code == 201:
            conv_id = created.json().get("id")
            if conv_id:
                self.client.get(
                    f"/api/v1/conversations/{conv_id}",
                    headers=self.api_headers,
                    name="/api/v1/conversations/{id}",
                )
                self.client.delete(
                    f"/api/v1/conversations/{conv_id}",
                    headers=self.api_headers,
                    name="/api/v1/conversations/{id}",
                )

    @task(1)
    def submit_feedback(self):
        self.client.post(
            "/api/v1/feedback",
            json={
                "trace_id": f"locust-{uuid.uuid4().hex[:12]}",
                "score": 1,
                "comment": "Citation verified",
            },
            headers=self.api_headers,
            name="/api/v1/feedback",
        )


class LegalRAGGenerationUser(HttpUser):
    """Full RAG generation: /ask, SSE /ask/stream, and multi-turn thread messages."""

    weight = 1
    wait_time = between(6.0, 12.0)

    def on_start(self):
        self.headers = _login_bearer(self.client, DEFAULT_EMAIL, DEFAULT_PASSWORD)
        self.conversation_id = None
        resp = self.client.post(
            "/api/v1/conversations",
            json={"title": f"Gen Thread {uuid.uuid4().hex[:6]}"},
            headers=self.headers,
            name="/api/v1/conversations",
        )
        if resp.status_code == 201:
            self.conversation_id = resp.json().get("id")

    def on_stop(self):
        if self.conversation_id:
            self.client.delete(
                f"/api/v1/conversations/{self.conversation_id}",
                headers=self.headers,
                name="/api/v1/conversations/{id}",
            )

    @task(3)
    def ask_stream(self):
        tokens = 0
        with self.client.post(
            "/api/v1/ask/stream",
            json={"question": _pick_question(), "top_k": 5},
            headers=self.headers,
            name="/api/v1/ask/stream",
            timeout=180,
            stream=True,
            catch_response=True,
        ) as response:
            for raw_line in response.iter_lines(decode_unicode=True):
                line = (
                    raw_line.decode("utf-8", errors="ignore")
                    if isinstance(raw_line, bytes)
                    else raw_line
                )
                if not line or not line.startswith("data: "):
                    continue
                try:
                    event = json.loads(line[len("data: ") :])
                except json.JSONDecodeError:
                    continue
                if event.get("type") == "token":
                    tokens += 1
                elif event.get("type") == "error":
                    response.failure(f"stream error: {event.get('detail')}")
                    return
            if tokens == 0:
                response.failure("stream completed without tokens")
            else:
                response.request_meta["response_length"] = tokens

    @task(2)
    def ask(self):
        self.client.post(
            "/api/v1/ask",
            json={"question": _pick_question(), "top_k": 5},
            headers=self.headers,
            name="/api/v1/ask",
            timeout=180,
        )

    @task(1)
    def conversation_message(self):
        if not self.conversation_id:
            return
        self.client.post(
            f"/api/v1/conversations/{self.conversation_id}/messages",
            json={"question": _pick_question(), "top_k": 5},
            headers=self.headers,
            name="/api/v1/conversations/{id}/messages",
            timeout=180,
        )


class PlatformSREProbeUser(HttpUser):
    """Kubernetes/Prometheus health probes & observability scrape."""

    weight = 1
    wait_time = between(2.0, 5.0)

    @task(2)
    def health(self):
        self.client.get("/api/v1/health", name="/api/v1/health")

    @task(2)
    def health_ready(self):
        self.client.get("/api/v1/health/ready", name="/api/v1/health/ready")

    @task(1)
    def metrics(self):
        self.client.get("/api/v1/metrics", name="/api/v1/metrics")
