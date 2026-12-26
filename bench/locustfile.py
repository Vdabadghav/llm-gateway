"""Locust harness for interactive load testing.

The README's numbers come from bench/loadgen.py (cheaper client, so the
measurement reflects the gateway). This file is for the interactive case: watching
latency move while you degrade an upstream via /admin/chaos.

  locust -f bench/locustfile.py --host http://127.0.0.1:8080
"""
from __future__ import annotations

import random

from locust import HttpUser, between, task

TOPICS = [
    "reset a forgotten password", "export invoices to CSV", "rotate an API key",
    "configure SSO with Okta", "set up webhook retries", "enable two-factor authentication",
]
TEMPLATES = ["How do I {t}?", "What is the process to {t}?", "Steps to {t}, please."]


class GatewayUser(HttpUser):
    wait_time = between(0.05, 0.2)

    def on_start(self) -> None:
        self.client.headers.update({"X-API-Key": "demo-key-acme"})

    def _post(self, prompt: str, name: str) -> None:
        with self.client.post(
            "/v1/chat/completions",
            json={
                "model": "chat-default",
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 256,
                "temperature": 0.0,
            },
            name=name,
            catch_response=True,
        ) as r:
            if r.status_code == 429:
                # Rate limiting is correct behaviour, not a failure of the system
                # under test; counting it as an error makes the chart lie.
                r.success()
            elif r.status_code >= 500:
                r.failure(f"{r.status_code}: {r.text[:120]}")

    @task(6)
    def popular_question(self) -> None:
        """Repeats, so it exercises the exact tier."""
        self._post(TEMPLATES[0].format(t=TOPICS[0]), "/v1/chat/completions [popular]")

    @task(3)
    def long_tail_question(self) -> None:
        topic = random.choice(TOPICS)
        self._post(random.choice(TEMPLATES).format(t=topic), "/v1/chat/completions [tail]")

    @task(3)
    def one_off_question(self) -> None:
        """Unique per call, so it can never hit; sets the hit-rate ceiling."""
        self._post(
            f"Ref {random.randrange(10**9)}: summarise the incident and suggest a mitigation.",
            "/v1/chat/completions [one-off]",
        )

    @task(1)
    def health(self) -> None:
        self.client.get("/healthz", name="/healthz")
