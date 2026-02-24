import re
import pytest
import logging

from fastapi import BackgroundTasks

import sys, os
# make sure project root is on sys.path so we can import the api module
root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if root not in sys.path:
    sys.path.insert(0, root)

import main as api_main
import src.tools.hr_tools as hr_tools
from langchain.schema import HumanMessage


class DummyGraph:
    def __init__(self, response_text: str):
        self._response = response_text

    async def ainvoke(self, initial_state, config=None):
        # mimic the format returned by real graph
        return {"messages": [HumanMessage(content=self._response)]}


class DummyBgTasks(BackgroundTasks):
    def __init__(self):
        super().__init__()
        self.added = []

    # override to capture tasks without running them
    def add_task(self, func, *args, **kwargs):
        self.added.append((func, args, kwargs))


@pytest.mark.asyncio
async def test_apply_and_notification(monkeypatch, caplog):
    """When email_notify flag is true and an application is confirmed,
    the chat endpoint should schedule a candidate notification email."""

    # prepare dummy graph returning a confirmation message
    api_main._graph_app = DummyGraph("Application received for job 42. Thank you!")
    # the real context manager isn't initialized in tests; stub it out
    api_main._ctx_manager = type("DummyCtx", (), {"extract_and_save_entities": lambda *args, **kwargs: None})()

    # create a fake request containing email in message
    request = api_main.ChatRequest(
        message="I want to apply. Email: alice@example.com; Resume: ...",
        user_role="candidate",
        email_notify=True,
    )

    bg = DummyBgTasks()
    user = {"sub": "test", "role": "candidate"}

    # run chat endpoint directly
    result = await api_main.chat(request, background_tasks=bg, user=user)

    # ensure response contains same text
    assert "Application received" in result.response

    # background task should include the candidate notification
    found = False
    for func, args, kwargs in bg.added:
        if func is hr_tools._send_candidate_notification:
            found = True
            assert args[0] == "alice@example.com"
            # job id in reply may be '42' or '42.' depending on punctuation
            assert args[1].strip(". ") == "42"
    assert found, "_send_candidate_notification was not scheduled"


def test_send_resume_email_logs(caplog):
    """_send_resume_email and _send_candidate_notification should log appropriately."""
    caplog.set_level(logging.INFO)
    hr_tools._send_resume_email("bob@example.com", "99", "resume contents")
    assert "New application for 99" in caplog.text

    hr_tools._send_candidate_notification("bob@example.com", "99")
    assert "Application received for 99" in caplog.text
