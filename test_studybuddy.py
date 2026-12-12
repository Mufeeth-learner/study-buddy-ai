"""Offline tests (no API key, internet or embedding model needed). Run: python test_studybuddy.py"""
import os
import tempfile
from types import SimpleNamespace as NS

from assistant import MODES, StudyAssistant
from rag import chunk_text
from tools import Toolkit, calculator


class FakeCollection:
    def count(self):
        return 1

    def query(self, query_texts, n_results):
        return {"documents": [["Photosynthesis happens in chloroplasts."]],
                "metadatas": [[{"source": "bio.txt", "page": "text"}]],
                "distances": [[0.1]]}


def make_toolkit():
    return Toolkit(FakeCollection(), os.path.join(tempfile.mkdtemp(), "t.db"))


def test_chunking():
    chunks = chunk_text("Sentence here is fine. " * 200, size=300, overlap=60)
    assert len(chunks) > 1 and all(len(c) <= 300 for c in chunks)
    assert chunk_text("   ") == []


def test_calculator_is_safe():
    assert calculator("(85+92+78)/3") == "85.0"
    assert calculator("__import__('os')").startswith("Error")
    assert calculator("2**9999").startswith("Error")


def test_tasks_and_search():
    tk = make_toolkit()
    assert "Added task #1" in tk.run("add_study_task", {"title": "Revise unit 2"})
    assert "Revise unit 2" in tk.run("list_study_tasks", {})
    assert "marked done" in tk.run("complete_study_task", {"task_id": 1})
    assert "chloroplasts" in tk.run("search_documents", {"query": "photosynthesis"})
    assert tk.last_sources[0]["source"] == "bio.txt"
    assert tk.run("rm_rf", {}).startswith("Error")
    assert tk.run("calculator", {"bad": 1}).startswith("Error")


def test_all_modes_exist():
    assert {"Study Tutor", "Quiz Master", "Career Coach", "Document Summarizer"} <= set(MODES)


class FakeClient:
    def __init__(self):
        self.calls = 0
        self.chat = NS(completions=NS(create=self.create))

    def create(self, **kw):
        self.calls += 1
        usage = NS(prompt_tokens=10, completion_tokens=5)
        if self.calls == 1:
            call = NS(id="c1", function=NS(name="search_documents",
                                           arguments='{"query": "photosynthesis"}'))
            return NS(choices=[NS(message=NS(content=None, tool_calls=[call]))], usage=usage)
        text = "Chloroplasts [1]" if "chloroplasts" in kw["messages"][-1]["content"] else "?"
        return NS(choices=[NS(message=NS(content=text, tool_calls=None))], usage=usage)


def test_agent_uses_rag_tool_then_answers():
    agent = StudyAssistant(FakeClient(), make_toolkit())
    answer, steps = agent.run("Where does photosynthesis happen?", "Quiz Master")
    assert answer == "Chloroplasts [1]"
    assert steps[0]["tool"] == "search_documents"
    assert agent.messages[0]["content"] == MODES["Quiz Master"]
    assert agent.tokens_in == 20


def test_step_limit():
    class Loop(FakeClient):
        def create(self, **kw):
            call = NS(id="c", function=NS(name="get_current_datetime", arguments="{}"))
            return NS(choices=[NS(message=NS(content=None, tool_calls=[call]))], usage=None)
    answer, steps = StudyAssistant(Loop(), make_toolkit()).run("loop")
    assert "step limit" in answer and len(steps) == 6


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
