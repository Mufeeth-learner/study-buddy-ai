"""Agent tools: document search (RAG), calculator, date/time, and a study-task database (SQLite)."""
import ast
import operator
import sqlite3
from datetime import datetime

import rag

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
        ast.USub: operator.neg}


def _eval(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("exponent too large")
        return _OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    raise ValueError("unsupported expression")


def calculator(expression):
    """Safe math evaluator (ast-based, never eval)."""
    try:
        return str(_eval(ast.parse(expression, mode="eval").body))
    except ZeroDivisionError:
        return "Error: division by zero"
    except (ValueError, SyntaxError) as e:
        return f"Error: {e}"


def _schema(name, description, props=None):
    props = props or {}
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": props, "required": list(props)}}}


TOOL_SCHEMAS = [
    _schema("search_documents",
            "Search the user's uploaded notes/documents. Use for ANY question about their material.",
            {"query": {"type": "string"}}),
    _schema("calculator", "Evaluate a math expression, e.g. '(85+92+78)/3'.",
            {"expression": {"type": "string"}}),
    _schema("get_current_datetime", "Get the current date and time."),
    _schema("add_study_task", "Add a task to the study planner database.",
            {"title": {"type": "string"}}),
    _schema("list_study_tasks", "List all tasks in the study planner."),
    _schema("complete_study_task", "Mark a study task done by id.",
            {"task_id": {"type": "integer"}}),
]


class Toolkit:
    """Bundles the tools with this session's vector collection and task database."""

    def __init__(self, collection, db_path, top_k=4):
        self.collection, self.db_path, self.top_k = collection, db_path, top_k
        self.last_sources = []
        self.functions = {
            "search_documents": self.search_documents, "calculator": calculator,
            "get_current_datetime": self.get_current_datetime,
            "add_study_task": self.add_study_task,
            "list_study_tasks": self.list_study_tasks,
            "complete_study_task": self.complete_study_task}

    def run(self, name, args):
        """Allow-listed execution that never crashes the agent."""
        func = self.functions.get(name)
        if func is None:
            return f"Error: unknown tool '{name}'"
        try:
            return str(func(**args))
        except Exception as e:
            return f"Error running {name}: {e}"

    def search_documents(self, query):
        chunks = rag.retrieve(self.collection, query, self.top_k)
        if not chunks:
            return "No documents have been uploaded yet."
        self.last_sources = chunks
        return "\n\n".join(f"[{i}] ({c['source']}, {c['page']}, similarity {c['score']}) {c['text']}"
                           for i, c in enumerate(chunks, 1))

    @staticmethod
    def get_current_datetime():
        return datetime.now().strftime("%A, %d %B %Y, %I:%M %p")

    def _db(self):
        conn = sqlite3.connect(self.db_path)
        conn.execute("CREATE TABLE IF NOT EXISTS tasks (id INTEGER PRIMARY KEY AUTOINCREMENT, "
                     "title TEXT NOT NULL, done INTEGER DEFAULT 0)")
        return conn

    def add_study_task(self, title):
        if not title or not title.strip():
            return "Error: task title is empty"
        with self._db() as conn:
            cur = conn.execute("INSERT INTO tasks (title) VALUES (?)", (title.strip(),))
        return f"Added task #{cur.lastrowid}: {title.strip()}"

    def list_study_tasks(self):
        with self._db() as conn:
            rows = conn.execute("SELECT id, title, done FROM tasks ORDER BY id").fetchall()
        if not rows:
            return "No tasks yet."
        return "\n".join(f"#{i} [{'x' if d else ' '}] {t}" for i, t, d in rows)

    def complete_study_task(self, task_id):
        with self._db() as conn:
            cur = conn.execute("UPDATE tasks SET done = 1 WHERE id = ?", (int(task_id),))
        return f"Task #{task_id} marked done" if cur.rowcount else f"Error: no task #{task_id}"
