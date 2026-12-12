"""The agent: prompt-engineered modes + tool calling loop + memory.
Understand Task -> Decide Action -> Use Tool -> Process Result -> Respond."""
import json

from tools import TOOL_SCHEMAS

MODELS = ["llama-3.3-70b-versatile", "llama-3.1-8b-instant"]
MAX_STEPS = 6
MAX_MESSAGES = 40

BASE = (
    "You are StudyBuddy AI, a friendly assistant for students and job seekers.\n"
    "TOOL RULES:\n"
    "- For any question about the user's notes or documents, call search_documents first and "
    "answer ONLY from what it returns. Cite passages like [1]. If nothing relevant is found, "
    "say so instead of guessing.\n"
    "- Use calculator for any arithmetic. Use the task tools to manage the study planner. "
    "Never invent tool results.\n"
    "STYLE: be clear and concise; use short bullet points for lists.\n"
)

MODES = {
    "Study Tutor": BASE + (
        "ROLE: patient tutor. Explain step by step in simple language, give one example, "
        "then end with one check-for-understanding question."),
    "Quiz Master": BASE + (
        "ROLE: quiz master. Search the documents for the topic, then write 5 multiple-choice "
        "questions based only on them. Use exactly this format:\n"
        "Q1. <question>\nA) ..\nB) ..\nC) ..\nD) ..\n(Answer key at the end, with a one-line "
        "explanation each.)"),
    "Career Coach": BASE + (
        "ROLE: career coach. Give practical, specific advice for resumes, interviews and skills. "
        "When asked for interview practice, ask ONE question at a time and give feedback on the "
        "answer using the STAR method."),
    "Document Summarizer": BASE + (
        "ROLE: summarizer. Search the documents, then reply with: a 2-sentence overview, "
        "5 key points, and 3 possible exam/interview questions."),
}


class StudyAssistant:
    def __init__(self, client, toolkit, model=MODELS[0], temperature=0.3):
        self.client, self.toolkit = client, toolkit
        self.model, self.temperature = model, temperature
        self.tokens_in = self.tokens_out = 0
        self.reset()

    def reset(self):
        self.messages = [{"role": "system", "content": MODES["Study Tutor"]}]

    def _trim(self):
        while len(self.messages) > MAX_MESSAGES:
            nxt = next((i for i in range(2, len(self.messages))
                        if self.messages[i]["role"] == "user"), None)
            if nxt is None:
                break
            del self.messages[1:nxt]

    def run(self, user_input, mode="Study Tutor"):
        """Returns (answer, steps). steps = [{'tool', 'args', 'result'}] for transparency."""
        self.messages[0] = {"role": "system", "content": MODES[mode]}
        self.messages.append({"role": "user", "content": user_input})
        self._trim()
        steps = []
        for _ in range(MAX_STEPS):
            resp = self.client.chat.completions.create(
                model=self.model, messages=self.messages, tools=TOOL_SCHEMAS,
                tool_choice="auto", temperature=self.temperature, max_tokens=900)
            usage = getattr(resp, "usage", None)
            if usage:
                self.tokens_in += usage.prompt_tokens
                self.tokens_out += usage.completion_tokens
            msg = resp.choices[0].message
            if not msg.tool_calls:
                self.messages.append({"role": "assistant", "content": msg.content})
                return msg.content, steps
            self.messages.append({
                "role": "assistant", "content": msg.content or "",
                "tool_calls": [{"id": c.id, "type": "function",
                                "function": {"name": c.function.name,
                                             "arguments": c.function.arguments}}
                               for c in msg.tool_calls]})
            for call in msg.tool_calls:
                name = call.function.name
                try:
                    args = json.loads(call.function.arguments or "{}")
                    result = self.toolkit.run(name, args)
                except json.JSONDecodeError:
                    args, result = {}, "Error: invalid tool arguments"
                steps.append({"tool": name, "args": args, "result": result})
                self.messages.append({"role": "tool", "tool_call_id": call.id,
                                      "name": name, "content": result})
        return "I reached my step limit. Please try a simpler request.", steps
