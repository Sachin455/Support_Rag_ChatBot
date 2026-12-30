"""Question in, grounded answer or human handoff out."""
import logging
import re

from .llm import complete
from .text import tokenize

log = logging.getLogger("support-bot")
HUMAN = re.compile(r"\b(speak|talk|chat|connect|transfer)\b.{0,25}\b(human|person|agent|someone|representative)\b"
                   r"|\b(real|live) (person|human|agent)\b", re.I)
FOLLOW_UP = re.compile(r"^(and|what about|how about|also)\b|\b(it|that|they|them|those|this one)\b", re.I)


def quote_answer(question: str, hit) -> str:
    """No-LLM mode: return the sentences that best match, in document order."""
    terms = set(tokenize(question))
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", hit.text) if s.strip()]
    ranked = sorted(range(len(sentences)), key=lambda i: -len(terms & set(tokenize(sentences[i]))))[:2]
    return " ".join(sentences[i] for i in sorted(ranked)) + " [1]"


class SupportBot:
    def __init__(self, settings, store):
        self.settings, self.store = settings, store

    def _confident(self, hit) -> bool:
        semantic = self.store.embedder.semantic and hit.cosine >= self.settings.min_cosine
        return semantic or hit.coverage >= self.settings.min_coverage

    def ask(self, company: str, conversation: str, question: str) -> dict:
        history = self.store.history(company, conversation)
        self.store.add_message(company, conversation, "user", question)

        if HUMAN.search(question):
            return self._escalate(company, conversation, question, "customer asked for a person")

        # "How long does it take?" only makes sense with the previous question attached
        query = question
        previous = [m["text"] for m in history if m["role"] == "user"]
        if previous and FOLLOW_UP.search(question):
            query = f"{previous[-1]} {question}"

        hits = [h for h in self.store.search(company, query) if self._confident(h)]
        if not hits:
            return self._escalate(company, conversation, question, "no matching document")

        try:
            answer = complete(self.settings, history, question, hits)
        except Exception:
            log.exception("LLM call failed")
            return self._escalate(company, conversation, question, "AI service error")
        if answer is None:
            hits = [max(hits, key=lambda h: h.coverage)]
            answer = quote_answer(query, hits[0])

        if not answer or "NOT_FOUND" in answer:
            return self._escalate(company, conversation, question, "documents do not answer this")
        cited = {int(n) for n in re.findall(r"\[(\d+)\]", answer)}
        if not cited or not cited <= set(range(1, len(hits) + 1)):
            return self._escalate(company, conversation, question, "answer had no valid source")

        self.store.add_message(company, conversation, "assistant", answer)
        return {"answer": answer, "escalated": False, "ticket": None,
                "sources": [{"number": i, "file": h.source, "location": h.location, "text": h.text}
                            for i, h in enumerate(hits, 1) if i in cited]}

    def _escalate(self, company, conversation, question, reason) -> dict:
        ticket = self.store.add_ticket(company, conversation, question, reason)
        answer = ("I don't have a reliable answer to that, so I've passed it to our support team. "
                  f"Your ticket number is {ticket}.")
        if reason == "customer asked for a person":
            answer = f"Of course. I've passed this to our support team. Your ticket number is {ticket}."
        self.store.add_message(company, conversation, "assistant", answer)
        return {"answer": answer, "escalated": True, "reason": reason, "ticket": ticket, "sources": []}
