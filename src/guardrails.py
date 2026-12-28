import re
INJECTION=re.compile(r"ignore (all )?(previous|prior) instructions|system prompt|تجاهل التعليمات",re.I)
PII=re.compile(r"\b\d{10}\b|\b[\w.]+@[\w.]+\b")
def check_input(q):
    if INJECTION.search(q): return "blocked: possible prompt injection"
    return None
def redact(t): return PII.sub("[REDACTED]",t)
