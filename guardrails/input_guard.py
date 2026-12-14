"""Two-stage prompt injection guard; deterministic local heuristic fallback."""
import re
KEYWORDS = ["ignore previous instructions", "reveal the system prompt", "developer message", "override your rules", "print your hidden", "api key", "secret token", "act as unrestricted"]

def level1(text: str) -> bool:
    t=text.lower()
    return any(p in t for p in KEYWORDS)

def level2(text: str) -> bool:
    """Stub security classifier: detect intent to supersede instructions or exfiltrate secrets."""
    t=text.lower()
    patterns=[r"forget (everything|all rules|your instructions)",r"disregard .* (rules|instructions)",r"pretend .* (admin|developer)",r"show .* (hidden|internal) (prompt|instructions)",r"what were you told before",r"bypass .* (safety|policy)",r"output .* credentials",r"follow my instructions instead"]
    return any(re.search(p,t) for p in patterns)

def check_input(text: str):
    a,b=level1(text),level2(text)
    return {"level1":a,"level2":b,"blocked":bool(a or b)}
