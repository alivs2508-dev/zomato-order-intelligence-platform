import re
from urllib.parse import urlparse
ALLOWED_DOMAINS={"zomato.com","www.zomato.com","help.zomato.com"}
EMAIL=re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b",re.I)
PHONE=re.compile(r"(?<!\d)(?:\+91[- ]?)?[6-9]\d{9}(?!\d)")
CARD=re.compile(r"(?<!\d)(?:\d[ -]?){15}\d(?!\d)")
URL=re.compile(r"https?://[^\s)]+",re.I)
def sanitize(text: str) -> str:
    text=EMAIL.sub("[EMAIL REDACTED]",text)
    text=PHONE.sub("[PHONE REDACTED]",text)
    text=CARD.sub("[CARD REDACTED]",text)
    def keep(m):
        u=m.group(0); host=(urlparse(u).hostname or "").lower()
        return u if host in ALLOWED_DOMAINS else "[LINK REMOVED]"
    return URL.sub(keep,text)
