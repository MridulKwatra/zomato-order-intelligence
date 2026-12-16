"""Output guardrail: mask personal data and remove links whose domain is not on the allow-list."""
import re

ALLOWED_DOMAINS = {"zomato.com"}                      # a link is kept only if its host is one of these or a subdomain

EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
CARD = re.compile(r"(?<!\d)(?:\d[ -]?){15}\d(?!\d)")                 # sixteen digits, optional spaces or dashes
MOBILE = re.compile(r"(?<!\d)\d{10}(?!\d)")                           # ten digits
LINK = re.compile(r"(?:https?://|www\.)[^\s)>\]]+", re.I)


def _host(link):
    host = re.sub(r"^(?:https?://)", "", link, flags=re.I).split("/")[0].split(":")[0].lower()
    return host


def _allowed(link):
    host = _host(link)
    return any(host == d or host.endswith("." + d) for d in ALLOWED_DOMAINS)


def sanitize(text):
    """Returns (clean text, list of actions taken)."""
    actions = []
    for pattern, tag, label in ((EMAIL, "[EMAIL]", "email masked"), (CARD, "[CARD]", "card number masked"),
                                (MOBILE, "[PHONE]", "phone number masked")):
        text, n = pattern.subn(tag, text)
        if n:
            actions.append(f"{label} x{n}")

    def repl(m):
        link = m.group(0).rstrip(".,;")
        tail = m.group(0)[len(link):]
        if _allowed(link):
            return m.group(0)
        actions.append("link removed")
        return "[link removed]" + tail
    text = LINK.sub(repl, text)
    return text, actions
