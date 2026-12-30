"""Extract passive, source-neutral text from bounded RFC message bytes."""

import hashlib
import re
from dataclasses import dataclass
from email import policy
from email.errors import MessageError
from email.message import Message
from email.parser import BytesParser
from html.parser import HTMLParser

MAX_MESSAGE = 1024 * 1024
HIDDEN = {"script", "style", "head", "title", "template", "iframe", "object", "blockquote", "svg"}
BLOCK = {"br", "p", "div", "li", "tr", "td", "hr", "section", "h1", "h2", "h3"}
REPLY = re.compile(
    r"(?i)^(?:[-_ ]{2,}(?:original message|forwarded (?:by|message))|"
    r"begin forwarded message:|on .{1,300} wrote:|.{1,180} writes?:$)"
)
HEADER = re.compile(
    r"(?i)^(?:from|sender|to|cc|bcc|subject|sent|date|received|return-path|reply-to|"
    r"message-id|references|in-reply-to|mime-version|delivered-to|"
    r"content-[\w-]+|x-[\w-]+|authentication-results|spam-status)\s*:"
)
MARKER = re.compile(
    r"(?i)(?:\*{2,}\s*(?:spam|ham)\s*\*{2,}|\[(?:spam|ham|junk|bulk)\]|"
    r"\b(?:enron(?:-spam)?|spamassassin|easy_ham(?:_2)?|hard_ham|spam_2|"
    r"beck-s|farmer-d|kaminski-v|kitchen-l|lokay-m|williams-w3)\b)"
)
PRIVATE = re.compile(
    r"(?i)(?:(?<!\S)\S*@\S*|(?:https?://|www\.|mailto:|file:)\S+|"
    r"(?<!\S)\S*(?:[a-z]:\\|/home/|/maildir/|/(?:spam|ham)/)\S*|"
    r"(?:^|(?<=\s)|(?<=[(<]))(?:[a-z]:[\\/]|\\\\|/|(?:\.\.?|~)/)\S+|"
    r"\b(?:\d{1,3}\.){3}\d{1,3}\b|(?:\+?\d[\s().-]*){8,})"
)
HTML = re.compile(r"(?i)</?(?:html|body|div|script|img|table|font|span|a|p|br|style|head|td|tr)\b")
CONTROL = re.compile(r"(?i)x-(?:spam-\w+|folder|filename):|spamassassin|easy_ham|hard_ham")
ENCODED_LINE = re.compile(r"(?:[a-zA-Z0-9+/]{40,}={0,2}|[-_=*]{5,})")
LINK = re.compile(r"<([^<>\s]{1,512}@[^<>\s]{1,512})>")


class VisibleText(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.hidden: list[str] = []
        self.parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in HIDDEN:
            self.hidden.append(tag)
        elif tag in BLOCK and not self.hidden:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if self.hidden and self.hidden[-1] == tag:
            self.hidden.pop()
        elif tag in BLOCK and not self.hidden:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self.hidden:
            self.parts.append(data)


def _visible(text: str) -> str:
    parser = VisibleText()
    parser.feed(text)
    parser.close()
    return "".join(parser.parts)


def _decode(part: Message) -> str:
    data = part.get_payload(decode=True)
    if not isinstance(data, bytes):
        return ""
    for encoding in (part.get_content_charset(), "utf-8", "windows-1252"):
        if encoding:
            try:
                return data.decode(encoding)
            except (LookupError, UnicodeError, ValueError):
                continue
    return data.decode("utf-8", errors="replace")


def _body(part: Message, depth: int = 0) -> str:
    if depth > 20 or part.get_content_disposition() == "attachment" or part.get_filename():
        return ""
    kind = part.get_content_type()
    if kind.startswith("multipart/"):
        children = part.get_payload()
        if not isinstance(children, list):
            return ""
        if kind == "multipart/alternative":
            children = sorted(children, key=lambda p: p.get_content_type() != "text/plain")
        for child in children:
            if not isinstance(child, Message):
                continue
            value = _body(child, depth + 1)
            if value.strip():
                return value
    if kind not in {"text/plain", "text/html"}:
        return ""
    body = _decode(part)
    if kind == "text/html" or HTML.search(body):
        return _visible(body)
    return body


def _clean(text: str) -> str:
    # Encoded HTML and malformed MIME can leave markup in a plain text part.
    if HTML.search(text):
        text = _visible(text)
    lines = []
    for raw in text.splitlines():
        line = raw.strip()
        if line == "--" or REPLY.match(line):
            break
        if not line or line.startswith((">", "|")) or HEADER.match(line):
            continue
        if ENCODED_LINE.fullmatch(line) or HTML.search(line):
            continue
        line = PRIVATE.sub(" ", line)
        line = MARKER.sub(" ", line)
        line = " ".join(line.replace("\x00", " ").split())
        if line and not (
            line.startswith((">", "|"))
            or HEADER.match(line)
            or ENCODED_LINE.fullmatch(line)
            or HTML.search(line)
            or CONTROL.search(line)
            or "@" in line
            or REPLY.match(line)
        ):
            lines.append(line)
    return "\n".join(lines)


@dataclass(frozen=True)
class Mail:
    subject: str
    body: str
    thread_links: tuple[str, ...]
    damaged: bool

    @property
    def text(self) -> str:
        return "\n".join(s for s in (self.subject, self.body) if s)


def parse_mail(data: bytes) -> Mail:
    if len(data) > MAX_MESSAGE:
        raise ValueError("Message exceeds the size limit")
    try:
        msg = BytesParser(policy=policy.default).parsebytes(data)
        subject = re.sub(r"(?i)^(?:(?:re|fw|fwd)\s*:\s*)+", "", str(msg.get("Subject", "")))
        links = {
            hashlib.sha256(token.casefold().encode()).hexdigest()
            for field in ("Message-ID", "In-Reply-To", "References")
            for value in msg.get_all(field, [])
            for token in LINK.findall(str(value))
        }
        body = _clean(_body(msg))
        return Mail(
            _clean(_visible(subject)),
            body,
            tuple(sorted(links)),
            any(p.defects for p in msg.walk()),
        )
    except (MessageError, ValueError, LookupError, TypeError, RecursionError, AssertionError):
        return Mail("", "", (), True)
