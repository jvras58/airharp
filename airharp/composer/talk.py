"""The talk box: type a request to the composer inside the window, Enter sends it, Esc closes it.

Key codes come from cv2.waitKeyEx, so special keys keep their full code: GTK reports them as
X keysyms (0xff0d for Enter), while other backends use plain ASCII (13).
"""

SUBMIT = {10, 13, 0xFF0D, 0xFF8D}
CANCEL = {27, 0xFF1B}
ERASE = {8, 0xFF08}
MAX_LENGTH = 200


class TalkBox:
    def __init__(self) -> None:
        self.text: str | None = None

    @property
    def open(self) -> bool:
        return self.text is not None

    def start(self) -> None:
        self.text = ""

    def key(self, code: int) -> str | None:
        """Apply one key to the text; returns the request when Enter sends one."""
        if self.text is None:
            return None
        if code in SUBMIT:
            request, self.text = self.text.strip(), None
            return request or None
        if code in CANCEL:
            self.text = None
        elif code in ERASE:
            self.text = self.text[:-1]
        elif 32 <= code <= 255 and code != 127 and len(self.text) < MAX_LENGTH:
            self.text += chr(code)
        return None
