import xos

_BG          = xos.color.BLACK
_MSG_SIZE    = 26.0
_LABEL_SIZE  = 22.0
_HEADER_SIZE = 20.0
_INPUT_H     = 0.10
_HEADER_H    = 0.06


def _text(app, x1, y1, x2, y2, **kw):
    x1, y1, x2, y2 = app.safe_region.renormalize(x1, y1, x2, y2)
    base = dict(font=None, color=xos.color.WHITE, size=_MSG_SIZE,
                selectable=True, show_cursor=False,
                editable=False, scrollable=False)
    base.update(kw)
    return xos.ui.text("", x1=x1, y1=y1, x2=x2, y2=y2, **base)


class ChatApp(xos.Application):
    def __init__(self):
        super().__init__()

        self._model_name = "LLaMA 3.2 · 1B Instruct"
        self._model      = xos.ai.chat.llama.load("1b-instruct")
        self._messages   = []
        self._generating = False

        self.keyboard  = xos.ui.onscreen_keyboard()
        self.header    = _text(self, 0.0, 0.0, 1.0, _HEADER_H,
                               size=_HEADER_SIZE, selectable=False)
        self.history   = _text(self, 0.0, _HEADER_H + 0.005, 1.0, 0.85,
                               scrollable=True)
        self.input_box = _text(self, 0.0, 0.87, 1.0, 0.97,
                               editable=True, show_cursor=True)

    # ------------------------------------------------------------------ logic

    def _build_raw(self):
        parts = ["<|begin_of_text|>"]
        for m in self._messages:
            parts.append(
                f"<|start_header_id|>{m['role']}<|end_header_id|>\n\n"
                f"{m['content']}<|eot_id|>"
            )
        parts.append("<|start_header_id|>assistant<|end_header_id|>\n\n")
        return "".join(parts)

    def _submit(self, text):
        text = text.strip()
        if not text or self._generating:
            return
        self._messages.append({"role": "user", "content": text})
        self._generating = True
        self._model.submit(self._build_raw(), template=False)

    def _clear_input(self):
        nid = getattr(self.input_box, "_native_id", None)
        if nid is not None:
            try:
                xos.ui._text_set_document(int(nid), "", False)
            except Exception:
                pass
        self.input_box.text = ""

    def _history_markup(self):
        lines = []
        for m in self._messages:
            if m["role"] == "user":
                label = f"[You](color=CYAN size={_LABEL_SIZE})"
            else:
                label = f"[AI ](color=GREEN size={_LABEL_SIZE})"
            lines.append(f"{label}  {m['content']}")
        if self._generating:
            dots = "." * (1 + (self.t // 20) % 3)
            lines.append(f"[thinking{dots}](color=GRAY size={_LABEL_SIZE})")
        return "\n\n".join(lines)

    def _header_markup(self):
        status = (
            f"[●](color=YELLOW size={_HEADER_SIZE})"
            if self._generating
            else f"[●](color=GREEN size={_HEADER_SIZE})"
        )
        return (
            f"  [xos chat](color=WHITE size={_HEADER_SIZE})  "
            f"[·](color=GRAY size={_HEADER_SIZE})  "
            f"[{self._model_name}](color=GRAY size={_HEADER_SIZE})  "
            f"{status}"
        )

    # ------------------------------------------------------------------ tick

    def tick(self):
        # Poll worker — same pattern as transcribe draining result_rx each tick.
        if self._generating:
            reply = self._model.poll()
            if reply is not None:
                self._messages.append({"role": "assistant", "content": reply})
                self._generating = False

        self.input_box.focused = True
        self.keyboard.tick(self)
        self.frame.clear(_BG)

        # Dynamic layout: input box always sits just above keyboard.
        kb = self.keyboard.y1
        self.input_box.y1 = kb - _INPUT_H
        self.input_box.y2 = kb
        self.history.y2   = self.input_box.y1 - 0.01

        self.header.text  = self._header_markup()
        self.history.text = self._history_markup()

        # Enter submits.
        raw = getattr(self.input_box, "text", "")
        if "\n" in raw or "\r" in raw:
            line = raw.replace("\r", "").split("\n")[0]
            self._submit(line)
            self._clear_input()

        self.header.tick(self)
        self.history.tick(self)
        self.input_box.tick(self)
        self.header.render(self)
        self.history.render(self)
        self.input_box.render(self)

    def on_events(self):
        self.keyboard.on_events(self)
        self.input_box.on_events(self)
        self.history.on_events(self)


if __name__ == "__main__":
    ChatApp().run()
