import xos

_BG          = xos.color.BLACK
_MSG_SIZE    = 26.0
_LABEL_SIZE  = 22.0
_HEADER_SIZE = 20.0
_INPUT_H     = 0.10
_HEADER_H    = 0.06

_TOKEN_CHARS   = 1.3   # rough chars-per-token estimate for English
_CTX_THRESHOLD = 3000  # estimated tokens before triggering summarisation
_KEEP_RECENT   = 4     # messages to keep verbatim (2 full turns)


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

        self._model_name    = "LLaMA 3.2 · 1B Instruct"
        self._model         = None
        self._model_error   = ""
        try:
            self._model = xos.ai.chat.llama.load("1b-instruct", template=None, backend="burn")
        except Exception as exc:
            self._model_error = str(exc)
        self._messages      = []
        self._generating    = False
        self._summarizing   = False
        self._current_reply = ""
        self._summary_buf   = ""
        self._stream_handle = None
        self._gen_start     = None
        self._gen_tokens    = 0

        self.keyboard  = xos.ui.onscreen_keyboard()
        self.header    = _text(self, 0.0, 0.0, 1.0, _HEADER_H,
                               size=_HEADER_SIZE, selectable=False)
        self.history   = _text(self, 0.0, _HEADER_H + 0.005, 1.0, 0.85,
                               scrollable=True)
        self.input_box = _text(self, 0.0, 0.87, 1.0, 0.97,
                               editable=True, show_cursor=True)

    # ------------------------------------------------------------------ history

    def _estimate_tokens(self):
        chars = sum(len(m["content"]) for m in self._messages)
        return int(chars / _TOKEN_CHARS)

    def _needs_summary(self):
        return (
            len(self._messages) > _KEEP_RECENT
            and self._estimate_tokens() > _CTX_THRESHOLD
        )

    def _build_summary_prompt(self):
        to_summarize = self._messages[:-_KEEP_RECENT]
        parts = ["<|begin_of_text|>"]
        for m in to_summarize:
            parts.append(
                f"<|start_header_id|>{m['role']}<|end_header_id|>\n\n"
                f"{m['content']}<|eot_id|>"
            )
        parts.append(
            "<|start_header_id|>user<|end_header_id|>\n\n"
            "Summarise this conversation so far in 2-3 sentences, "
            "preserving the key facts and context.\n"
            "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
        )
        return "".join(parts)

    def _start_summary(self):
        if self._model is None:
            self._summarizing = False
            self._summary_buf = ""
            self._stream_handle = None
            return
        self._summarizing   = True
        self._summary_buf   = ""
        self._stream_handle = self._model.forward(
            self._build_summary_prompt(), streaming=True
        )

    def _apply_summary(self, text):
        self._messages = [
            {"role": "system", "content": f"Summary of earlier conversation: {text.strip()}"}
        ] + self._messages[-_KEEP_RECENT:]
        self._summarizing = False
        self._summary_buf = ""

    def _build_raw(self):
        parts = ["<|begin_of_text|>"]
        for m in self._messages:
            parts.append(
                f"<|start_header_id|>{m['role']}<|end_header_id|>\n\n"
                f"{m['content']}<|eot_id|>"
            )
        parts.append("<|start_header_id|>assistant<|end_header_id|>\n\n")
        return "".join(parts)

    # ------------------------------------------------------------------ input

    def _submit(self, text):
        text = text.strip()
        if not text or self._generating or self._summarizing:
            return
        self._messages.append({"role": "user", "content": text})
        if self._model is None:
            reason = self._model_error if self._model_error else "model unavailable in this build"
            self._messages.append({
                "role": "assistant",
                "content": (
                    "Chat model is unavailable here. "
                    "Run native build with llama_ct2 enabled to use local chat.\n"
                    f"({reason})"
                ),
            })
            return
        self._current_reply = ""
        self._generating    = True
        self._gen_start     = None
        self._gen_tokens    = 0
        self._stream_handle = self._model.forward(self._build_raw(), streaming=True)

    def _clear_input(self):
        nid = getattr(self.input_box, "_native_id", None)
        if nid is not None:
            try:
                xos.ui._text_set_document(int(nid), "", False)
            except Exception:
                pass
        self.input_box.text = ""

    # ------------------------------------------------------------------ render

    def _history_markup(self):
        lines = []
        for m in self._messages:
            if m["role"] == "user":
                label = f"[You](color=CYAN size={_LABEL_SIZE})"
                lines.append(f"{label}  {m['content']}")
            elif m["role"] == "assistant":
                label = f"[AI ](color=GREEN size={_LABEL_SIZE})"
                tps   = m.get("tps")
                stat  = f"\n[{tps:.1f} tok/s](color=GRAY size=16)" if tps else ""
                lines.append(f"{label}  {m['content']}{stat}")
        if self._generating:
            label = f"[AI ](color=GREEN size={_LABEL_SIZE})"
            reply = self._current_reply if self._current_reply else "…"
            lines.append(f"{label}  {reply}▍")
        elif self._summarizing:
            lines.append(f"[···](color=CYAN size={_LABEL_SIZE})  [compressing memory…](color=CYAN size={_MSG_SIZE})")
        return "\n\n".join(lines)

    def _header_markup(self):
        if self._summarizing:
            status = f"[●](color=CYAN size={_HEADER_SIZE})"
            note   = f"  [compressing…](color=CYAN size={_HEADER_SIZE})"
        elif self._generating:
            status = f"[●](color=YELLOW size={_HEADER_SIZE})"
            if self._gen_start and self._gen_tokens > 0:
                elapsed = xos.time.perf_counter() - self._gen_start
                live    = self._gen_tokens / elapsed if elapsed else 0
                note    = f"  [{live:.1f} tok/s](color=YELLOW size={_HEADER_SIZE})"
            else:
                note    = ""
        else:
            status = f"[●](color=GREEN size={_HEADER_SIZE})"
            note   = ""
        return (
            f"  [xos chat](color=WHITE size={_HEADER_SIZE})  "
            f"[·](color=GRAY size={_HEADER_SIZE})  "
            f"[{self._model_name}](color=GRAY size={_HEADER_SIZE})  "
            f"{status}{note}"
        )

    # ------------------------------------------------------------------ tick

    def tick(self):
        if self._stream_handle is not None:
            while True:
                result = self._stream_handle.poll()
                if result.done:
                    self._stream_handle = None
                    if self._summarizing:
                        self._apply_summary(self._summary_buf)
                    else:
                        elapsed = xos.time.perf_counter() - self._gen_start if self._gen_start else None
                        tps     = self._gen_tokens / elapsed if elapsed else None
                        self._messages.append({"role": "assistant", "content": self._current_reply, "tps": tps})
                        self._current_reply = ""
                        self._generating    = False
                        if self._needs_summary():
                            self._start_summary()
                    break
                elif result.ready:
                    if self._summarizing:
                        self._summary_buf += result.token
                    else:
                        if self._gen_start is None:
                            self._gen_start = xos.time.perf_counter()
                        self._gen_tokens    += 1
                        self._current_reply += result.token
                else:
                    break

        self.input_box.focused = True
        self.keyboard.tick(self)
        self.frame.clear(_BG)

        kb = self.keyboard.y1
        self.input_box.y1 = kb - _INPUT_H
        self.input_box.y2 = kb
        self.history.y2   = self.input_box.y1 - 0.01

        self.header.text  = self._header_markup()
        self.history.text = self._history_markup()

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
