import xos
import time

@xos.test
def test_model_path():
    models_path = xos.path.models()
    assert models_path is not None, "xos.path.models() returned None"
    assert len(models_path) > 0, "xos.path.models() returned empty string"

    system = xos.system.get_system_type()
    models_normalized = models_path.replace("\\", "/")
    if system == "Windows":
        assert "AppData/Local/xos/models" in models_normalized, (
            f"Expected ...AppData/Local/xos/models on Windows, got: {models_path}"
        )
    elif system in ("MacOS", "Linux", "IOS"):
        assert models_normalized.endswith("/.xos/models"), (
            f"Expected path to end with /.xos/models on {system}, got: {models_path}"
        )


@xos.test
def test_whisper_tiny_inference():
    sample_rate = 16000
    silence = [0.0] * (sample_rate // 2)

    try:
        model = xos.ai.whisper.load("tiny")
        result = model.forward(silence, sample_rate=sample_rate)
    except RuntimeError as e:
        if "unavailable in this build" in str(e):
            return
        raise

    assert isinstance(result, str), (
        f"Expected whisper.forward() to return a string, got: {type(result)}"
    )

    model_dir = xos.path.dotxos / "models" / "whisper" / "tiny-ct2"
    for filename in ("model.bin", "config.json", "tokenizer.json", "preprocessor_config.json"):
        f = model_dir / filename
        assert f.exists(), f"Missing expected model file: {f}"

@xos.test
def test_llama_ct2_inference():
    try:
        model = xos.ai.chat.llama.load("1b-instruct", backend="ct2")
        result = model.forward("Reply with one word: yes")
    except RuntimeError as e:
        if "unavailable in this build" in str(e):
            return
        raise

    assert isinstance(result, str), (
        f"Expected forward() to return string, got: {type(result)}"
    )

    assert len(result.strip()) > 0, (
        "Expected non-empty inference result"
    )

    model_dir = (
        xos.path.dotxos
        / "models"
        / "chat"
        / "llama"
        / "1b-instruct-ct2"
    )

    for filename in (
        "model.bin",
        "config.json",
        "vocabulary.json",
    ):
        f = model_dir / filename
        assert f.exists(), (
            f"Missing expected model file: {f}"
        )


@xos.test
def test_llama_ct2_streaming():
    try:
        model = xos.ai.chat.llama.load("1b-instruct", backend="ct2")
        handle = model.forward("Reply with one word: yes", streaming=True)
    except RuntimeError as e:
        if "unavailable in this build" in str(e):
            return
        raise

    result = ""
    deadline = time.time() + 120

    while time.time() < deadline:
        poll = handle.poll()
        if poll.done:
            break
        if poll.ready:
            result += poll.token
        else:
            time.sleep(0.001)

    assert len(result.strip()) > 0, "Expected non-empty streaming result"


@xos.test
def test_llama_burn_inference():
    try:
        model = xos.ai.chat.llama.load("1b-instruct", backend="burn")
        result = model.forward("Reply with one word: yes")
    except RuntimeError as e:
        if "unavailable in this build" in str(e):
            return
        raise

    assert isinstance(result, str), (
        f"Expected forward() to return string, got: {type(result)}"
    )
    assert len(result.strip()) > 0, "Expected non-empty inference result"

    model_dir = (
        xos.path.dotxos
        / "models"
        / "chat"
        / "llama"
        / "1b-instruct-burn"
    )

    for filename in ("1b-instruct.cfg", "1b-instruct-tokenizer.json"):
        f = model_dir / filename
        assert f.exists(), f"Missing expected model file: {f}"

    bpk     = model_dir / "1b-instruct.bpk"
    bpk_f16 = model_dir / "1b-instruct-f16.bpk"
    assert bpk.exists() or bpk_f16.exists(), (
        f"Missing weights: expected {bpk} or {bpk_f16}"
    )


@xos.test
def test_llama_burn_streaming():
    try:
        model = xos.ai.chat.llama.load("1b-instruct", backend="burn")
        handle = model.forward("Reply with one word: yes", streaming=True)
    except RuntimeError as e:
        if "unavailable in this build" in str(e):
            return
        raise

    result = ""
    deadline = time.time() + 120

    while time.time() < deadline:
        poll = handle.poll()
        if poll.done:
            break
        if poll.ready:
            result += poll.token
        else:
            time.sleep(0.001)

    assert len(result.strip()) > 0, "Expected non-empty streaming result"