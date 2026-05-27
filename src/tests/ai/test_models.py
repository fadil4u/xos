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
    # 0.5 seconds of silence at 16kHz — valid audio, whisper returns empty string or whitespace
    sample_rate = 16000
    silence = [0.0] * (sample_rate // 2)

    try:
        model = xos.ai.whisper.load("tiny")
        result = model.forward(silence, sample_rate=sample_rate)
    except RuntimeError as e:
        if "unavailable in this build" in str(e):
            return  # whisper_ct2 feature not compiled in — skip
        raise

    assert isinstance(result, str), (
        f"Expected whisper.forward() to return a string, got: {type(result)}"
    )

    # verify all required model files landed under xos.path.models()
    model_dir = xos.path.dotxos / "models" / "whisper" / "tiny-ct2"
    for filename in ("model.bin", "config.json", "tokenizer.json", "preprocessor_config.json"):
        f = model_dir / filename
        assert f.exists(), f"Missing expected model file: {f}"


@xos.test
def test_llama_ct2_inference():
    try:
        model = xos.ai.chat.llama.load("1b-instruct")
        result = model.forward("Reply with one word: yes")
    except RuntimeError as e:
        if "unavailable in this build" in str(e):
            return  # llama_ct2 feature not compiled in — skip
        raise

    assert isinstance(result, str), (
        f"Expected llama.forward() to return a string, got: {type(result)}"
    )
    assert len(result.strip()) > 0, "Expected non-empty reply from LLaMA"

    model_dir = xos.path.dotxos / "models" / "chat" / "llama" / "1b-instruct-ct2"
    for filename in ("model.bin", "config.json", "vocabulary.json"):
        f = model_dir / filename
        assert f.exists(), f"Missing expected model file: {f}"


@xos.test
def test_llama_ct2_async():
    try:
        model = xos.ai.chat.llama.load("1b-instruct")
        model.submit("Reply with one word: yes")
    except RuntimeError as e:
        if "unavailable in this build" in str(e):
            return  # llama_ct2 feature not compiled in — skip
        raise

    deadline = time.time() + 120  # 2 minutes
    result = None
    while time.time() < deadline:
        result = model.poll()
        if result is not None:
            break

    assert result is not None, "poll() never returned a result within 120 seconds"
    assert isinstance(result, str), (
        f"Expected poll() to return a string, got: {type(result)}"
    )
    assert len(result.strip()) > 0, "Expected non-empty reply from async LLaMA poll"
