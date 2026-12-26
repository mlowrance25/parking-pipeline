import huggingface_hub

from pipeline import label_app


def test_local_server_gets_model_name_and_no_hf_token(monkeypatch):
    seen = {}

    class Client:
        def __init__(self, **kwargs):
            seen["init"] = kwargs

        def chat_completion(self, **kwargs):
            seen["call"] = kwargs
            message = type("M", (), {"content": "{}"})
            choice = type("C", (), {"message": message, "finish_reason": "stop"})
            return type("R", (), {"choices": [choice], "usage": None})

    monkeypatch.setattr(huggingface_hub, "InferenceClient", Client)
    monkeypatch.setattr(label_app, "_langfuse", lambda: None)
    label_app.make_caller("qwen2.5:7b", base_url="http://localhost:11434/v1")("hi")
    assert seen["init"] == {"base_url": "http://localhost:11434/v1", "api_key": "local"}
    assert seen["call"]["model"] == "qwen2.5:7b"
