import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import lab


class DiffusionSamplingTest(unittest.TestCase):
    def test_identifies_diffusion_models(self):
        self.assertTrue(lab.is_diffusion_model("diffusiongemma-26b-a4b"))
        self.assertTrue(lab.is_diffusion_model("diffusiongemma-26B-A4B-it-f7f5b7f5"))
        self.assertFalse(lab.is_diffusion_model("qwen3.5-9b"))

    def test_the_registry_marks_its_diffusion_models(self):
        # #271: knowing a model is one needs a flag the exporter can read, not just the word in the served id
        meta = json.loads((lab.REG / "models.json").read_text(encoding="utf-8"))
        self.assertIn("diffusiongemma-26b-a4b", {m for m, r in meta["models"].items() if r.get("diffusion")})

    def test_the_record_identifies_a_model_whose_served_id_does_not_say_so(self):
        # a gateway or an engine alias can serve the model under a name without "diffusion" in it
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "models.json").write_text(json.dumps(
                {"models": {"widget-9b": {"family": "gemma", "diffusion": True}}, "builds": {}}), encoding="utf-8")
            with patch.object(lab, "REG", Path(d)):
                self.assertTrue(lab.is_diffusion_model("widget-9b"))
                self.assertFalse(lab.is_diffusion_model("other-9b"))
                self.assertNotIn("temperature", lab.strip_diffusion_sampling({"model": "widget-9b", "temperature": 0.6, "stream": True}))

    def test_strips_unsupported_sampling_params_for_diffusion(self):
        payload = {
            "model": "diffusiongemma-26B-A4B-it-f7f5b7f5",
            "messages": [{"role": "user", "content": "hi"}],
            "temperature": 0.6,
            "min_p": 0.05,
            "seed": 42,
            "min_tokens": 1,
            "logit_bias": {},
            "bad_words": ["x"],
            "allowed_token_ids": [1, 2],
            "stream": True,
        }
        cleaned = lab.strip_diffusion_sampling(payload)
        for forbidden in lab.DIFFUSION_UNSUPPORTED_SAMPLING:
            self.assertNotIn(forbidden, cleaned)
        self.assertTrue(cleaned["stream"])

    def test_chat_omits_temperature_for_diffusion_and_keeps_it_for_standard_models(self):
        sent_bodies = []

        def fake_call(endpoint, path, body=None, timeout=3600):
            sent_bodies.append(body)
            return {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 5, "completion_tokens": 2}}, 0.1

        with patch.object(lab, "call", side_effect=fake_call):
            lab.chat("http://localhost:8000", "diffusiongemma-26B-A4B-it-f7f5b7f5", [{"role": "user", "content": "hi"}])
            lab.chat("http://localhost:8000", "qwen3.5-9b", [{"role": "user", "content": "hi"}])

        self.assertNotIn("temperature", sent_bodies[0])
        self.assertEqual(sent_bodies[1].get("temperature"), 0.6)

    def test_the_speed_gate_omits_sampling_for_a_diffusion_model(self):
        sent = []

        class Stream:
            def __init__(self, lines):
                self.lines = lines

            def __iter__(self):
                return iter(self.lines)

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        def fake_urlopen(req, timeout=None):
            sent.append(json.loads(req.data))
            return Stream([b'data: {"choices":[{"delta":{"content":"hi"}}]}\n', b"data: [DONE]\n"])

        with patch.object(lab.urllib.request, "urlopen", side_effect=fake_urlopen), \
                patch.object(lab, "count", return_value=(10, "tokenizer")):
            lab.stream_rate("http://localhost:8000", "diffusiongemma-26b-a4b", "tell me a story")
            lab.stream_rate("http://localhost:8000", "qwen3.5-9b", "tell me a story")
        self.assertNotIn("temperature", sent[0])
        self.assertEqual(sent[1].get("temperature"), 0.8)


if __name__ == "__main__":
    unittest.main()
