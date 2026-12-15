"""Regression tests for imported vLLM reference commands and draft launches."""

import unittest

from synthesize_launches import synthesize
from tokenize_observed_command import parse_observed_command


class ReferenceLaunchTests(unittest.TestCase):
    def test_chat_template_object_is_one_argument(self):
        value = '{"enable_thinking": false}'
        for raw in (value, f"'{value}'"):
            with self.subTest(raw=raw):
                parsed = parse_observed_command(f"vllm serve model --default-chat-template-kwargs {raw} --enable-auto-tool-choice")
                self.assertEqual(parsed.fidelity, "faithful")
                self.assertEqual(parsed.arguments[-3:], ["--default-chat-template-kwargs", value, "--enable-auto-tool-choice"])

    def test_flag_inside_quoted_text_is_not_an_option(self):
        text = 'example: --default-chat-template-kwargs {"x": false}'
        parsed = parse_observed_command(f"echo '{text}'")
        self.assertEqual(parsed.arguments, ["echo", text])

    def test_truncated_object_is_lossy(self):
        parsed = parse_observed_command('vllm serve model --default-chat-template-kwargs {"enable_thinking": false')
        self.assertEqual(parsed.fidelity, "lossy")
        self.assertFalse(parsed.arguments)

    def test_missing_artifact_is_not_a_base_model_launch(self):
        recipe = {"engine": {"name": "vllm"}}
        instance = {"repository": "org/model", "weights": {"format": "AWQ"}}
        draft, _ = synthesize(recipe, instance)
        self.assertIsNotNone(draft)
        instance["facts"] = {"weights.size_gb": {
            "state": "unknown", "reason": "artifact-not-present-at-pinned-huggingface-revision",
        }}
        draft, reason = synthesize(recipe, instance)
        self.assertIsNone(draft)
        self.assertIn("artifact", reason)
