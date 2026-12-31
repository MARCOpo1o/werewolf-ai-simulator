"""Refusal / suspension logging for Anthropic models via LiteLLM.

Fake responses only: no network call is made.
"""
import json
import unittest
from types import SimpleNamespace
from unittest import mock

try:
    import httpx
    import litellm
    HAS_LITELLM = True
except ImportError:
    HAS_LITELLM = False

from werewolf.llm.provider import ModelRequest
from werewolf.llm.records import CallContext, ErrorCategory, UsageRecord

if HAS_LITELLM:
    from werewolf.llm import litellm_provider as lp

SUSPENSION_BODY = {
    "type": "error",
    "error": {
        "type": "permission_error",
        "message": 'model: "claude-opus-5-5" is suspended for this organization '
                   "until 2026-12-18T02:29:03Z. The suspension is temporary.",
        "details": {"error_code": "model_access_suspended_" + "x" * 300},
    },
}

REFUSAL_DETAILS = {"category": "example_category", "explanation": "example explanation"}


def _refusal_response():
    message = litellm.Message(content=None, refusal=REFUSAL_DETAILS["explanation"])
    message.provider_specific_fields = {"stop_reason": "refusal",
                                        "stop_details": REFUSAL_DETAILS}
    return SimpleNamespace(
        usage=SimpleNamespace(prompt_tokens=1600, completion_tokens=0, total_tokens=1600,
                              completion_tokens_details=None, prompt_tokens_details=None),
        choices=[SimpleNamespace(message=message, finish_reason="content_filter")],
        model="claude-opus-5-5",
        id="chatcmpl-local-id",
        _hidden_params={"additional_headers": {"llm_provider-request-id": "req_fake123"}},
    )


def _record(result):
    ctx = CallContext(game_id="g", round=1, phase="day_vote", required_action="vote",
                      player_id=1, player_role="villager", player_team="village")
    return UsageRecord(context=ctx, provider="litellm", requested_model="anthropic/claude-opus-5-5",
                       finish_reason=result.finish_reason, api_ok=result.ok,
                       error_category=result.error_category,
                       provider_metadata=dict(result.provider_metadata)).to_json_dict()


REQUEST = ModelRequest(model="anthropic/claude-opus-5-5", system_prompt="s", user_prompt="u")


@unittest.skipUnless(HAS_LITELLM, "litellm not installed")
class RefusalLoggingTests(unittest.TestCase):
    def test_refusal_keeps_stop_reason_details_and_request_id(self):
        provider = lp.LiteLLMProvider(api_key="sk-fake")
        with mock.patch.object(lp.litellm, "completion", return_value=_refusal_response()), \
             mock.patch.object(lp.litellm, "completion_cost", return_value=0.006):
            result = provider.complete(REQUEST)
        self.assertFalse(result.ok)
        self.assertEqual(result.error_category, ErrorCategory.EMPTY_RESPONSE)
        self.assertEqual(result.finish_reason, "content_filter")  # unchanged coding
        rec = _record(result)
        meta = rec["provider_metadata"]
        self.assertEqual(meta["provider_stop_reason"], "refusal")
        self.assertEqual(meta["stop_details"], REFUSAL_DETAILS)
        self.assertEqual(meta["refusal_explanation"], "example explanation")
        self.assertEqual(meta["provider_request_id_header"], "req_fake123")
        json.dumps(rec)  # record stays serializable

    def test_normal_response_adds_no_refusal_fields(self):
        message = litellm.Message(content='{"a": 1}')
        response = _refusal_response()
        response.choices = [SimpleNamespace(message=message, finish_reason="stop")]
        meta = lp.response_metadata(response, message)
        self.assertNotIn("stop_details", meta)
        self.assertNotIn("refusal_explanation", meta)
        self.assertEqual(meta["provider_request_id_header"], "req_fake123")

    def test_suspension_error_is_logged_in_full(self):
        exc = litellm.exceptions.PermissionDeniedError(
            message="AnthropicException - " + json.dumps(SUSPENSION_BODY),
            llm_provider="anthropic", model="claude-opus-5-5",
            response=httpx.Response(403, request=httpx.Request("POST", "https://example.invalid"),
                                    headers={"request-id": "req_403fake"}),
        )
        provider = lp.LiteLLMProvider(api_key="sk-fake")
        with mock.patch.object(lp.litellm, "completion", side_effect=exc):
            result = provider.complete(REQUEST)
        self.assertEqual(result.error_category, ErrorCategory.AUTHENTICATION_ERROR)
        meta = _record(result)["provider_metadata"]
        self.assertEqual(meta["error_status"], 403)
        self.assertEqual(meta["error_body"], SUSPENSION_BODY)  # full error_code, no 300-char cut
        self.assertGreater(len(meta["error_message_full"]), 300)
        self.assertEqual(meta["provider_request_id_header"], "req_403fake")

    def test_error_metadata_redacts_keys(self):
        meta = lp.error_metadata(Exception('bad key sk-secret123 {"error": {"type": "x"}}'))
        self.assertNotIn("sk-secret123", json.dumps(meta))
        self.assertEqual(meta["error_body"], {"error": {"type": "x"}})

    def test_no_server_side_fallback_is_requested(self):
        kwargs = lp.build_completion_kwargs(REQUEST, api_key="sk-fake", timeout=10)
        for forbidden in ("fallbacks", "betas", "extra_headers", "extra_body"):
            self.assertNotIn(forbidden, kwargs)


if __name__ == "__main__":
    unittest.main()
