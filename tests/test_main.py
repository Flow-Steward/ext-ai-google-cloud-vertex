"""Account-scoped host envelope dispatch."""

import json

import pytest
import requests

import main
import runtime


def test_query_receives_only_its_account_resource_snapshots(monkeypatch):
    seen = []
    monkeypatch.setitem(
        main.QUERIES, "llm.list_models", lambda request: seen.append(request) or {"models": []}
    )
    payload = {
        "contract_version": "extension_host_v2",
        "mode": "query",
        "query": {"query_id": "llm.list_models", "params": {}},
        "runtime_context": {
            "account_id": "account-1",
            "group_id": None,
            "for_each_id": None,
            "step_id": None,
            "step_execution_id": None,
            "resources": {
                "provider_secrets": {"service_account_json": "opaque-test-secret"},
                "connection_config": {"project_id": "sample-project", "location": "global"},
            },
        },
    }
    response, code = main.handle(payload)
    assert code == 0 and response["ok"]
    assert seen[0]["connection"]["connection_config"] == {
        "project_id": "sample-project",
        "location": "global",
    }
    assert seen[0]["connection"]["credentials"] == {"service_account_json": "opaque-test-secret"}


def test_invalid_envelope_never_invokes_provider(monkeypatch):
    invoked = []
    monkeypatch.setitem(main.QUERIES, "llm.list_models", lambda request: invoked.append(request))
    response, code = main.handle({"mode": "query", "query": {"query_id": "llm.list_models"}})
    assert code == 2 and not response["ok"]
    assert invoked == []


def _vertex_action(action_id, messages, **settings):
    return {
        "contract_version": "extension_host_v2",
        "mode": "action",
        "action": {
            "action_id": action_id,
            "input": {"model_id": "gemini-2.5-flash", "messages": messages, **settings},
        },
        "runtime_context": {
            "account_id": "account-1",
            "group_id": None,
            "for_each_id": None,
            "step_id": None,
            "step_execution_id": None,
            "resources": {},
        },
    }


@pytest.fixture
def vertex_http(monkeypatch):
    class Credentials:
        def before_request(self, *_args):
            pass

    monkeypatch.setattr(
        runtime, "connection", lambda _request: ("sample-project", "global", Credentials())
    )
    outbound = []

    def send(_session, request, **_kwargs):
        outbound.append(request)
        response = requests.Response()
        response.status_code = 200
        response._content = json.dumps(
            {
                "candidates": [
                    {
                        "content": {"role": "model", "parts": [{"text": '{"value":"ok"}'}]},
                        "finishReason": "STOP",
                    }
                ],
                "usageMetadata": {"promptTokenCount": 6, "candidatesTokenCount": 4},
            }
        ).encode()
        response._content_consumed = True
        return response

    monkeypatch.setattr(requests.Session, "send", send)
    return outbound


@pytest.mark.parametrize("action_id", ["llm.chat", "llm.chat_structured"])
def test_vertex_actions_send_ordered_inline_file_parts(vertex_http, action_id):
    messages = [
        {"role": "system", "content": "Use the files to answer."},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Compare these files."},
                {
                    "type": "file",
                    "filename": "first.pdf",
                    "mime_type": "application/pdf",
                    "base64": "JVBERi0xLjcK",
                },
                {"type": "text", "text": "Review this next."},
                {
                    "type": "file",
                    "filename": "notes.txt",
                    "mime_type": "text/plain",
                    "base64": "aGVsbG8K",
                },
                {
                    "type": "file",
                    "filename": "photo.png",
                    "mime_type": "image/png",
                    "base64": "iVBORw0KGgo=",
                },
            ],
        },
    ]
    expected = {
        "systemInstruction": {"parts": [{"text": "Use the files to answer."}]},
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"text": "Compare these files."},
                    {"inlineData": {"mimeType": "application/pdf", "data": "JVBERi0xLjcK"}},
                    {"text": "Review this next."},
                    {"inlineData": {"mimeType": "text/plain", "data": "aGVsbG8K"}},
                    {"inlineData": {"mimeType": "image/png", "data": "iVBORw0KGgo="}},
                ],
            },
        ],
    }
    settings = {}
    if action_id == "llm.chat_structured":
        schema = {"type": "object", "properties": {"value": {"type": "string"}}}
        settings["schema"] = schema
        expected["generationConfig"] = {
            "responseMimeType": "application/json",
            "responseJsonSchema": schema,
        }
    else:
        replay = {
            "functionCall": {"name": "lookup", "args": {"id": 1}, "id": "call-1"},
            "thoughtSignature": "b3BhcXVl",
        }
        messages.extend(
            [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"id": "call-1", "name": "lookup", "arguments": {"id": 1}}],
                    "continuation": {"vertex_parts": [replay]},
                },
                {
                    "role": "tool",
                    "tool_call_id": "call-1",
                    "content": [{"type": "file", "status": "ready"}],
                },
            ]
        )
        expected["contents"].extend(
            [
                {
                    "role": "model",
                    "parts": [
                        {
                            "functionCall": {"name": "lookup", "args": {"id": 1}, "id": "call-1"},
                            "thoughtSignature": "b3BhcXVl",
                        }
                    ],
                },
                {
                    "role": "user",
                    "parts": [
                        {
                            "functionResponse": {
                                "name": "lookup",
                                "id": "call-1",
                                "response": {"result": [{"type": "file", "status": "ready"}]},
                            }
                        }
                    ],
                },
            ]
        )

    reply, code = main.handle(_vertex_action(action_id, messages, **settings))

    assert code == 0, reply
    assert reply["result"]["message"]["content"] == '{"value":"ok"}'
    if action_id == "llm.chat_structured":
        assert reply["result"]["structured_output"] == {"value": "ok"}
    [request] = vertex_http
    assert request.method == "POST"
    assert request.url.endswith("/publishers/google/models/gemini-2.5-flash:generateContent")
    assert json.loads(request.body) == expected


@pytest.mark.parametrize(
    ("role", "mime_type"),
    [
        pytest.param("user", "application/zip", id="unsupported-mime"),
        pytest.param("system", "application/pdf", id="system-file"),
        pytest.param("assistant", "application/pdf", id="assistant-file"),
        pytest.param("tool", "application/pdf", id="tool-file"),
    ],
)
def test_vertex_actions_reject_unsupported_file_input_before_http(vertex_http, role, mime_type):
    messages = [
        {
            "role": role,
            "content": [
                {
                    "type": "file",
                    "filename": "private-input",
                    "mime_type": mime_type,
                    "base64": "c2VjcmV0",
                }
            ],
        }
    ]

    reply, code = main.handle(_vertex_action("llm.chat", messages))

    assert code == 2
    assert reply["error_code"] == "file_input_unsupported"
    assert reply["definitely_no_external_effect"] is True
    assert reply["retryable"] is False
    assert "private-input" not in json.dumps(reply)
    assert "c2VjcmV0" not in json.dumps(reply)
    assert not vertex_http
