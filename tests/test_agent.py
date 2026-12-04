import json
from uuid import UUID

import httpx
import pytest

from bookrec.agent import (
    AgentError,
    BookAgent,
    RecommendationClient,
    chat_loop,
    main,
    show_books,
)

TASK_ID = UUID("5de38533-579d-442f-80b8-3dfcc0659a5c")
TASK = {
    "task_id": str(TASK_ID),
    "user_id": 4543,
    "k": 3,
    "status": "PENDING",
    "created_at": "2026-12-04T19:00:00Z",
}
BOOK = {
    "user_id": 4543,
    "rank": 1,
    "book_id": 6737,
    "title": "Vinegar Girl",
    "authors": "Anne Tyler",
    "score": 0.14,
    "cold_start": False,
}


def completion(**message):
    return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", **message}}]})


def tool_call(name, arguments, call_id="call_1"):
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)},
    }


def test_agent_calls_bookrec_and_reuses_the_list(capsys):
    task_calls = []
    model_calls = []

    def bookrec(request):
        task_calls.append(request.method)
        if request.method == "POST":
            assert request.url.path == "/api/v1/tasks"
            assert json.loads(request.content) == {"user_id": 4543, "k": 3}
            return httpx.Response(202, json=TASK)
        assert request.url.path == f"/api/v1/tasks/{TASK_ID}"
        if task_calls.count("GET") == 1:
            return httpx.Response(200, json=TASK)
        return httpx.Response(
            200,
            json={**TASK, "status": "COMPLETED", "model_version": "2", "recommendations": [BOOK]},
        )

    def gateway(request):
        assert request.url.path == "/v1/chat/completions"
        body = json.loads(request.content)
        model_calls.append(body)
        if len(model_calls) == 1:
            assert body["tools"][0]["function"]["name"] == "get_recommendations"
            return completion(
                content=None,
                tool_calls=[
                    tool_call("get_recommendations", {"k": 3}),
                    tool_call("get_recommendations", {"k": 4}, call_id="call_2"),
                ],
            )
        return completion(content="Vinegar Girl by Anne Tyler.")

    with (
        httpx.Client(base_url="http://bookrec", transport=httpx.MockTransport(bookrec)) as api,
        httpx.Client(base_url="https://gateway/v1", transport=httpx.MockTransport(gateway)) as llm,
    ):
        agent = BookAgent(llm, "test-model", RecommendationClient(api, 4543, print))
        assert "Vinegar Girl" in agent.reply("Generate three recommendations.")
        assert "Anne Tyler" in agent.reply("Who wrote the first book?")
        show_books(agent.latest)
        agent.reset()
        show_books(agent.latest)
        assert not agent.history

    assert task_calls == ["POST", "GET", "GET"]
    tool_reply, extra_reply = model_calls[1]["messages"][-2:]
    assert tool_reply["role"] == "tool"
    assert tool_reply["tool_call_id"] == "call_1"
    assert json.loads(tool_reply["content"]) == {
        "recommendations": [{"rank": 1, "title": "Vinegar Girl", "authors": "Anne Tyler"}]
    }
    assert extra_reply["tool_call_id"] == "call_2"
    assert "One recommendation task" in extra_reply["content"]
    assert "tools" not in model_calls[1]
    assert "Vinegar Girl" in model_calls[2]["messages"][0]["content"]
    assert model_calls[2]["messages"][1]["content"] == "Generate three recommendations."
    output = capsys.readouterr().out
    assert f"BookRec task {TASK_ID} accepted" in output
    assert "1. Vinegar Girl — Anne Tyler" in output
    assert "No books in the current list." in output


@pytest.mark.parametrize(
    ("name", "arguments", "error"),
    [
        ("unexpected_tool", {}, "Unknown tool."),
        ("get_recommendations", {"k": True}, "must be an integer"),
        ("get_recommendations", {"k": 11}, "must be an integer"),
        ("get_recommendations", {"k": 3, "user_id": 1}, "must be an integer"),
        ("get_recommendations", {"k": 3}, "BookRec could not complete the request."),
    ],
)
def test_agent_reports_tool_errors_without_retrying(name, arguments, error, capsys):
    calls = []

    def bookrec(request):
        calls.append(request.method)
        return httpx.Response(503, headers={"Retry-After": "4"})

    def gateway(request):
        body = json.loads(request.content)
        if "tools" in body:
            return completion(tool_calls=[tool_call(name, arguments)])
        result = json.loads(body["messages"][-1]["content"])
        return completion(content=result["error"])

    with (
        httpx.Client(base_url="http://bookrec", transport=httpx.MockTransport(bookrec)) as api,
        httpx.Client(base_url="https://gateway/v1", transport=httpx.MockTransport(gateway)) as llm,
    ):
        agent = BookAgent(llm, "test-model", RecommendationClient(api, 4543, print))
        assert error in agent.reply("Generate recommendations.")
        assert agent.latest is None

    output = capsys.readouterr().out
    if "could not complete" in error:
        assert calls == ["POST"]
        assert "Try again after 4 seconds." in output
    else:
        assert not calls


@pytest.mark.parametrize(
    ("status", "wait_seconds", "error"),
    [
        ("FAILED", 1, "failed"),
        ("COMPLETED", 1, "no usable recommendations"),
        ("PENDING", 0, "Timed out"),
    ],
)
def test_recommendation_task_errors_include_the_task_id(status, wait_seconds, error):
    def bookrec(request):
        if request.method == "POST":
            return httpx.Response(202, json=TASK)
        return httpx.Response(200, json={**TASK, "status": status})

    with httpx.Client(base_url="http://bookrec", transport=httpx.MockTransport(bookrec)) as api:
        client = RecommendationClient(api, 4543, lambda _: None, wait_seconds=wait_seconds)
        with pytest.raises(AgentError, match=error) as exc:
            client.recommend(3)
        assert str(TASK_ID) in str(exc.value)


@pytest.mark.parametrize(
    ("status", "error"),
    [
        (401, "rejected the credentials"),
        (404, "could not find model 'test-model'"),
        (429, "rate limit"),
    ],
)
def test_chat_loop_commands_and_model_error(monkeypatch, capsys, status, error):
    def gateway(_):
        return httpx.Response(status)

    prompts = iter(["", "/unknown", "Which book?", "/books", "/reset", "/exit"])
    monkeypatch.setattr("builtins.input", lambda _: next(prompts))
    with (
        httpx.Client() as api,
        httpx.Client(base_url="https://gateway/v1", transport=httpx.MockTransport(gateway)) as llm,
    ):
        chat_loop(BookAgent(llm, "test-model", RecommendationClient(api, 4543, print)))

    output = capsys.readouterr().out
    assert "Unknown command." in output
    assert error in output
    assert "No books in the current list." in output
    assert "Chat cleared." in output


def test_entry_point_accepts_eof(monkeypatch, capsys):
    def eof(_):
        raise EOFError

    monkeypatch.setattr("sys.argv", ["bookrec-agent", "--user-id", "4543"])
    monkeypatch.setenv("BOOKREC_LLM_API_KEY", "fake-test-key")
    monkeypatch.setattr("builtins.input", eof)
    main()
    assert "BookRec reading assistant for user 4543" in capsys.readouterr().out


def test_entry_point_requires_gateway_key(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["bookrec-agent", "--user-id", "4543"])
    monkeypatch.delenv("BOOKREC_LLM_API_KEY", raising=False)
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
    assert "BOOKREC_LLM_API_KEY" in capsys.readouterr().err
