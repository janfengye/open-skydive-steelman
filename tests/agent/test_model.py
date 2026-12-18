import asyncio
import json
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from typing import Any

import httpx
import pytest

from open_skydive.agent.conversation import Conversation
from open_skydive.agent.model import (
    RESERVED_MODEL_PARAMS,
    Model,
    ModelError,
    ModelReply,
    Purpose,
    ReplyCut,
    Verdict,
    VerdictReading,
)
from open_skydive.settings import Settings

KEY = "sk-test-secret-123"


@pytest.fixture
def make_settings():
    def build(**overrides) -> Settings:
        fields = {
            "openai_base_url": "http://gateway.test/v1",
            "openai_api_key": KEY,
            "openai_model": "alias-a",
            "openai_model_params": {},
            "dexter_server_url": "ws://dexter.test",
            "speech_model": "mlx-community/parakeet-tdt-0.6b-v2",
            "listen_shortcut": "alt_r",
            "snapshot_interval_ms": 300,
            "pause_snapshot_ms": 90,
            "end_pause_ms": 700,
            "observe_wait_ms": 50,
            "sessions_dir": "tmp/sessions",
            "session_idle_s": 300,
            "model_retries": 0,
        }
        return Settings(_env_file=None, **{**fields, **overrides})

    return build


def stream(*events: Any) -> httpx.Response:
    body = "".join(
        f"event: {event.get('type', 'x')}\ndata: {json.dumps(event)}\n\n" for event in events
    )
    return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})


def completed(response: Any) -> dict:
    return {"type": "response.completed", "response": response}


def reply(content: Any = "hello", reasoning=(), chunks=None) -> httpx.Response:
    message = {
        "type": "message",
        "role": "assistant",
        "content": [{"type": "output_text", "text": content}],
    }
    pieces = chunks if chunks is not None else [content]
    return stream(
        {"type": "response.output_item.added", "item": {"type": "message"}},
        *[{"type": "response.output_text.delta", "delta": piece} for piece in pieces],
        completed({"status": "completed", "output": [*reasoning, message]}),
    )


@pytest.fixture
def run_complete(task_record):
    def run(settings: Settings, handler, messages=None) -> ModelReply:
        return complete_once(settings, task_record, handler, messages)

    return run


def complete_once(settings: Settings, task_record, handler, messages) -> ModelReply:
    async def go() -> ModelReply:
        model = Model(settings, task_record, transport=httpx.MockTransport(handler))
        try:
            return await model.complete(
                messages or [{"role": "user", "content": "hi"}], Purpose.TURN
            )
        finally:
            await model.aclose()

    return asyncio.run(go())


def test_posts_to_base_url_with_path_prefix_and_bearer_key(make_settings, run_complete):
    seen: list[httpx.Request] = []

    def handler(request):
        seen.append(request)
        return reply("ok")

    result = run_complete(make_settings(), handler)

    assert result == ModelReply("ok", ())
    assert str(seen[0].url) == "http://gateway.test/v1/responses"
    assert seen[0].headers["authorization"] == f"Bearer {KEY}"


def test_trailing_slash_in_base_url_does_not_double_the_slash(make_settings, run_complete):
    seen: list[httpx.Request] = []

    def handler(request):
        seen.append(request)
        return reply()

    run_complete(make_settings(openai_base_url="http://gateway.test/v1/"), handler)

    assert str(seen[0].url) == "http://gateway.test/v1/responses"


def test_two_aliases_send_their_own_model_and_params(make_settings, run_complete):
    bodies: list[dict] = []

    def handler(request):
        bodies.append(json.loads(request.content))
        return reply()

    run_complete(
        make_settings(openai_model="alias-a", openai_model_params={"temperature": 0.1}), handler
    )
    run_complete(
        make_settings(openai_model="alias-b", openai_model_params={"max_tokens": 7}), handler
    )

    assert [b["model"] for b in bodies] == ["alias-a", "alias-b"]
    assert bodies[0]["temperature"] == 0.1
    assert "max_tokens" not in bodies[0]
    assert bodies[1]["max_tokens"] == 7
    assert "temperature" not in bodies[1]


def test_nested_params_are_sent_unchanged(make_settings, run_complete):
    params = {
        "reasoning": {"effort": "high", "budget": [1, 2, {"k": None}]},
        "extra_body": {"a": {"b": {"c": True}}},
    }
    bodies: list[dict] = []

    def handler(request):
        bodies.append(json.loads(request.content))
        return reply()

    run_complete(make_settings(openai_model_params=params), handler)

    for name, value in params.items():
        assert bodies[0][name] == value


def test_request_body_has_the_responses_shape(make_settings, run_complete):
    items = [{"role": "user", "content": "hi"}]
    bodies: list[dict] = []

    def handler(request):
        bodies.append(json.loads(request.content))
        return reply()

    run_complete(make_settings(openai_model_params={"temperature": 0.1}), handler, items)

    assert bodies == [
        {
            "temperature": 0.1,
            "model": "alias-a",
            "input": items,
            "store": False,
            "include": ["reasoning.encrypted_content"],
            "text": {"format": {"type": "json_object"}},
            "stream": True,
        }
    ]


def test_reasoning_items_are_returned_exactly_as_the_api_sent_them(make_settings, run_complete):
    reasoning = [
        {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "opaque", "x": [1]}
    ]

    result = run_complete(make_settings(), lambda request: reply("ok", reasoning))

    assert result.text == "ok"
    assert result.reasoning == tuple(reasoning)


def test_reasoning_of_reply_one_precedes_reply_one_in_request_two(make_settings, task_record):
    bodies: list[dict] = []
    reasoning = [{"type": "reasoning", "id": "rs_1", "encrypted_content": "opaque-1"}]

    def handler(request):
        bodies.append(json.loads(request.content))
        return reply('{"kind": "continue"}', reasoning if len(bodies) == 1 else ())

    async def go():
        model = Model(make_settings(), task_record, transport=httpx.MockTransport(handler))
        conversation = Conversation("Plan.", {"title": "Reply"})
        conversation.add_user("start", None)
        try:
            first = await model.complete(
                conversation.messages("state a", b"\xff\xd8a"), Purpose.TURN
            )
            conversation.add_reply(first)
            await model.complete(conversation.messages("state b", b"\xff\xd8b"), Purpose.TURN)
        finally:
            await model.aclose()

    asyncio.run(go())

    second = bodies[1]["input"]
    kinds = [item.get("type", item.get("role")) for item in second]
    assert kinds == ["system", "user", "reasoning", "assistant", "user"]
    assert second[2] == reasoning[0]
    assert second[3]["content"] == '{"kind": "continue"}'
    [image] = [part for part in second[-1]["content"] if part["type"] == "input_image"]
    assert image["image_url"].startswith("data:image/jpeg;base64,")
    assert "image_url" not in json.dumps(second[:-1])


def test_every_request_asks_for_one_json_object(make_settings, run_complete):
    bodies: list[dict] = []

    def handler(request):
        bodies.append(json.loads(request.content))
        return reply()

    run_complete(make_settings(), handler, [{"role": "user", "content": "hi"}])

    assert bodies[0]["text"] == {"format": {"type": "json_object"}}
    assert "response_format" not in bodies[0]


def test_cancellation_during_a_delayed_reply_cancels_the_call(make_settings, task_record):
    finished: list[str] = []

    async def handler(request):
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            finished.append("cancelled")
            raise
        return reply()

    async def go():
        model = Model(make_settings(), task_record, transport=httpx.MockTransport(handler))
        call = asyncio.create_task(
            model.complete([{"role": "user", "content": "hi"}], Purpose.TURN)
        )
        await asyncio.sleep(0.05)
        call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await call
        await model.aclose()

    asyncio.run(go())

    assert finished == ["cancelled"]


GOOD_MESSAGE = {"type": "message", "content": [{"type": "output_text", "text": "x"}]}


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"output": []},
        {"output": "nope"},
        {"output": [{}]},
        {"output": [GOOD_MESSAGE, GOOD_MESSAGE]},
        {"output": [{"type": "message"}]},
        {"output": [{"type": "message", "content": []}]},
        {"output": [{"type": "message", "content": [{"type": "refusal", "refusal": "no"}]}]},
        {"output": [{"type": "message", "content": [{"type": "output_text", "text": None}]}]},
        {"status": "incomplete", "output": [GOOD_MESSAGE]},
        {"status": "failed", "output": [GOOD_MESSAGE]},
        ["not", "an", "object"],
    ],
)
def test_invalid_reply_raises_model_error(make_settings, payload, run_complete):
    def handler(request):
        return stream(completed(payload))

    with pytest.raises(ModelError):
        run_complete(make_settings(), handler)


@pytest.mark.parametrize(
    "body",
    ["<html>", "data: <html>\n\n", 'data: ["x"]\n\n', ""],
)
def test_a_stream_without_a_readable_completed_event_raises_model_error(
    make_settings, run_complete, body
):
    def handler(request):
        return httpx.Response(200, text=body)

    with pytest.raises(ModelError):
        run_complete(make_settings(), handler)


@pytest.mark.parametrize("kind", ["response.incomplete", "response.failed", "error"])
def test_a_failed_stream_end_raises_model_error_without_the_key(make_settings, run_complete, kind):
    def handler(request):
        return stream({"type": kind, "message": f"broke with {KEY}"})

    with pytest.raises(ModelError) as raised:
        run_complete(make_settings(), handler)

    assert kind in str(raised.value)
    assert KEY not in str(raised.value)


def test_on_text_hears_the_text_so_far_after_each_delta(make_settings, task_record):
    heard: list[str] = []

    async def on_text(text):
        heard.append(text)

    async def go():
        model = Model(
            make_settings(),
            task_record,
            transport=httpx.MockTransport(
                lambda request: reply('{"a": 1}', chunks=['{"a"', ": 1}"])
            ),
        )
        try:
            return await model.complete([{"role": "user", "content": "hi"}], Purpose.TURN, on_text)
        finally:
            await model.aclose()

    result = asyncio.run(go())

    assert heard == ['{"a"', '{"a": 1}']
    assert result.text == '{"a": 1}'


def test_every_request_streams(make_settings, run_complete):
    bodies: list[dict] = []

    def handler(request):
        bodies.append(json.loads(request.content))
        return reply()

    run_complete(make_settings(), handler)

    assert bodies[0]["stream"] is True


def test_provider_error_shows_status_and_body_but_not_the_key(make_settings, run_complete):
    def handler(request):
        return httpx.Response(401, text=f"bad key {KEY}")

    with pytest.raises(ModelError) as raised:
        run_complete(make_settings(), handler)

    assert "401" in str(raised.value)
    assert "bad key" in str(raised.value)
    assert KEY not in str(raised.value)


def test_transport_failure_raises_model_error_without_the_key(make_settings, run_complete):
    def handler(request):
        raise httpx.ConnectError(f"cannot connect with {KEY}", request=request)

    with pytest.raises(ModelError) as raised:
        run_complete(make_settings(), handler)

    assert KEY not in str(raised.value)
    assert raised.value.__cause__ is None


def test_redirect_is_not_followed_so_the_key_stays_on_the_configured_host(
    make_settings, run_complete
):
    hosts: list[str] = []

    def handler(request):
        hosts.append(request.url.host)
        return httpx.Response(302, headers={"location": "http://other.test/steal"})

    with pytest.raises(ModelError):
        run_complete(make_settings(), handler)

    assert hosts == ["gateway.test"]


def test_the_reserved_params_are_exactly_the_keys_the_request_sets(make_settings, run_complete):
    bodies: list[dict] = []

    def handler(request):
        bodies.append(json.loads(request.content))
        return reply("ok")

    run_complete(make_settings(), handler)

    assert set(RESERVED_MODEL_PARAMS) == set(bodies[0])


def test_a_call_records_its_input_with_image_files_and_its_whole_reply(make_settings, task_record):
    jpeg = b"\xff\xd8frame"
    conversation = Conversation("Plan.", {"title": "Reply"})
    conversation.add_user("start", None)
    reasoning = [{"type": "reasoning", "id": "rs_1", "encrypted_content": "opaque"}]

    complete_once(
        make_settings(),
        task_record,
        lambda request: reply("ok", reasoning),
        conversation.messages("state", jpeg),
    )
    with pytest.raises(ModelError):
        complete_once(
            make_settings(), task_record, lambda request: httpx.Response(500, text="down"), None
        )

    folder = task_record.session.folder
    lines = (folder / "events.jsonl").read_text()
    events = [json.loads(line) for line in lines.splitlines()]
    assert [e["kind"] for e in events] == [
        "model_request",
        "model_reply",
        "model_request",
        "model_error",
    ]
    assert "data:image" not in lines
    [image] = [p for p in events[0]["input"][-1]["content"] if p["type"] == "input_image"]
    assert (folder / image["image_file"]).read_bytes() == jpeg
    assert events[1]["text"] == "ok"
    assert events[1]["response"]["output"][0] == reasoning[0]
    assert "500" in events[3]["error"]
    assert KEY not in lines


def test_input_tokens_come_from_the_provider(make_settings, run_complete):
    message = {"type": "message", "content": [{"type": "output_text", "text": "hello"}]}
    response = {"status": "completed", "output": [message], "usage": {"input_tokens": 1234}}

    def handler(request):
        return stream(completed(response))

    assert run_complete(make_settings(), handler).input_tokens == 1234


@pytest.mark.parametrize(
    "response", ['{"summary":"Keep the title blue"}', '{"summary":""}', '{"kind":"submit"}']
)
def test_summary_request_is_separate_from_action_requests(make_settings, task_record, response):
    history = [{"role": "user", "content": "Use blue"}]

    def handler(request):
        items = json.loads(request.content)["input"]
        assert json.loads(items[-1]["content"]) == history
        assert "summary" in items[0]["content"]
        return reply(response)

    async def run():
        model = Model(make_settings(), task_record, transport=httpx.MockTransport(handler))
        try:
            return await model.summarize(history)
        finally:
            await model.aclose()

    if "blue" in response:
        assert asyncio.run(run()) == "Keep the title blue"
    else:
        with pytest.raises(ModelError, match="summary"):
            asyncio.run(run())


def read_verdict_once(make_settings, task_record, response):
    sent = []

    def handler(request):
        sent.append(json.loads(request.content)["input"])
        return reply(response)

    async def run():
        model = Model(make_settings(), task_record, transport=httpx.MockTransport(handler))
        try:
            return await model.read_verdict("Send it?", "Sure, then close it.")
        finally:
            await model.aclose()

    return asyncio.run(run()), sent


def test_a_verdict_reading_sends_only_the_question_and_the_answer(make_settings, task_record):
    reading, sent = read_verdict_once(
        make_settings, task_record, '{"verdict":"approve","rest":" then close it "}'
    )

    assert reading == VerdictReading(Verdict.APPROVE, "then close it")
    assert len(sent[0]) == 2
    assert json.loads(sent[0][1]["content"]) == {
        "question": "Send it?",
        "answer": "Sure, then close it.",
    }


@pytest.mark.parametrize(
    "response",
    [
        '{"verdict":"maybe","rest":""}',
        '{"verdict":"approve"}',
        '{"verdict":"approve","rest":1}',
        "yes",
    ],
)
def test_an_invalid_verdict_reading_fails_loudly(make_settings, task_record, response):
    with pytest.raises(ModelError, match="approval reading"):
        read_verdict_once(make_settings, task_record, response)


class Waits:
    def __init__(self):
        self.seconds: list[float] = []

    async def __call__(self, seconds: float) -> None:
        self.seconds.append(seconds)


def complete_with_retries(
    make_settings, task_record, handler, *, retries=2, on_text=None, jitter=lambda: 0.0
):
    waits = Waits()

    async def go() -> ModelReply:
        model = Model(
            make_settings(model_retries=retries),
            task_record,
            transport=httpx.MockTransport(handler),
            sleep=waits,
            jitter=jitter,
        )
        try:
            return await model.complete([{"role": "user", "content": "hi"}], Purpose.TURN, on_text)
        finally:
            await model.aclose()

    return go, waits


def scripted(*steps):
    queue = list(steps)
    seen: list[httpx.Request] = []

    def handler(request):
        seen.append(request)
        step = queue.pop(0)
        if isinstance(step, Exception):
            raise step
        return step

    return handler, seen


def test_the_client_has_a_short_connect_wait_and_a_read_gap(make_settings, task_record):
    model = Model(make_settings(), task_record)

    assert model._client.timeout == httpx.Timeout(connect=5.0, read=120.0, write=120.0, pool=5.0)


def test_a_429_with_retry_after_waits_that_long_then_succeeds(make_settings, task_record):
    handler, seen = scripted(
        httpx.Response(429, text="slow down", headers={"retry-after": "3"}), reply("ok")
    )
    go, waits = complete_with_retries(make_settings, task_record, handler)

    result = asyncio.run(go())

    assert result.text == "ok"
    assert len(seen) == 2
    assert waits.seconds == [3.0]


def test_a_retry_after_http_date_in_the_future_is_honored(make_settings, task_record):
    date = format_datetime(datetime.now(UTC) + timedelta(seconds=30), usegmt=True)
    handler, _ = scripted(httpx.Response(429, headers={"retry-after": date}), reply("ok"))
    go, waits = complete_with_retries(make_settings, task_record, handler)

    asyncio.run(go())

    assert 25 < waits.seconds[0] <= 30


@pytest.mark.parametrize(
    "value",
    [
        "soon",
        "-4",
        "0",
        "nan",
        "inf",
        format_datetime(datetime(2001, 1, 1, tzinfo=UTC), usegmt=True),
    ],
)
def test_a_bad_or_past_retry_after_falls_back_to_the_backoff(make_settings, task_record, value):
    handler, _ = scripted(httpx.Response(429, headers={"retry-after": value}), reply("ok"))
    go, waits = complete_with_retries(make_settings, task_record, handler)

    asyncio.run(go())

    assert waits.seconds == [0.5]


def test_a_missing_retry_after_uses_the_backoff(make_settings, task_record):
    handler, _ = scripted(httpx.Response(429), reply("ok"))
    go, waits = complete_with_retries(make_settings, task_record, handler)

    asyncio.run(go())

    assert waits.seconds == [0.5]


def test_two_server_errors_then_success_double_the_backoff(make_settings, task_record):
    handler, seen = scripted(httpx.Response(500), httpx.Response(503), reply("ok"))
    go, waits = complete_with_retries(make_settings, task_record, handler)

    result = asyncio.run(go())

    assert result.text == "ok"
    assert len(seen) == 3
    assert waits.seconds == [0.5, 1.0]


def test_the_backoff_stops_doubling_at_eight_seconds(make_settings, task_record):
    handler, _ = scripted(*[httpx.Response(500)] * 6, reply("ok"))
    go, waits = complete_with_retries(make_settings, task_record, handler, retries=6)

    asyncio.run(go())

    assert waits.seconds == [0.5, 1.0, 2.0, 4.0, 8.0, 8.0]


def test_jitter_cuts_each_backoff_by_up_to_a_quarter(make_settings, task_record):
    handler, _ = scripted(httpx.Response(500), reply("ok"))
    go, waits = complete_with_retries(make_settings, task_record, handler, jitter=lambda: 1.0)

    asyncio.run(go())

    assert waits.seconds == [0.375]


def test_three_server_errors_fail_with_the_redacted_error(make_settings, task_record):
    handler, seen = scripted(*[httpx.Response(500, text=f"boom {KEY}")] * 3)
    go, waits = complete_with_retries(make_settings, task_record, handler)

    with pytest.raises(ModelError) as raised:
        asyncio.run(go())

    assert not isinstance(raised.value, ReplyCut)
    assert "500" in str(raised.value)
    assert "boom" in str(raised.value)
    assert KEY not in str(raised.value)
    assert len(seen) == 3
    assert len(waits.seconds) == 2


@pytest.mark.parametrize("status", [400, 401, 403, 404, 422])
def test_other_client_errors_are_never_retried(make_settings, task_record, status):
    handler, seen = scripted(httpx.Response(status, text="no"), reply("ok"))
    go, waits = complete_with_retries(make_settings, task_record, handler)

    with pytest.raises(ModelError, match=str(status)):
        asyncio.run(go())

    assert len(seen) == 1
    assert waits.seconds == []


@pytest.mark.parametrize("status", [408, 409])
def test_a_request_timeout_and_a_conflict_are_retried(make_settings, task_record, status):
    handler, seen = scripted(httpx.Response(status), reply("ok"))
    go, _ = complete_with_retries(make_settings, task_record, handler)

    asyncio.run(go())

    assert len(seen) == 2


def test_a_connection_error_and_a_read_timeout_are_retried(make_settings, task_record):
    def request():
        return httpx.Request("POST", "http://gateway.test/v1/responses")

    handler, seen = scripted(
        httpx.ConnectError("refused", request=request()),
        httpx.ReadTimeout("silent", request=request()),
        reply("ok"),
    )
    go, _ = complete_with_retries(make_settings, task_record, handler)

    result = asyncio.run(go())

    assert result.text == "ok"
    assert len(seen) == 3


def test_a_stream_that_ends_without_its_completed_event_is_retried(make_settings, task_record):
    cut = stream({"type": "response.output_text.delta", "delta": "{"})
    handler, seen = scripted(cut, reply("ok"))
    go, _ = complete_with_retries(make_settings, task_record, handler)

    result = asyncio.run(go())

    assert result.text == "ok"
    assert len(seen) == 2


def test_an_incomplete_response_is_never_retried(make_settings, task_record):
    incomplete = stream({"type": "response.incomplete", "response": {"status": "incomplete"}})
    handler, seen = scripted(incomplete, reply("ok"))
    go, waits = complete_with_retries(make_settings, task_record, handler)

    with pytest.raises(ModelError, match="response.incomplete"):
        asyncio.run(go())

    assert len(seen) == 1
    assert waits.seconds == []


def test_zero_retries_fail_at_once(make_settings, task_record):
    handler, seen = scripted(httpx.Response(500), reply("ok"))
    go, waits = complete_with_retries(make_settings, task_record, handler, retries=0)

    with pytest.raises(ModelError, match="500"):
        asyncio.run(go())

    assert len(seen) == 1
    assert waits.seconds == []


def test_a_drop_after_text_reached_on_text_raises_reply_cut_and_is_not_retried(
    make_settings, task_record
):
    heard: list[str] = []

    async def on_text(text):
        heard.append(text)

    cut = stream(
        {"type": "response.output_item.added", "item": {"type": "message"}},
        {"type": "response.output_text.delta", "delta": '{"kind":'},
    )
    handler, seen = scripted(cut, reply("ok"))
    go, waits = complete_with_retries(make_settings, task_record, handler, on_text=on_text)

    with pytest.raises(ReplyCut):
        asyncio.run(go())

    assert heard == ['{"kind":']
    assert len(seen) == 1
    assert waits.seconds == []


def test_a_transport_drop_mid_stream_after_text_raises_reply_cut(make_settings, task_record):
    class Dropping(httpx.AsyncByteStream):
        async def __aiter__(self):
            event = {"type": "response.output_text.delta", "delta": "{"}
            yield f"data: {json.dumps(event)}\n\n".encode()
            raise httpx.ReadError(f"lost {KEY}")

    heard: list[str] = []

    async def on_text(text):
        heard.append(text)

    handler, seen = scripted(httpx.Response(200, stream=Dropping()), reply("ok"))
    go, _ = complete_with_retries(make_settings, task_record, handler, on_text=on_text)

    with pytest.raises(ReplyCut) as raised:
        asyncio.run(go())

    assert heard == ["{"]
    assert KEY not in str(raised.value)
    assert len(seen) == 1


def test_a_failure_before_any_text_retries_even_with_on_text(make_settings, task_record):
    async def on_text(text):
        raise AssertionError("no text was expected")

    handler, seen = scripted(httpx.Response(502), reply("ok", chunks=[]))
    go, _ = complete_with_retries(make_settings, task_record, handler, on_text=on_text)

    result = asyncio.run(go())

    assert result.text == "ok"
    assert len(seen) == 2


def test_a_request_without_on_text_retries_whole_even_after_partial_text(
    make_settings, task_record
):
    cut = stream({"type": "response.output_text.delta", "delta": "{"})
    handler, seen = scripted(cut, reply("ok"))
    go, _ = complete_with_retries(make_settings, task_record, handler)

    assert asyncio.run(go()).text == "ok"
    assert len(seen) == 2


def test_each_retry_is_logged_with_its_reason_and_wait(make_settings, task_record, caplog):
    handler, _ = scripted(httpx.Response(503, text="busy"), reply("ok"))
    go, _ = complete_with_retries(make_settings, task_record, handler)

    with caplog.at_level("WARNING", logger="open_skydive.agent.model"):
        asyncio.run(go())

    assert "HTTP 503" in caplog.text
    assert "busy" in caplog.text
    assert "retry 1 of 2 in 0.50 s" in caplog.text


def test_usage_is_read_from_the_response_and_recorded(make_settings, task_record):
    response = {
        "status": "completed",
        "output": [
            {
                "type": "message",
                "content": [{"type": "output_text", "text": "hi"}],
            }
        ],
        "usage": {
            "input_tokens": 120,
            "input_tokens_details": {"cached_tokens": 80},
            "output_tokens": 30,
            "output_tokens_details": {"reasoning_tokens": 12},
        },
    }
    handler, _ = scripted(stream(completed(response)), stream(completed(response)))
    go, _ = complete_with_retries(make_settings, task_record, handler)

    async def twice():
        await go()
        return await go()

    result = asyncio.run(twice())

    assert (result.input_tokens, result.cached_tokens) == (120, 80)
    assert (result.output_tokens, result.reasoning_tokens) == (30, 12)
    events = [
        json.loads(line)
        for line in (task_record.session.folder / "events.jsonl").read_text().splitlines()
    ]
    reply_event = next(e for e in events if e["kind"] == "model_reply")
    assert reply_event["usage"] == {
        "input_tokens": 120,
        "cached_tokens": 80,
        "output_tokens": 30,
        "reasoning_tokens": 12,
    }
    summary = json.loads((task_record.session.folder / "session.json").read_text())
    assert summary["usage"]["turn"]["requests"] == 2
    assert summary["usage"]["turn"]["input_tokens"] == 240
    assert summary["usage"]["turn"]["reasoning_tokens"] == 24


def test_usage_the_provider_does_not_report_stays_unknown(make_settings, run_complete):
    result = run_complete(make_settings(), lambda request: reply("ok"))

    assert result.cached_tokens is None
    assert result.output_tokens is None
    assert result.reasoning_tokens is None
