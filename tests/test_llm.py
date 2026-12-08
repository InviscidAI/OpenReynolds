"""Bring-your-own-model: the two API families behind one contract."""

from __future__ import annotations

from types import SimpleNamespace

import anthropic
import httpx2 as httpx
import openai
import pytest

from openreynolds import llm
from openreynolds.llm.anthropic_api import AnthropicProvider
from openreynolds.llm.base import (BadRequest, Listener, ProviderError, TextBlock, ToolUseBlock, Turn,
                                   neutral_blocks, split_result)
from openreynolds.llm.openai_api import OpenAIProvider
from openreynolds.llm.responses_api import ResponsesProvider
from openreynolds.llm.base import stream_with_retries, transient

from conftest import FakeMessages, message, text_block, tool_block

# The request a fake API error carries: openai reads its headers when the error is built.
_REQUEST = httpx.Request("POST", "https://api.example/v1")

# -- the neutral turn ------------------------------------------------------------


def test_a_turn_reads_its_own_blocks_whatever_shape_they_are():
    turn = Turn(
        content=[text_block("hi "), tool_block("bash", {"cmd": "ls"}, "tu_9"), TextBlock("there")],
        stop_reason="tool_use",
    )
    assert turn.text == "hi there"
    assert [(c.id, c.name, c.input) for c in turn.tool_calls] == [("tu_9", "bash", {"cmd": "ls"})]
    assert turn.as_message()["role"] == "assistant"


def test_neutral_blocks_drop_thinking():
    blocks = neutral_blocks(
        [SimpleNamespace(type="thinking", thinking="hmm"), text_block("a"), tool_block("bash", {}, "t")]
    )
    assert [type(b).__name__ for b in blocks] == ["TextBlock", "ToolUseBlock"]


def test_split_result_separates_text_and_images():
    text, images = split_result(
        [{"type": "text", "text": "a.png 1x1"}, {"type": "image", "source": {"data": "AA=="}}]
    )
    assert text == "a.png 1x1"
    assert len(images) == 1
    assert split_result("plain") == ("plain", [])


# -- presets and the factory --------------------------------------------------------


def test_every_preset_names_a_known_family():
    for preset in llm.PRESETS.values():
        assert preset.family in llm.FAMILIES
        assert preset.model and preset.desk_model and preset.context_window > 0


def test_family_of_accepts_presets_and_families_and_nothing_else():
    assert llm.family_of("zai") == "anthropic"
    assert llm.family_of("openrouter") == "openai"
    assert llm.family_of("openai") == "openai"
    assert llm.family_of("") == "anthropic"
    with pytest.raises(ValueError):
        llm.family_of("gemini-magic")


def cfg(**overrides):
    base = dict(provider="anthropic", llm_api_key="k", llm_base_url=None, llm_timeout_s=30.0)
    base.update(overrides)
    return SimpleNamespace(**base)


def test_make_provider_picks_the_family_and_the_preset_endpoint():
    a = llm.make_provider(cfg())
    assert isinstance(a, AnthropicProvider)

    z = llm.make_provider(cfg(provider="zai"))
    assert isinstance(z, AnthropicProvider)
    assert "z.ai" in str(z.client.base_url)

    o = llm.make_provider(cfg(provider="ollama"))
    assert isinstance(o, OpenAIProvider)
    assert "11434" in str(o.client.base_url)

    explicit = llm.make_provider(cfg(provider="openai", llm_base_url="https://gateway.example/v1"))
    assert "gateway.example" in str(explicit.client.base_url)


def test_a_socks_proxy_does_not_stop_the_model_client_from_starting(monkeypatch):
    """A machine whose `ALL_PROXY` was a SOCKS URL could not even construct the
    client: httpx2 honored the proxy, but the installed package had no SOCKS transport.
    No request is made here; starting the provider is the behaviour that regressed."""
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY",
                 "http_proxy", "https_proxy", "no_proxy", "all_proxy"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ALL_PROXY", "socks5h://127.0.0.1:9")

    provider = llm.make_provider(cfg())

    assert isinstance(provider, AnthropicProvider)
    provider.client.close()


# -- the Messages API ---------------------------------------------------------------


def anthropic_provider(responses, **kw):
    provider = AnthropicProvider("k")
    provider.client = SimpleNamespace(messages=FakeMessages(responses, **kw))
    return provider


def thread():
    return [
        {"role": "user", "content": "mesh it"},
        {
            "role": "assistant",
            "provider": "anthropic",
            "content": [tool_block("bash", {"cmd": "blockMesh"}, "tu_1")],
        },
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "tu_1", "content": "done"}],
        },
    ]


def test_anthropic_sends_its_own_blocks_back_untouched():
    provider = anthropic_provider([message([text_block("ok")])])
    messages = thread()
    turn = provider.stream(
        model="m", system="sys", messages=messages, tools=[], effort="high",
        max_tokens=10, listener=Listener(),
    )
    sent = provider.client.messages.calls[0]
    assert sent["messages"][1]["content"] is messages[1]["content"]
    assert sent["thinking"]["type"] == "adaptive"
    assert sent["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert turn.provider == "anthropic" and turn.text == "ok"
    assert turn.context_tokens == 110


def test_anthropic_rebuilds_another_providers_turn_from_neutral_blocks():
    provider = anthropic_provider([message([text_block("ok")])])
    messages = thread()
    messages[1]["provider"] = "openai"
    messages[1]["content"] = [TextBlock("running"), ToolUseBlock("call_1", "bash", {"cmd": "ls"})]
    provider.stream(
        model="m", system="s", messages=messages, tools=[], effort="high",
        max_tokens=10, listener=Listener(),
    )
    sent = provider.client.messages.calls[0]["messages"][1]["content"]
    assert sent == [
        {"type": "text", "text": "running"},
        {"type": "tool_use", "id": "call_1", "name": "bash", "input": {"cmd": "ls"}},
    ]


def test_anthropic_goes_lean_when_a_compatible_endpoint_refuses_the_extras():
    class Picky(FakeMessages):
        def stream(self, **kwargs):
            if "thinking" in kwargs:
                self.calls.append(kwargs)
                raise anthropic.BadRequestError(
                    "unknown parameter: thinking",
                    response=httpx.Response(400, request=_REQUEST),
                    body=None,
                )
            return super().stream(**kwargs)

    provider = AnthropicProvider("k", "https://vendor.example/anthropic")
    provider.client = SimpleNamespace(messages=Picky([message([text_block("fine")])]))
    turn = provider.stream(
        model="m", system="s", messages=[{"role": "user", "content": "hi"}], tools=[],
        effort="high", max_tokens=10, listener=Listener(),
    )
    assert turn.text == "fine"
    assert provider.lean is True
    second = provider.client.messages.calls[-1]
    assert "thinking" not in second and "cache_control" not in second["system"][0]


def test_only_the_main_conversation_asks_claude_for_the_one_hour_cache():
    """The main loop waits on solves for up to 30 minutes, so its cache is asked to last
    an hour. A desk or reviewer answers in quick succession, so its writes stay at the
    five-minute cache's price."""
    from openreynolds.llm.anthropic_api import LONG_CACHE_TTL

    cfg = SimpleNamespace(provider="anthropic", model="claude-opus-5-5", llm_api_key="k",
                          llm_base_url="", fallback_models=())
    main = llm.make_provider(cfg, long_cache=True)
    desk = llm.make_provider(cfg)
    assert main.cache_ttl == LONG_CACHE_TTL == "1h"
    assert desk.cache_ttl is None

    for provider, marker in ((main, {"type": "ephemeral", "ttl": "1h"}), (desk, {"type": "ephemeral"})):
        provider.client = SimpleNamespace(messages=FakeMessages([message([text_block("ok")])]))
        provider.stream(model="m", system="s", messages=[{"role": "user", "content": "hi"}],
                        tools=[], effort="high", max_tokens=10, listener=Listener())
        sent = provider.client.messages.calls[0]
        assert sent["system"][0]["cache_control"] == marker
        assert sent["cache_control"] == marker


def test_an_endpoint_that_refuses_the_ttl_keeps_its_cache_and_thinking():
    """A refusal that names `ttl` (Anthropic words it `system.0.cache_control.ttl`, which
    also says "system") drops the TTL alone: not the system role, not thinking."""
    class NoTtl(FakeMessages):
        def stream(self, **kwargs):
            if "ttl" in kwargs["system"][0].get("cache_control", {}):
                self.calls.append(kwargs)
                raise anthropic.BadRequestError(
                    "system.0.cache_control.ttl: Extra inputs are not permitted",
                    response=httpx.Response(400, request=_REQUEST),
                    body=None,
                )
            return super().stream(**kwargs)

    provider = AnthropicProvider("k", "https://vendor.example/anthropic")
    provider.cache_ttl = "1h"
    provider.client = SimpleNamespace(messages=NoTtl([message([text_block("fine")])]))
    turn = provider.stream(
        model="m", system="s", messages=[{"role": "user", "content": "hi"}], tools=[],
        effort="high", max_tokens=10, listener=Listener(),
    )
    assert turn.text == "fine"
    assert provider.cache_ttl is None and provider.lean is False
    second = provider.client.messages.calls[-1]
    assert second["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert second["thinking"]["type"] == "adaptive"


def test_one_hour_cache_writes_are_their_own_class_and_priced_at_twice_input():
    from openreynolds.llm.anthropic_api import _token_classes
    from openreynolds.llm.presets import priced, prices

    usage = SimpleNamespace(input_tokens=11, output_tokens=4, cache_read_input_tokens=0,
                            cache_creation_input_tokens=5000,
                            cache_creation=SimpleNamespace(ephemeral_5m_input_tokens=1000,
                                                           ephemeral_1h_input_tokens=4000))
    classes = _token_classes(usage)
    assert classes["cache_write"] == 1000 and classes["cache_write_1h"] == 4000
    assert "cache_write_1h" not in _token_classes(SimpleNamespace(
        input_tokens=1, output_tokens=1, cache_read_input_tokens=0, cache_creation_input_tokens=7))
    for model in ("claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-4-5"):
        rates = prices(model)
        assert rates["cache_write_1h"] == pytest.approx(2 * rates["input"])
        assert rates["cache_write"] == pytest.approx(1.25 * rates["input"])
    assert priced(classes, "claude-sonnet-5-5") == pytest.approx(
        (11 * 2.00 + 4 * 10.00 + 1000 * 2.50 + 4000 * 4.00) / 1e6)


def test_anthropic_reports_the_system_role_refusal_for_the_loop_to_fold():
    provider = anthropic_provider([message([text_block("x")])], fail_on_system=True)
    with pytest.raises(llm.BadRequest) as caught:
        provider.stream(
            model="m", system="s",
            messages=[{"role": "user", "content": "a"}, {"role": "system", "content": "fact"}],
            tools=[], effort="high", max_tokens=10, listener=Listener(),
        )
    assert "system" in str(caught.value)
    assert provider.lean is False


# -- a safety refusal falls back to the next model ------------------------------------


def refusal(model, category="frontier_llm", explanation="This request was blocked"):
    turn = message([], stop_reason="refusal")
    turn.model = model
    turn.stop_details = SimpleNamespace(type="refusal", category=category, explanation=explanation)
    return turn


def served(model, text="the mesh has 94,321 cells"):
    turn = message([text_block(text)])
    turn.model = model
    return turn


def ask(provider, model="claude-opus-5"):
    return provider.stream(
        model=model, system="s", messages=[{"role": "user", "content": "mesh it"}], tools=[],
        effort="high", max_tokens=10, listener=Listener(),
    )


def test_a_refusal_is_retried_on_the_fallback_and_the_turn_says_who_answered():
    """Anthropic's safety classifier answers 200 with `stop_reason: "refusal"`, and its
    remedy is the same request on another Claude model. Live, 2026-10-01: a CFD study
    was declined under the "reverse engineering or duplicating model outputs" rule
    and the session stopped dead."""
    provider = anthropic_provider([refusal("claude-opus-5"), served("claude-sonnet-5")])
    provider.fallbacks = ("claude-sonnet-5", "claude-opus-5")

    turn = ask(provider)

    assert turn.stop_reason == "end_turn" and turn.text == "the mesh has 94,321 cells"
    assert turn.model == "claude-sonnet-5"
    assert turn.declined == [("claude-opus-5", "frontier_llm: This request was blocked")]
    asked = [c["model"] for c in provider.client.messages.calls]
    assert asked == ["claude-opus-5", "claude-sonnet-5"]
    assert "claude-opus-5 (frontier_llm: This request was blocked) declined" in llm.refusal_line(turn)
    assert "claude-sonnet-5 answered" in llm.refusal_line(turn)


def test_the_model_that_answered_is_pinned_for_the_rest_of_the_provider():
    """A refusal before any output is billed in some categories, and a desk running
    its own thirty-step loop on the model that just declined would pay for thirty of
    them. The vendor's advice is to stay on the model that accepted."""
    provider = anthropic_provider(
        [refusal("claude-opus-5"), served("claude-sonnet-5"), served("claude-sonnet-5", "and still is")]
    )
    provider.fallbacks = ("claude-sonnet-5",)

    ask(provider)
    again = ask(provider)

    assert again.model == "claude-sonnet-5" and again.declined == []
    asked = [c["model"] for c in provider.client.messages.calls]
    assert asked == ["claude-opus-5", "claude-sonnet-5", "claude-sonnet-5"]
    assert provider.pinned == {"claude-opus-5": "claude-sonnet-5"}


def test_when_every_model_declines_the_last_refusal_comes_back_naming_the_others():
    provider = anthropic_provider(
        [refusal("claude-opus-5"), refusal("claude-sonnet-5", "general_harms", "declined")]
    )
    provider.fallbacks = ("claude-sonnet-5",)

    turn = ask(provider)

    assert turn.stop_reason == "refusal" and turn.model == "claude-sonnet-5"
    assert turn.declined == [("claude-opus-5", "frontier_llm: This request was blocked")]
    assert provider.pinned == {}
    line = llm.refusal_line(turn)
    assert line.startswith("Every model declined")
    assert "claude-opus-5" in line and "claude-sonnet-5 (general_harms: declined)" in line


def test_without_a_chain_a_refusal_is_final_and_reads_as_it_always_did():
    provider = anthropic_provider([refusal("claude-opus-5")])
    assert provider.fallbacks == ()

    turn = ask(provider)

    assert turn.stop_reason == "refusal" and turn.declined == []
    assert len(provider.client.messages.calls) == 1
    assert llm.refusal_line(turn) == (
        "The model declined this request: frontier_llm: This request was blocked"
    )


def test_the_requested_model_is_never_its_own_fallback():
    provider = anthropic_provider([refusal("claude-opus-5")])
    provider.fallbacks = ("claude-opus-5",)
    assert provider.chain("claude-opus-5") == ["claude-opus-5"]
    ask(provider)
    assert len(provider.client.messages.calls) == 1


def test_complete_falls_back_too():
    """The front desk's one-shot call is a request path as well."""
    class Creating:
        def __init__(self, answers):
            self.answers = list(answers)
            self.calls = []

        def create(self, **kwargs):
            self.calls.append(kwargs)
            return self.answers.pop(0)

    provider = AnthropicProvider("k")
    provider.client = SimpleNamespace(messages=Creating([refusal("claude-haiku-4-5"), served("claude-sonnet-5", " fine ")]))
    provider.fallbacks = ("claude-sonnet-5",)

    assert provider.complete(model="claude-haiku-4-5", system="s", prompt="p", max_tokens=5) == "fine"
    assert [c["model"] for c in provider.client.messages.calls] == ["claude-haiku-4-5", "claude-sonnet-5"]


def test_make_provider_hands_every_adapter_the_chain_for_its_configuration():
    reynolds = llm.make_provider(cfg(provider="reynolds", llm_api_key="", foamd_url="https://api.example", foamd_api_key="k"))
    assert reynolds.fallbacks == ("gpt-6.1-sol", "gpt-6-astra")
    assert reynolds.chain("gpt-6-astra") == ["gpt-6-astra", "gpt-6.1-sol"]
    assert reynolds.chain("gpt-6.1-sol") == ["gpt-6.1-sol", "gpt-6-astra"]
    assert "gpt-6-luna" not in reynolds.fallbacks

    # The desk model is not a fallback for a study: its window would not hold the thread.
    assert llm.make_provider(cfg()).fallbacks == ("claude-opus-5", "claude-sonnet-5")
    assert "claude-haiku-4-5" not in llm.make_provider(cfg()).fallbacks

    # A vendor we know one model id for gets no guessed second one.
    assert llm.make_provider(cfg(provider="zai")).fallbacks == ()
    assert llm.make_provider(cfg(provider="openai")).fallbacks == ()

    # The configuration overrides the preset, and can switch the chain off.
    named = llm.make_provider(cfg(fallback_models=" claude-sonnet-5 ,claude-haiku-4-5"))
    assert named.fallbacks == ("claude-sonnet-5", "claude-haiku-4-5")
    assert llm.make_provider(cfg(fallback_models="off")).fallbacks == ()
    assert llm.make_provider(cfg(fallback_models="0")).fallbacks == ()


def _reynolds(**kw):
    return cfg(provider="reynolds", llm_api_key="sk-ant-left-over",
               llm_base_url="https://elsewhere.example", foamd_url="https://api.example/",
               foamd_api_key="of_live_k", **kw)


@pytest.mark.parametrize("model, adapter, route", [
    ("gpt-6.1-sol", ResponsesProvider, "https://api.example/v1/llm/v1"),
    ("gpt-6-astra", ResponsesProvider, "https://api.example/v1/llm/v1"),
    ("gpt-6-luna", ResponsesProvider, "https://api.example/v1/llm/v1"),
    ("claude-sonnet-5-5", AnthropicProvider, "https://api.example/v1/llm"),
    ("claude-opus-5-5", AnthropicProvider, "https://api.example/v1/llm"),
    ("claude-haiku-4-5", AnthropicProvider, "https://api.example/v1/llm"),
])
def test_reynolds_picks_the_api_by_the_model_not_the_preset(model, adapter, route):
    """The service routes Claude over the Messages API at `/v1/llm` (the Anthropic
    client appends `/v1/messages`) and GPT over the Responses API at `/v1/llm/v1`,
    both on the service key and never on a model key left in the config."""
    for p in (llm.make_provider(_reynolds(model=model)),
              llm.make_provider(_reynolds(model="gpt-6.1-sol"), model=model)):
        assert isinstance(p, adapter)
        assert str(p.client.base_url).rstrip("/") == route
        assert p.client.api_key == "of_live_k"


def test_reynolds_falls_back_within_the_family_and_never_across():
    gpt = llm.make_provider(_reynolds(model="gpt-6.1-sol"))
    assert gpt.fallbacks == ("gpt-6.1-sol", "gpt-6-astra")
    assert gpt.chain("gpt-6.1-sol") == ["gpt-6.1-sol", "gpt-6-astra"]
    claude = llm.make_provider(_reynolds(model="claude-opus-5-5"))
    assert claude.fallbacks == ("claude-sonnet-5-5", "claude-opus-5-5")
    assert claude.chain("claude-opus-5-5") == ["claude-opus-5-5", "claude-sonnet-5-5"]
    assert claude.chain("claude-sonnet-5-5") == ["claude-sonnet-5-5", "claude-opus-5-5"]
    # The desk's provider is built for the desk model, and falls within its family too.
    desk = llm.make_provider(_reynolds(model="claude-opus-5-5"), model="claude-haiku-4-5")
    assert all(m.startswith("claude-") for m in desk.fallbacks)
    # A named chain naming both families keeps the half this provider can send.
    mixed = llm.make_provider(_reynolds(model="claude-sonnet-5-5",
                                        fallback_models="gpt-6-astra,claude-opus-5-5"))
    assert mixed.fallbacks == ("claude-opus-5-5",)


# -- the Claude 5.5 request shape ----------------------------------------------------


class _Creating:
    def __init__(self, answer):
        self.answer = answer
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.answer


REFUSED_FIELDS = ("temperature", "top_p", "top_k", "tool_choice")


@pytest.mark.parametrize("model", ["claude-opus-5-5", "claude-sonnet-5-5"])
@pytest.mark.parametrize("effort", ["low", "medium", "high"])
def test_a_claude_5_5_turn_never_disables_thinking_or_forces_a_tool(model, effort):
    """Opus 5.5 400s on `thinking: disabled` or a budget at every effort, Sonnet 5.5 on
    `disabled`; both on forced `tool_choice` and on non-default sampling. Opus 5.5
    defaults to `medium`, so the effort is always sent."""
    provider = anthropic_provider([message([text_block("ok")])])
    provider.stream(model=model, system="s", messages=thread(),
                    tools=[{"name": "bash", "input_schema": {"type": "object"}}],
                    effort=effort, max_tokens=64_000, listener=Listener())
    sent = provider.client.messages.calls[0]
    assert sent["thinking"] == {"type": "adaptive", "display": "summarized"}
    assert sent["output_config"] == {"effort": effort}
    assert not any(k in sent for k in REFUSED_FIELDS)
    assert sent["messages"][-1]["role"] != "assistant"


def test_a_lean_claude_5_5_turn_still_names_its_effort():
    provider = anthropic_provider([message([text_block("ok")])])
    provider.lean = True
    provider.stream(model="claude-opus-5-5", system="s", messages=thread(), tools=[],
                    effort="high", max_tokens=10, listener=Listener())
    sent = provider.client.messages.calls[0]
    assert sent["output_config"] == {"effort": "high"} and "thinking" not in sent
    # An older model on a picky endpoint is still asked for nothing extra.
    older = anthropic_provider([message([text_block("ok")])])
    older.lean = True
    older.stream(model="glm-4.6", system="s", messages=thread(), tools=[],
                 effort="high", max_tokens=10, listener=Listener())
    assert "output_config" not in older.client.messages.calls[0]


@pytest.mark.parametrize("model, thinking, floor", [
    ("claude-opus-5-5", None, 2_048),
    ("claude-sonnet-5-5", {"type": "between_tools"}, 60),
])
def test_a_claude_5_5_short_answer_asks_for_little_thinking(model, thinking, floor):
    """The front desk's line (and a fallback for it) is tool-less and short. Opus 5.5
    cannot stop thinking, so it is asked for the least and given room for it; Sonnet
    5.5 turns it off with `between_tools`, which takes no other field."""
    provider = AnthropicProvider("k")
    provider.client = SimpleNamespace(messages=_Creating(served(model, " busy ")))
    assert provider.complete(model=model, system="s", prompt="p", max_tokens=60) == "busy"
    sent = provider.client.messages.calls[0]
    assert sent["output_config"] == {"effort": "low"}
    assert sent.get("thinking") == thinking
    assert sent["max_tokens"] == floor
    assert not any(k in sent for k in REFUSED_FIELDS)


def test_haiku_at_the_desk_is_asked_exactly_as_before():
    provider = AnthropicProvider("k")
    provider.client = SimpleNamespace(messages=_Creating(served("claude-haiku-4-5", "ok")))
    provider.complete(model="claude-haiku-4-5", system="s", prompt="p", max_tokens=60)
    sent = provider.client.messages.calls[0]
    assert sent["max_tokens"] == 60
    assert "thinking" not in sent and "output_config" not in sent


def test_openai_content_filter_walks_the_chain_too():
    provider = openai_provider([[chunk(finish="content_filter")], [chunk(content="ok"), chunk(finish="stop")]])
    provider.fallbacks = ("gpt-5.2",)
    turn = provider.stream(model="gpt-5", system="s", messages=[{"role": "user", "content": "x"}], tools=[], effort="", max_tokens=1, listener=Listener())
    assert turn.text == "ok" and turn.model == "gpt-5.2"
    assert turn.declined == [("gpt-5", "the endpoint's content filter")]
    assert [c["model"] for c in provider.client.chat.completions.calls] == ["gpt-5", "gpt-5.2"]


def test_anthropic_wraps_status_errors():
    class Down:
        def stream(self, **kwargs):
            raise anthropic.RateLimitError(
                "slow down",
                response=httpx.Response(429, request=_REQUEST),
                body=None,
            )

    provider = AnthropicProvider("k")
    provider.client = SimpleNamespace(messages=Down())
    with pytest.raises(llm.ProviderError) as caught:
        provider.stream(
            model="m", system="s", messages=[{"role": "user", "content": "a"}], tools=[],
            effort="high", max_tokens=10, listener=Listener(),
        )
    assert caught.value.status_code == 429


# -- Chat Completions ---------------------------------------------------------------


def chunk(*, content=None, reasoning=None, tool_calls=None, finish=None, usage=None):
    delta = SimpleNamespace(content=content, tool_calls=tool_calls, role=None)
    if reasoning is not None:
        delta.reasoning_content = reasoning
    return SimpleNamespace(
        choices=[SimpleNamespace(delta=delta, finish_reason=finish)] if delta else [],
        usage=usage,
    )


def tc(index, call_id=None, name=None, arguments=None):
    return SimpleNamespace(
        index=index, id=call_id, function=SimpleNamespace(name=name, arguments=arguments)
    )


class FakeCompletions:
    def __init__(self, scripts):
        self.scripts = list(scripts)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        script = self.scripts.pop(0) if len(self.scripts) > 1 else self.scripts[0]
        if isinstance(script, Exception):
            raise script
        if kwargs.get("stream"):
            return iter(script)
        return script


def openai_provider(scripts):
    provider = OpenAIProvider("k")
    provider.client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions(scripts)))
    return provider


def test_openai_renders_tool_results_as_tool_messages_and_images_as_a_user_turn():
    provider = OpenAIProvider("k")
    messages = [
        {"role": "user", "content": "look"},
        {
            "role": "assistant",
            "provider": "anthropic",
            "content": [text_block("reading"), tool_block("read_file", {"path": "/work/a.png"}, "tu_1")],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "tu_1",
                    "content": [
                        {"type": "text", "text": "a.png 2x2"},
                        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "QUJD"}},
                    ],
                },
                {"type": "text", "text": "and hurry"},
            ],
        },
        {"role": "system", "content": "a job ended"},
    ]
    rendered = provider.render("SYS", messages)
    assert rendered[0] == {"role": "system", "content": "SYS"}
    assert rendered[1] == {"role": "user", "content": "look"}
    assert rendered[2]["role"] == "assistant" and rendered[2]["content"] == "reading"
    assert rendered[2]["tool_calls"][0]["function"]["name"] == "read_file"
    assert rendered[3] == {"role": "tool", "tool_call_id": "tu_1", "content": "a.png 2x2"}
    trailing = rendered[4]
    assert trailing["role"] == "user"
    assert trailing["content"][1]["image_url"]["url"].startswith("data:image/png;base64,QUJD")
    assert trailing["content"][2] == {"type": "text", "text": "and hurry"}
    assert rendered[5] == {"role": "system", "content": "a job ended"}


def test_openai_tools_are_function_tools():
    tools = OpenAIProvider.tools([{"name": "bash", "description": "run", "input_schema": {"type": "object"}}])
    assert tools == [
        {"type": "function", "function": {"name": "bash", "description": "run", "parameters": {"type": "object"}}}
    ]


def test_openai_assembles_a_streamed_tool_call_and_reports_it_as_tool_use():
    provider = openai_provider(
        [
            [
                chunk(reasoning="let me "),
                chunk(reasoning="see"),
                chunk(content="Running "),
                chunk(content="it."),
                chunk(tool_calls=[tc(0, "call_a", "bash", '{"cmd": ')]),
                chunk(tool_calls=[tc(0, None, None, '"ls"}')]),
                chunk(finish="tool_calls"),
                chunk(usage=SimpleNamespace(prompt_tokens=40, completion_tokens=8)),
            ]
        ]
    )
    heard = {"thinking": [], "text": [], "began": 0}
    listener = Listener(
        thinking_begin=lambda: heard.__setitem__("began", heard["began"] + 1),
        thinking=heard["thinking"].append,
        text=heard["text"].append,
    )
    turn = provider.stream(
        model="m", system="s", messages=[{"role": "user", "content": "go"}],
        tools=[{"name": "bash", "input_schema": {}}], effort="high", max_tokens=10, listener=listener,
    )
    assert heard["began"] == 1
    assert "".join(heard["thinking"]) == "let me see"
    assert "".join(heard["text"]) == "Running it."
    assert turn.stop_reason == "tool_use"
    assert turn.text == "Running it."
    assert [(c.id, c.name, c.input) for c in turn.tool_calls] == [("call_a", "bash", {"cmd": "ls"})]
    assert turn.context_tokens == 48
    assert turn.raw["tool_calls"][0]["function"]["arguments"] == '{"cmd": "ls"}'
    assert turn.raw["reasoning_content"] == "let me see"
    sent = provider.client.chat.completions.calls[0]
    assert sent["reasoning_effort"] == "high"
    assert sent["max_completion_tokens"] == 10


def test_openai_sends_its_own_raw_message_back():
    provider = OpenAIProvider("k")
    raw = {"role": "assistant", "content": None, "tool_calls": [{"id": "c", "type": "function", "function": {"name": "bash", "arguments": "{}"}}]}
    rendered = provider.render("s", [{"role": "assistant", "provider": "openai", "raw": raw, "content": []}])
    assert rendered[1] is raw


def test_openai_falls_back_on_unknown_parameters_and_remembers():
    def bad(text):
        return openai.BadRequestError(
            text, response=httpx.Response(400, request=_REQUEST),
            body={"error": {"message": text}},
        )

    provider = openai_provider(
        [
            bad("Unsupported parameter: 'max_completion_tokens'"),
            bad("Unrecognized request argument supplied: reasoning_effort"),
            [chunk(content="hi"), chunk(finish="stop")],
        ]
    )
    turn = provider.stream(
        model="m", system="s", messages=[{"role": "user", "content": "go"}], tools=[],
        effort="high", max_tokens=10, listener=Listener(),
    )
    assert turn.text == "hi" and turn.stop_reason == "end_turn"
    assert provider.legacy_max_tokens is True and provider.lean is True
    last = provider.client.chat.completions.calls[-1]
    assert "max_tokens" in last and "reasoning_effort" not in last


def test_openai_length_and_filter_map_onto_the_neutral_stop_reasons():
    cut = openai_provider([[chunk(content="the pressure"), chunk(finish="length")]])
    assert cut.stream(model="m", system="s", messages=[{"role": "user", "content": "x"}], tools=[], effort="", max_tokens=1, listener=Listener()).stop_reason == "max_tokens"
    filtered = openai_provider([[chunk(finish="content_filter")]])
    assert filtered.stream(model="m", system="s", messages=[{"role": "user", "content": "x"}], tools=[], effort="", max_tokens=1, listener=Listener()).stop_reason == "refusal"


def test_openai_invalid_tool_arguments_reach_the_handler_as_a_marker():
    provider = openai_provider([[chunk(tool_calls=[tc(0, "c1", "bash", "{not json")]), chunk(finish="tool_calls")]])
    turn = provider.stream(model="m", system="s", messages=[{"role": "user", "content": "x"}], tools=[], effort="", max_tokens=1, listener=Listener())
    assert turn.tool_calls[0].input == {"__invalid_json__": "{not json"}


def test_openai_complete_returns_the_text():
    provider = openai_provider(
        [SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="  the agent is meshing "))])]
    )
    assert provider.complete(model="m", system="s", prompt="p", max_tokens=5) == "the agent is meshing"


def test_openai_wraps_status_errors():
    provider = openai_provider(
        [openai.AuthenticationError("bad key", response=httpx.Response(401, request=_REQUEST), body=None)]
    )
    with pytest.raises(llm.ProviderError) as caught:
        provider.complete(model="m", system="s", prompt="p", max_tokens=5)
    assert caught.value.status_code == 401


# -- sight, and Reynolds' own model ----------------------------------------------------------------


def test_the_reynolds_preset_borrows_the_services_address_and_key():
    """GPT over the Responses API, at the service's prefix: the OpenAI client appends
    `/responses`, so `/v1/llm/v1` here is `/v1/llm/v1/responses` on the wire."""
    p = llm.make_provider(cfg(provider="reynolds", llm_api_key="", foamd_url="https://api.example/", foamd_api_key="of_live_k"))
    assert isinstance(p, ResponsesProvider)
    assert str(p.client.base_url).rstrip("/") == "https://api.example/v1/llm/v1"
    assert p.client.api_key == "of_live_k"
    assert llm.PRESETS["reynolds"].needs_key is False


def test_anthropic_probe_with_vision_sends_an_image_and_reads_the_refusal():
    class Counting:
        def __init__(self, reject):
            self.reject = reject
            self.calls = []

        def count_tokens(self, **kwargs):
            self.calls.append(kwargs)
            if self.reject:
                raise anthropic.BadRequestError(
                    "This model does not support image input",
                    response=httpx.Response(400, request=_REQUEST), body=None,
                )
            return SimpleNamespace(input_tokens=9)

    provider = AnthropicProvider("k")
    provider.client = SimpleNamespace(messages=Counting(reject=False))
    assert "can see images" in provider.probe("m", vision=True)
    sent = provider.client.messages.calls[0]["messages"][0]["content"]
    assert sent[0]["type"] == "image" and sent[0]["source"]["media_type"] == "image/png"

    provider.client = SimpleNamespace(messages=Counting(reject=True))
    with pytest.raises(llm.ProviderError) as refused:
        provider.probe("text-only", vision=True)
    assert "cannot see images" in str(refused.value)
    assert "text-only" in str(refused.value)


def test_anthropic_probe_falls_back_to_a_ping_when_counting_is_forbidden():
    """Bedrock counts on Mantle under its own IAM action; a key without it can still
    run the model, so the probe pings instead of refusing the key."""

    class Forbidden:
        def __init__(self):
            self.created = []

        def count_tokens(self, **kwargs):
            raise anthropic.PermissionDeniedError(
                "not authorized to perform: bedrock-mantle:CountTokens",
                response=httpx.Response(403, request=_REQUEST), body=None)

        def create(self, **kwargs):
            self.created.append(kwargs)
            return SimpleNamespace(content=[])

    provider = AnthropicProvider("k")
    provider.client = SimpleNamespace(messages=Forbidden())
    assert "answered a ping" in provider.probe("claude-sonnet-5-5", vision=True)
    assert provider.client.messages.created[0]["model"] == "claude-sonnet-5-5"


def test_openai_probe_with_vision_uses_a_data_uri_and_reads_the_refusal():
    seeing = openai_provider([SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))])])
    assert "can see images" in seeing.probe("gpt-5", vision=True)
    content = seeing.client.chat.completions.calls[0]["messages"][0]["content"]
    assert content[1]["image_url"]["url"].startswith("data:image/png;base64,")

    blind = openai_provider([
        openai.BadRequestError("Invalid content type. image_url is only supported by certain models.",
                               response=httpx.Response(400, request=_REQUEST),
                               body={"error": {"message": "Invalid content type. image_url is only supported by certain models."}})
    ])
    with pytest.raises(llm.ProviderError) as refused:
        blind.probe("text-only", vision=True)
    assert "cannot see images" in str(refused.value)


def test_a_stray_model_key_never_reaches_the_service_under_reynolds():
    p = llm.make_provider(cfg(provider="reynolds", llm_api_key="sk-ant-left-over", llm_base_url="https://elsewhere.example",
                             foamd_url="https://api.example", foamd_api_key="of_live_k"))
    assert isinstance(p, ResponsesProvider)
    assert p.client.api_key == "of_live_k"
    assert str(p.client.base_url).rstrip("/") == "https://api.example/v1/llm/v1"



# -- the Responses API -----------------------------------------------------------
#
# The dialect exists here for one reason: OpenAI refuses function tools beside a
# reasoning effort on Chat Completions above gpt-5.2. So what these tests guard is the
# part Chat Completions cannot express -- the reasoning item surviving a tool round.


def _item(**kw):
    """An output item shaped like the SDK's, including the dump `raw` is built from."""
    data = dict(kw)
    return SimpleNamespace(model_dump=lambda exclude_none=True: data, **kw)


def test_responses_tools_are_flat_not_nested_under_function():
    assert ResponsesProvider.tools([{"name": "bash", "description": "run", "input_schema": {"type": "object"}}]) == [
        {"type": "function", "name": "bash", "description": "run", "parameters": {"type": "object"}}
    ]


def test_responses_sends_its_own_output_items_back_carrying_the_reasoning():
    """The whole point of the adapter. A rebuilt turn is a turn whose encrypted chain of
    thought was dropped, and the model then re-derives it every tool round."""
    provider = ResponsesProvider("k")
    raw = [
        {"type": "reasoning", "id": "rs_1", "encrypted_content": "gAAAA", "summary": []},
        {"type": "function_call", "call_id": "c1", "name": "run_cell", "arguments": '{"source": "1"}'},
    ]
    rendered = provider.render([{"role": "assistant", "provider": "openai-responses", "raw": raw, "content": []}])
    assert rendered == raw
    assert rendered[0]["encrypted_content"] == "gAAAA"


def test_responses_rebuilds_another_providers_turn_and_loses_only_the_reasoning():
    provider = ResponsesProvider("k")
    rendered = provider.render([
        {"role": "assistant", "provider": "anthropic",
         "content": [text_block("thinking about it"), tool_block("run_cell", {"source": "1"}, "c9")]},
    ])
    assert rendered[0]["content"][0]["text"] == "thinking about it"
    assert rendered[1] == {"type": "function_call", "call_id": "c9", "name": "run_cell",
                           "arguments": '{"source": "1"}'}


def test_responses_puts_a_tool_results_image_inside_its_function_call_output():
    """The picture rides in the output of the call that drew it, not in a user turn
    after it, which would read as the person speaking."""
    provider = ResponsesProvider("k")
    rendered = provider.render([{ "role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "c1",
         "content": [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAA"}},
                     {"type": "text", "text": "plot.png — 1x1 image/png"}]},
        {"type": "tool_result", "tool_use_id": "c2", "content": "meshed"},
    ]}])
    assert rendered == [
        {"type": "function_call_output", "call_id": "c1",
         "output": [{"type": "input_image", "image_url": "data:image/png;base64,AAA"},
                    {"type": "input_text", "text": "plot.png — 1x1 image/png"}]},
        {"type": "function_call_output", "call_id": "c2", "output": "meshed"},
    ]


def test_responses_turn_reads_the_reasoning_summary_and_the_tool_call():
    provider = ResponsesProvider("k")
    response = SimpleNamespace(
        status="completed", incomplete_details=None,
        output=[
            _item(type="reasoning", summary=[SimpleNamespace(text="weigh it")], encrypted_content="gAAAA"),
            _item(type="function_call", call_id="c1", name="run_cell", arguments='{"source": "print(1)"}'),
        ],
        usage=SimpleNamespace(input_tokens=100, output_tokens=20,
                              input_tokens_details=SimpleNamespace(cached_tokens=40)),
    )
    turn = provider._turn(response)
    assert turn.stop_reason == "tool_use"
    assert [b.thinking for b in turn.content if b.type == "thinking"] == ["weigh it"]
    assert [(c.name, c.input) for c in turn.tool_calls] == [("run_cell", {"source": "print(1)"})]
    # Cached input is priced 10x below fresh input, so it is counted apart, and the four
    # classes still sum to the whole request.
    assert turn.tokens == {"input": 60, "cache_read": 40, "cache_write": 0, "output": 20}
    assert turn.context_tokens == 120
    assert turn.raw[0]["encrypted_content"] == "gAAAA"


def test_responses_counts_a_cache_write_apart_from_fresh_input():
    """GPT-5.6 and later bill a cache write at 1.25x input, so it is its own class --
    taken out of the uncached remainder, so the four still sum to the request."""
    from openreynolds.llm.responses_api import _token_classes

    usage = SimpleNamespace(input_tokens=100, output_tokens=20,
                            input_tokens_details=SimpleNamespace(cached_tokens=40,
                                                                 cache_write_tokens=50))
    assert _token_classes(usage) == {"input": 10, "cache_read": 40, "cache_write": 50,
                                     "output": 20}


def test_responses_complete_asks_for_little_reasoning_and_drops_it_when_refused():
    """The front desk's short answers: `max_output_tokens` counts the reasoning, so at a
    default effort a sixty-token line is spent thinking and arrives empty."""
    provider = ResponsesProvider("k")
    sent = []

    def create(**kwargs):
        sent.append(kwargs)
        if len(sent) == 1:
            raise openai.BadRequestError(
                "reasoning is not supported",
                response=httpx.Response(400, request=_REQUEST),
                body={"error": {"message": "reasoning.effort is not supported"}})
        return SimpleNamespace(output_text=" busy meshing ")

    provider.client = SimpleNamespace(responses=SimpleNamespace(create=create))
    assert provider.complete(model="gpt-6-luna", system="s", prompt="p", max_tokens=60) == "busy meshing"
    assert sent[0]["reasoning"] == {"effort": "low"}
    assert "reasoning" not in sent[1]
    assert provider.lean


def test_responses_running_out_of_room_is_max_tokens_not_end_turn():
    provider = ResponsesProvider("k")
    response = SimpleNamespace(
        status="incomplete", incomplete_details=SimpleNamespace(reason="max_output_tokens"),
        output=[_item(type="message", content=[SimpleNamespace(type="output_text", text="half a th")])],
        usage=None)
    turn = provider._turn(response)
    assert turn.stop_reason == "max_tokens"
    assert turn.text == "half a th"


def test_responses_invalid_tool_arguments_reach_the_handler_as_a_marker():
    provider = ResponsesProvider("k")
    response = SimpleNamespace(status="completed", incomplete_details=None, usage=None,
        output=[_item(type="function_call", call_id="c", name="run_cell", arguments="{not json")])
    assert provider._turn(response).tool_calls[0].input == {"__invalid_json__": "{not json"}


def test_responses_asks_for_the_encrypted_reasoning_and_stores_nothing():
    provider = ResponsesProvider("k")
    kwargs = provider._kwargs("m", "sys", [], [{"name": "run_cell", "input_schema": {}}], "medium", 500)
    assert kwargs["reasoning"] == {"effort": "medium", "summary": "auto"}
    assert kwargs["include"] == ["reasoning.encrypted_content"]
    assert kwargs["store"] is False
    assert kwargs["instructions"] == "sys"
    # Below the API's own floor is a 400 about the wrong thing.
    assert provider._kwargs("m", "s", [], [], "", 1)["max_output_tokens"] == 16


def test_responses_drops_the_extras_it_is_refused_and_remembers():
    provider = ResponsesProvider("k")
    provider.plain = True
    assert "include" not in provider._kwargs("m", "s", [], [], "medium", 500)
    provider.lean = True
    assert "reasoning" not in provider._kwargs("m", "s", [], [], "medium", 500)


def test_a_model_served_by_two_vendors_is_priced_by_vendor():
    """kimi-k3 is 20% dearer at Moonshot than at Aster, so the model id alone cannot
    price a run. An unqualified id has no price at all rather than a plausible wrong
    one -- `cad_buildup` refuses to start on `None`, and that refusal is the point."""
    from openreynolds.llm.presets import prices, spend

    assert prices("kimi-k3", "aster")["output"] == 12.50
    assert prices("kimi-k3", "moonshot")["output"] == 15.00
    assert prices("kimi-k3") is None
    # A model sold by one vendor stays keyed on its own id.
    assert prices("claude-opus-5", "anthropic") == prices("claude-opus-5")
    tokens = {"input": 1_000_000, "output": 1_000_000}
    assert spend(tokens, "kimi-k3", "moonshot") > spend(tokens, "kimi-k3", "aster")
    assert spend(tokens, "kimi-k3") == 0.0


class _DyingStream:
    """A stream that emits, then dies partway through, the way a reset actually arrives."""

    def __init__(self, fail: bool, error: type[BaseException]):
        self.fail, self.error = fail, error

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def __iter__(self):
        yield SimpleNamespace(type="response.output_text.delta", delta="half a th")
        if self.fail:
            raise self.error("[Errno 104] Connection reset by peer")

    def get_final_response(self):
        return SimpleNamespace(
            status="completed", incomplete_details=None, usage=None,
            output=[_item(type="message",
                          content=[SimpleNamespace(type="output_text", text="done")])])


def _transport_error() -> type[BaseException]:
    for name in ("httpx2", "httpx"):
        try:
            return __import__(name).ReadError
        except ImportError:
            continue
    pytest.skip("no httpx installed")


def test_responses_retries_a_stream_that_dies_mid_flight(monkeypatch):
    """A connection reset used to end the whole session.

    The failure arrives from inside the SDK's own `with` block, under the layer that
    wraps errors as `openai.APIError`, so it escaped the adapter's retry loop entirely
    and one dropped packet threw away everything the run had not yet written down.
    """
    monkeypatch.setattr("openreynolds.llm.base.time.sleep", lambda _: None)
    provider = ResponsesProvider("k")
    calls: list[dict] = []

    def stream(**kwargs):
        calls.append(kwargs)
        return _DyingStream(fail=len(calls) == 1, error=_transport_error())

    provider.client = SimpleNamespace(responses=SimpleNamespace(stream=stream))
    said: list[str] = []
    turn = provider.stream(model="m", system="s", messages=[], tools=[], effort="medium",
                           max_tokens=500, listener=Listener(text=said.append))

    assert len(calls) == 2, "the dropped stream was not retried"
    assert turn.text == "done"
    # The first attempt already printed. Saying so beats printing the reply twice with
    # no explanation.
    assert any("may repeat" in s for s in said)


def test_responses_gives_up_on_a_connection_that_keeps_dying(monkeypatch):
    """Three attempts, then a ProviderError -- not an httpx traceback out of the loop."""
    monkeypatch.setattr("openreynolds.llm.base.time.sleep", lambda _: None)
    provider = ResponsesProvider("k")
    calls: list[dict] = []

    def stream(**kwargs):
        calls.append(kwargs)
        return _DyingStream(fail=True, error=_transport_error())

    provider.client = SimpleNamespace(responses=SimpleNamespace(stream=stream))
    with pytest.raises(ProviderError, match="connection lost mid-stream"):
        provider.stream(model="m", system="s", messages=[], tools=[], effort="medium",
                        max_tokens=500, listener=Listener())
    assert len(calls) == 3


class _UnfinishedStream(_DyingStream):
    """Every event arrives, the connection closes cleanly, and `response.completed`
    never does: the SDK's RuntimeError, as prod saw it on 2026-10-30."""

    def __iter__(self):
        yield SimpleNamespace(type="response.reasoning_summary_text.delta", delta="thinking")

    def get_final_response(self):
        if self.fail:
            raise RuntimeError("Didn't receive a `response.completed` event.")
        return super().get_final_response()


def test_responses_retries_a_stream_that_closes_without_completing(monkeypatch):
    monkeypatch.setattr("openreynolds.llm.base.time.sleep", lambda _: None)
    provider = ResponsesProvider("k")
    calls: list[dict] = []

    def stream(**kwargs):
        calls.append(kwargs)
        return _UnfinishedStream(fail=len(calls) == 1, error=RuntimeError)

    provider.client = SimpleNamespace(responses=SimpleNamespace(stream=stream))
    turn = provider.stream(model="m", system="s", messages=[], tools=[], effort="medium",
                           max_tokens=500, listener=Listener())
    assert len(calls) == 2 and turn.text == "done"

    calls.clear()
    provider.client = SimpleNamespace(responses=SimpleNamespace(
        stream=lambda **kw: calls.append(kw) or _UnfinishedStream(fail=True, error=RuntimeError)))
    with pytest.raises(ProviderError, match="without response.completed"):
        provider.stream(model="m", system="s", messages=[], tools=[], effort="medium",
                        max_tokens=500, listener=Listener())
    assert len(calls) == 3, "a ProviderError the caller retries, not a RuntimeError that ends the session"


class _EndedStream(_DyingStream):
    """A reply the API ended itself: `response.incomplete` or `response.failed`, then a
    clean close. The SDK keeps a final response only for `response.completed`."""

    def __init__(self, response):
        super().__init__(fail=False, error=RuntimeError)
        self.response = response

    def __iter__(self):
        yield SimpleNamespace(type=f"response.{self.response.status}", response=self.response)

    def get_final_response(self):
        raise RuntimeError("Didn't receive a `response.completed` event.")


def test_responses_takes_an_incomplete_or_failed_reply_without_sending_it_again(monkeypatch):
    """Sending again gets the same ending, billed in full each time."""
    monkeypatch.setattr("openreynolds.llm.base.time.sleep", lambda _: None)
    provider = ResponsesProvider("k")
    calls: list[dict] = []

    def serve(response):
        provider.client = SimpleNamespace(responses=SimpleNamespace(
            stream=lambda **kw: calls.append(kw) or _EndedStream(response)))

    def ask():
        return provider.stream(model="m", system="s", messages=[], tools=[], effort="medium",
                               max_tokens=500, listener=Listener())

    serve(SimpleNamespace(
        status="incomplete", incomplete_details=SimpleNamespace(reason="max_output_tokens"),
        output=[_item(type="message", content=[SimpleNamespace(type="output_text", text="half")])],
        usage=SimpleNamespace(input_tokens=100, output_tokens=500,
                              input_tokens_details=SimpleNamespace(cached_tokens=0))))
    turn = ask()
    assert len(calls) == 1 and turn.stop_reason == "max_tokens" and turn.text == "half"

    calls.clear()
    serve(SimpleNamespace(status="failed", output=[], usage=None,
                          error=SimpleNamespace(code="invalid_image", message="unreadable")))
    with pytest.raises(BadRequest, match="invalid_image"):
        ask()
    assert len(calls) == 1

    calls.clear()
    serve(SimpleNamespace(status="failed", output=[], usage=None,
                          error=SimpleNamespace(code="server_error", message="try again")))
    with pytest.raises(ProviderError, match="server_error") as caught:
        ask()
    assert len(calls) == 1 and not isinstance(caught.value, BadRequest)
    assert transient(caught.value), "the turn's own retries wait and ask again"


def test_reynolds_maps_retired_ids_and_prices_what_it_serves():
    from openreynolds.llm.presets import (KNOWN_MODELS, context_window_for, desk_model_for,
                                          prices, successor)

    assert successor("reynolds", "claude-sonnet-5") == "claude-sonnet-5-5"
    assert successor("reynolds", "claude-opus-5") == "claude-opus-5-5"
    assert successor("reynolds", "gpt-5.6-sol") == "gpt-6.1-sol"
    assert successor("reynolds", "claude-opus-5-5") == "claude-opus-5-5"
    assert successor("anthropic", "claude-opus-5") == "claude-opus-5"  # open list there
    assert desk_model_for("reynolds", "claude-opus-5-5") == "claude-haiku-4-5"
    assert desk_model_for("reynolds", "gpt-6-astra") == "gpt-6-luna"
    for model in KNOWN_MODELS["reynolds"] + ("gpt-6-luna", "claude-haiku-4-5"):
        assert prices(model) is not None, model
        assert context_window_for(model), model
    assert prices("claude-opus-5-5") == {"input": 4.00, "output": 20.00,
                                         "cache_read": 0.20, "cache_write": 5.00,
                                         "cache_write_1h": 8.00}
    assert prices("claude-sonnet-5-5") == {"input": 2.00, "output": 10.00,
                                           "cache_read": 0.20, "cache_write": 2.50,
                                           "cache_write_1h": 4.00}


# -- #197: a stream that drops partway, on the Messages and chat APIs ----------------


def _peer_closed() -> type[BaseException]:
    """The exception #197's traceback ended on."""
    for name in ("httpx2", "httpx"):
        try:
            return __import__(name).RemoteProtocolError
        except ImportError:
            continue
    pytest.skip("no httpx installed")


class _DroppedMessages:
    """A Messages stream that prints a few words and then loses its connection, for the
    first `drops` requests, and answers whole after that."""

    def __init__(self, drops: int):
        self.drops, self.calls = drops, 0

    def stream(self, **kwargs):
        self.calls += 1
        dies = self.calls <= self.drops

        class Stream:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def __iter__(self):
                yield SimpleNamespace(type="content_block_delta",
                                      delta=SimpleNamespace(type="text_delta", text="Starting the "))
                if dies:
                    raise _peer_closed()(
                        "peer closed connection without sending complete message body "
                        "(incomplete chunked read)")

            def get_final_message(self):
                return message([text_block("done")])

        return Stream()


def test_anthropic_sends_a_stream_that_drops_partway_again(monkeypatch):
    """#197: the raw transport error escapes the SDK's own `with` block, below the layer
    that wraps errors, so it went past every handler and ended the session with a
    traceback. The thread is untouched until a turn returns, so the request goes again."""
    monkeypatch.setattr("openreynolds.llm.base.time.sleep", lambda _: None)
    provider = AnthropicProvider("k")
    provider.client = SimpleNamespace(messages=_DroppedMessages(drops=1))
    said: list[str] = []
    turn = provider.stream(model="m", system="s", messages=[{"role": "user", "content": "go"}],
                           tools=[], effort="high", max_tokens=100, listener=Listener(text=said.append))
    assert provider.client.messages.calls == 2, "the dropped stream was sent again"
    assert turn.text == "done"
    assert any("may repeat" in s for s in said), "the half-printed reply is owned up to"


def test_anthropic_hands_a_connection_that_keeps_dropping_to_the_sessions_waits(monkeypatch):
    """Three tries, then a ProviderError with no status -- which `transient` reads as
    worth waiting out, so `cli._run_turn` keeps the session and tries again over minutes,
    rather than an httpx traceback ending it with its instance up."""
    monkeypatch.setattr("openreynolds.llm.base.time.sleep", lambda _: None)
    provider = AnthropicProvider("k")
    provider.client = SimpleNamespace(messages=_DroppedMessages(drops=99))
    said: list[str] = []
    with pytest.raises(ProviderError, match="connection lost mid-stream") as raised:
        provider.stream(model="m", system="s", messages=[{"role": "user", "content": "go"}],
                        tools=[], effort="high", max_tokens=100, listener=Listener(text=said.append))
    assert provider.client.messages.calls == 3
    assert raised.value.status_code is None and transient(raised.value)
    # The session sends the turn again after this, so the last cut is owned up to too.
    assert sum("may repeat" in s for s in said) == 3


def test_a_drop_during_thinking_is_said_too(monkeypatch):
    """The thinking pane repeats on a retry just as the text does."""
    monkeypatch.setattr("openreynolds.llm.base.time.sleep", lambda _: None)
    calls = []

    def once(heard):
        calls.append(1)
        heard.on_thinking_begin()
        heard.on_thinking("the annulus is")
        if len(calls) == 1:
            raise _peer_closed()("peer closed connection")
        return Turn(content=[], stop_reason="end_turn")

    said: list[str] = []
    stream_with_retries(once, Listener(text=said.append))
    assert len(calls) == 2 and any("may repeat" in s for s in said)


def test_the_sdks_own_connection_error_is_not_retried_again_here(monkeypatch):
    """It is raised before the stream opens, after the SDK's own retries; retrying it
    here as well tripled a timed-out turn's wait before the session's waits began, and
    called a request that never connected a dropped stream."""
    slept: list[float] = []
    monkeypatch.setattr("openreynolds.llm.base.time.sleep", slept.append)
    calls = []

    class Refusing:
        def stream(self, **kwargs):
            calls.append(kwargs)
            raise anthropic.APIConnectionError(request=SimpleNamespace(url="u", method="POST"))

    provider = AnthropicProvider("k")
    provider.client = SimpleNamespace(messages=Refusing())
    with pytest.raises(ProviderError) as raised:
        provider.stream(model="m", system="s", messages=[{"role": "user", "content": "go"}],
                        tools=[], effort="high", max_tokens=100, listener=Listener())
    assert len(calls) == 1 and not slept
    assert "mid-stream" not in str(raised.value)


class _DroppedChunks:
    def __init__(self, dies: bool):
        self.dies = dies

    def __iter__(self):
        yield chunk(content="Starting the ")
        if self.dies:
            raise _peer_closed()("peer closed connection without sending complete message body")
        yield chunk(content="run")
        yield chunk(finish="stop")


def test_openai_sends_a_stream_that_drops_partway_again(monkeypatch):
    """The chat API's adapter had the same gap as the Messages one (#197)."""
    monkeypatch.setattr("openreynolds.llm.base.time.sleep", lambda _: None)
    provider = openai_provider([_DroppedChunks(dies=True), _DroppedChunks(dies=False)])
    turn = provider.stream(model="m", system="s", messages=[{"role": "user", "content": "go"}],
                           tools=[], effort="", max_tokens=10, listener=Listener())
    assert len(provider.client.chat.completions.calls) == 2
    assert turn.text == "Starting the run"
