"""Configuration: environment first, then a user file, and never the repository."""

from __future__ import annotations

import json
import os

import pytest

from openreynolds.config import DEFAULT_MAX_TOOL_OUTPUT, DEFAULT_MODEL, Config, config_path

ENV_KEYS = (
    "FOAMD_URL",
    "FOAMD_API_KEY",
    "ANTHROPIC_API_KEY",
    "OPENAI_API_KEY",
    "ZAI_API_KEY",
    "OPENREYNOLDS_PROVIDER",
    "OPENREYNOLDS_LLM_API_KEY",
    "OPENREYNOLDS_CONTEXT_WINDOW",
    "OPENREYNOLDS_MODEL",
    "OPENREYNOLDS_DESK_MODEL",
    "OPENREYNOLDS_EFFORT",
    "OPENREYNOLDS_LLM_BASE_URL",
    "OPENREYNOLDS_MAX_TOOL_OUTPUT",
    "OPENREYNOLDS_MIRROR_INTERVAL_S",
    "OPENREYNOLDS_NARRATE_EVERY_S",
    "OPENREYNOLDS_CAPTURE",
    "OPENREYNOLDS_DESK",
)


@pytest.fixture
def clean_env(monkeypatch, tmp_path):
    for key in ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("OPENREYNOLDS_CONFIG", str(tmp_path / "config.json"))
    return tmp_path / "config.json"


def write_config(path, **values):
    path.write_text(json.dumps(values), encoding="utf-8")


def test_defaults_when_nothing_is_set(clean_env):
    cfg = Config.load()
    assert cfg.model == DEFAULT_MODEL == "claude-opus-5"
    assert cfg.max_tool_output == DEFAULT_MAX_TOOL_OUTPUT
    assert cfg.llm_base_url is None
    assert cfg.capture is True


def test_the_file_supplies_values(clean_env, monkeypatch):
    write_config(clean_env, foamd_url="https://svc/", foamd_api_key="of_live_x", model="m")
    cfg = Config.load()
    assert cfg.foamd_url == "https://svc"
    assert cfg.foamd_api_key == "of_live_x"
    assert cfg.model == "m"


def test_the_environment_wins_over_the_file(clean_env, monkeypatch):
    write_config(clean_env, foamd_url="https://from-file", model="from-file")
    monkeypatch.setenv("FOAMD_URL", "https://from-env")
    monkeypatch.setenv("OPENREYNOLDS_MODEL", "from-env")

    cfg = Config.load()

    assert cfg.foamd_url == "https://from-env"
    assert cfg.model == "from-env"


def test_a_corrupt_config_file_is_ignored_rather_than_fatal(clean_env):
    clean_env.write_text("{ not json", encoding="utf-8")
    assert Config.load().model == DEFAULT_MODEL


def test_trailing_slash_is_trimmed_from_the_service_url(clean_env, monkeypatch):
    monkeypatch.setenv("FOAMD_URL", "https://svc.example/")
    assert Config.load().foamd_url == "https://svc.example"


def test_tool_output_budget_is_tunable(clean_env, monkeypatch):
    monkeypatch.setenv("OPENREYNOLDS_MAX_TOOL_OUTPUT", "1234")
    assert Config.load().max_tool_output == 1234


def test_narration_cadence_is_tunable(clean_env, monkeypatch):
    monkeypatch.setenv("OPENREYNOLDS_NARRATE_EVERY_S", "30")
    assert Config.load().narrate_every_s == 30.0


@pytest.mark.parametrize("value", ["0", "false", "no", "off", " No "])
def test_capture_can_be_switched_off_from_the_environment(clean_env, monkeypatch, value):
    """`--no-capture` has to be remembered every time; an environment is set once,
    which is what the scheduled run nobody is watching needs."""
    monkeypatch.setenv("OPENREYNOLDS_CAPTURE", value)
    assert Config.load().capture is False


@pytest.mark.parametrize("value", ["1", "true", "yes", "", "anything else"])
def test_anything_but_a_no_leaves_capture_on(clean_env, monkeypatch, value):
    monkeypatch.setenv("OPENREYNOLDS_CAPTURE", value)
    assert Config.load().capture is True


def test_a_preferences_file_beside_the_config_is_loaded(clean_env):
    (clean_env.parent / "preferences.md").write_text("render the mesh", encoding="utf-8")
    assert Config.load().preferences == "render the mesh"


def test_no_preferences_file_means_an_empty_note(clean_env):
    assert Config.load().preferences == ""


# -- what counts as configured -------------------------------------------------


def test_a_key_is_needed_for_each_of_compute_and_the_model(clean_env):
    assert Config.load().missing() == ["FOAMD_API_KEY", "ANTHROPIC_API_KEY"]


def test_the_service_has_a_home_unless_told_otherwise(clean_env):
    assert Config.load().foamd_url == "https://api.tryreynolds.com"


def test_fully_configured(clean_env):
    cfg = Config(foamd_url="https://svc", foamd_api_key="k", llm_api_key="a")
    assert cfg.missing() == []


def test_a_proxy_stands_in_for_the_model_key(clean_env):
    """If the service ever grows an LLM proxy, its own key covers the model too."""
    cfg = Config(foamd_url="https://svc", foamd_api_key="k", llm_base_url="https://svc/v1/llm")
    assert cfg.missing() == []


# -- saving --------------------------------------------------------------------


def test_save_writes_only_the_settings_that_have_values(clean_env):
    cfg = Config(foamd_url="https://svc", foamd_api_key="k", llm_api_key="a")
    path = cfg.save()

    saved = json.loads(path.read_text())
    assert saved == {
        "foamd_url": "https://svc",
        "foamd_api_key": "k",
        "provider": "anthropic",
        "llm_api_key": "a",
        "model": "claude-opus-5",
        "desk_model": "claude-haiku-4-5",
        "effort": "high",
        "context_window": 1_000_000,
    }
    assert "studies_dir" not in saved
    assert "capture" not in saved


def test_save_round_trips(clean_env):
    Config(foamd_url="https://svc", foamd_api_key="k", llm_api_key="a").save()
    reloaded = Config.load()
    assert (reloaded.foamd_url, reloaded.foamd_api_key) == ("https://svc", "k")


@pytest.mark.skipif(os.name == "nt", reason="POSIX file modes")
def test_credentials_are_not_world_readable(clean_env):
    path = Config(foamd_api_key="secret").save()
    assert path.stat().st_mode & 0o077 == 0


def test_credentials_live_outside_the_working_directory(monkeypatch, tmp_path):
    monkeypatch.delenv("OPENREYNOLDS_CONFIG", raising=False)
    monkeypatch.chdir(tmp_path)

    target = config_path()

    assert tmp_path not in target.parents, "config must not land in the repository"
    assert target.name == "config.json"
    assert target.parent.name == "openreynolds"


# -- bring your own model -------------------------------------------------------


def test_a_preset_fills_in_endpoint_model_and_window(clean_env):
    cfg = Config(provider="zai", llm_api_key="k")
    assert cfg.model == "glm-4.6"
    assert cfg.desk_model == "glm-4.5-air"
    assert cfg.context_window == 200_000
    assert cfg.llm_base_url is None, "the preset's endpoint is applied by the provider, not stored"


def test_explicit_choices_survive_a_preset(clean_env):
    cfg = Config(provider="openai", llm_api_key="k", model="gpt-5-pro", context_window=123)
    assert (cfg.model, cfg.context_window) == ("gpt-5-pro", 123)


def test_an_unknown_endpoint_gets_the_conservative_window(clean_env):
    cfg = Config(provider="openai", llm_api_key="k", llm_base_url="https://gateway.example/v1")
    assert cfg.context_window == 200_000


def test_a_model_named_beside_a_preset_is_the_one_that_loads(clean_env, monkeypatch):
    """`reynolds` runs gpt-6.1-sol by default and meters gpt-6-astra too, so asking for
    the other on it is an ordinary thing to do -- it is what the hosted app's chooser
    sends. The preset swap ate it (then for Opus over Sonnet): every such session, new
    or resumed, came up on the default while the app's ledger row said otherwise."""
    monkeypatch.setenv("OPENREYNOLDS_PROVIDER", "reynolds")
    monkeypatch.setenv("OPENREYNOLDS_MODEL", "gpt-6-astra")
    assert Config.load().model == "gpt-6-astra"


def test_a_gateway_keeps_both_models_it_was_given(clean_env, monkeypatch):
    """A proxy that speaks the OpenAI dialect and serves Anthropic ids is configured as
    `openai` with an endpoint. Both ids named here happen to be the harness's own
    defaults, which is exactly what the swap could not tell apart from naming nothing:
    the session came up asking that gateway for gpt-5 and a gpt desk."""
    monkeypatch.setenv("OPENREYNOLDS_PROVIDER", "openai")
    monkeypatch.setenv("OPENREYNOLDS_LLM_BASE_URL", "https://gateway.example/v1")
    monkeypatch.setenv("OPENREYNOLDS_MODEL", "claude-opus-5")
    monkeypatch.setenv("OPENREYNOLDS_DESK_MODEL", "claude-haiku-4-5")
    cfg = Config.load()
    assert (cfg.model, cfg.desk_model) == ("claude-opus-5", "claude-haiku-4-5")


def test_a_file_that_names_a_model_beside_a_preset_is_read_the_same_way(clean_env):
    write_config(clean_env, provider="openai", llm_base_url="https://gateway.example/v1",
                 model="claude-opus-5")
    assert Config.load().model == "claude-opus-5"


def test_a_provider_named_on_its_own_still_arrives_at_its_presets_model(clean_env, monkeypatch):
    """The swap is for this case and keeps it: a provider chosen with no model must
    not be asked for another vendor's default."""
    monkeypatch.setenv("OPENREYNOLDS_PROVIDER", "reynolds")
    cfg = Config.load()
    assert (cfg.model, cfg.desk_model) == ("gpt-6.1-sol", "gpt-6-luna")
    monkeypatch.setenv("OPENREYNOLDS_PROVIDER", "zai")
    assert Config.load().model == "glm-4.6"


def test_a_reynolds_config_saved_on_claude_5_loads_onto_its_successor(clean_env, monkeypatch):
    """`openreynolds config --provider reynolds` used to save Claude 5's ids. The
    service meters the 5.5 models now; the person chose Claude, so they stay on it."""
    write_config(clean_env, provider="reynolds", foamd_api_key="k", model="claude-sonnet-5",
                 desk_model="claude-haiku-4-5", context_window=1_000_000)
    monkeypatch.setenv("OPENREYNOLDS_CAD_MODEL", "claude-opus-5")
    cfg = Config.load()
    assert (cfg.model, cfg.desk_model, cfg.mesher_model) == (
        "claude-sonnet-5-5", "claude-haiku-4-5", "claude-opus-5-5")
    assert cfg.context_window == 1_000_000


def test_a_reynolds_config_with_an_unknown_model_loads_onto_the_default(clean_env):
    """Anything the service does not meter and that has no successor goes to the
    default, and the million-token window saved beside it does not survive: above 272K
    GPT is no longer priced."""
    write_config(clean_env, provider="reynolds", foamd_api_key="k", model="gpt-5.6-sol",
                 desk_model="claude-haiku-4-5", context_window=1_000_000)
    cfg = Config.load()
    assert (cfg.model, cfg.desk_model) == ("gpt-6.1-sol", "gpt-6-luna")
    assert cfg.context_window == 272_000


@pytest.mark.parametrize("model, desk, window", [
    ("gpt-6.1-sol", "gpt-6-luna", 272_000),
    ("gpt-6-astra", "gpt-6-luna", 272_000),
    ("claude-sonnet-5-5", "claude-haiku-4-5", 1_000_000),
    ("claude-opus-5-5", "claude-haiku-4-5", 1_000_000),
])
def test_the_reynolds_desk_and_window_follow_the_models_family(clean_env, monkeypatch,
                                                              model, desk, window):
    monkeypatch.setenv("OPENREYNOLDS_PROVIDER", "reynolds")
    monkeypatch.setenv("OPENREYNOLDS_MODEL", model)
    cfg = Config.load()
    assert (cfg.model, cfg.desk_model, cfg.context_window) == (model, desk, window)
    # A desk named from the other family is not one this session can speak to.
    monkeypatch.setenv("OPENREYNOLDS_DESK_MODEL", "gpt-6-luna" if desk != "gpt-6-luna"
                       else "claude-haiku-4-5")
    assert Config.load().desk_model == desk
    assert Config(provider="reynolds", foamd_api_key="k", model=model).desk_model == desk


def test_a_smaller_window_named_for_reynolds_is_kept(clean_env, monkeypatch):
    monkeypatch.setenv("OPENREYNOLDS_PROVIDER", "reynolds")
    monkeypatch.setenv("OPENREYNOLDS_CONTEXT_WINDOW", "150000")
    assert Config.load().context_window == 150_000


def test_the_provider_and_its_vendor_key_come_from_the_environment(clean_env, monkeypatch):
    monkeypatch.setenv("OPENREYNOLDS_PROVIDER", "zai")
    monkeypatch.setenv("ZAI_API_KEY", "zk")
    cfg = Config.load()
    assert (cfg.provider, cfg.llm_api_key, cfg.model) == ("zai", "zk", "glm-4.6")


def test_the_general_key_name_beats_the_vendor_one(clean_env, monkeypatch):
    monkeypatch.setenv("OPENREYNOLDS_LLM_API_KEY", "general")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "vendor")
    assert Config.load().llm_api_key == "general"


def test_an_older_config_file_still_supplies_the_key(clean_env):
    config_path().write_text(json.dumps({"anthropic_api_key": "old"}), encoding="utf-8")
    cfg = Config.load()
    assert cfg.llm_api_key == "old" and cfg.provider == "anthropic"


def test_a_local_model_needs_no_key(clean_env):
    cfg = Config(foamd_url="https://svc", foamd_api_key="k", provider="ollama")
    assert cfg.missing() == []


def test_the_missing_key_is_named_in_the_vendors_words(clean_env):
    assert Config(foamd_url="u", foamd_api_key="k", provider="openai").missing() == ["OPENAI_API_KEY"]
    assert Config(foamd_url="u", foamd_api_key="k", provider="deepseek").missing() == ["DEEPSEEK_API_KEY"]


def test_reynolds_needs_only_the_service_key(clean_env):
    assert Config(foamd_url="https://svc", foamd_api_key="k", provider="reynolds").missing() == []
    assert Config(foamd_url="https://svc", provider="reynolds").missing() == ["FOAMD_API_KEY"]


def test_one_model_leaves_no_call_that_is_not_the_main_loops(clean_env, monkeypatch):
    """Measuring one model took five settings set apart -- the side chat, the CAD desk,
    its reviewer, the answer reviewers, the fallback chain -- and a run that listed
    them would quietly have measured two the day a sixth helper arrived.
    A review asked for in the same environment is still no review."""
    from openreynolds.llm import fallback_models

    assert fallback_models(Config()), "the default has a chain to turn off"
    monkeypatch.setenv("OPENREYNOLDS_SINGLE_MODEL", "1")
    monkeypatch.setenv("OPENREYNOLDS_RESULT_REVIEW", "1")

    cfg = Config.load()

    assert cfg.single_model
    assert (cfg.desk, cfg.mesh_tool, cfg.cad_review, cfg.result_review) == (False,) * 4
    assert fallback_models(cfg) == ()
