import subprocess
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from open_skydive.settings import Settings, SettingsError, Timings

REQUIRED_ENV_NAMES = ("OPENAI_BASE_URL", "OPENAI_API_KEY", "OPENAI_MODEL")
OPTIONAL_ENV_NAMES = (
    "OPENAI_MODEL_PARAMS",
    "COMPACT_TOKENS",
    "KEEP_TURNS",
    "MODEL_RETRIES",
    "MAX_MODEL_CALLS",
    "LOOKAHEAD_STEPS",
    "DEXTER_SERVER_URL",
    "DEXTER_POINTER_TIMEOUT_S",
    "DEXTER_IDLE_TIMEOUT_S",
    "WAIT_STILL_S",
    "DEXTER_POINTER_RETRIES",
    "DEXTER_IDLE_REPLAYS",
    "DEXTER_API_KEY",
    "SPEECH_BACKEND",
    "SPEECH_MODEL",
    "LISTEN_SHORTCUT",
    "SNAPSHOT_INTERVAL_MS",
    "PAUSE_SNAPSHOT_MS",
    "END_PAUSE_MS",
    "OBSERVE_WAIT_MS",
    "SESSIONS_DIR",
    "SESSION_IDLE_S",
)
ENV_EXAMPLE = Path(__file__).parents[1] / ".env.example"
TIMING_ENV = {
    "SNAPSHOT_INTERVAL_MS": "300",
    "PAUSE_SNAPSHOT_MS": "90",
    "END_PAUSE_MS": "700",
    "OBSERVE_WAIT_MS": "50",
}
SESSION_ENV = {"SESSIONS_DIR": "tmp/sessions", "SESSION_IDLE_S": "300"}
SECRET = "sk-test-secret-value"


@pytest.fixture
def clean_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> pytest.MonkeyPatch:
    for name in (*REQUIRED_ENV_NAMES, *OPTIONAL_ENV_NAMES):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)
    return monkeypatch


@pytest.fixture
def valid_env(clean_env: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    clean_env.setenv("OPENAI_BASE_URL", "https://api.example.com/v1")
    clean_env.setenv("OPENAI_API_KEY", SECRET)
    clean_env.setenv("OPENAI_MODEL", "gpt-test")
    clean_env.setenv("OPENAI_MODEL_PARAMS", "{}")
    clean_env.setenv("DEXTER_SERVER_URL", "ws://127.0.0.1:8765/ws")
    clean_env.setenv("SPEECH_MODEL", "mlx-community/parakeet-tdt-0.6b-v2")
    clean_env.setenv("LISTEN_SHORTCUT", "alt_r")
    for name, value in {**TIMING_ENV, **SESSION_ENV}.items():
        clean_env.setenv(name, value)
    return clean_env


def test_load_reads_every_field(valid_env: pytest.MonkeyPatch):
    valid_env.setenv("DEXTER_API_KEY", "dexter-key")

    settings = Settings.load()

    assert settings.openai_base_url == "https://api.example.com/v1"
    assert settings.openai_api_key.get_secret_value() == SECRET
    assert settings.openai_model == "gpt-test"
    assert settings.openai_model_params == {}
    assert settings.dexter_server_url == "ws://127.0.0.1:8765/ws"
    assert settings.dexter_pointer_timeout_s == 2.0
    assert settings.dexter_idle_timeout_s == 0.5
    assert settings.dexter_pointer_retries == 4
    assert settings.dexter_idle_replays == 3
    assert settings.dexter_api_key is not None
    assert settings.dexter_api_key.get_secret_value() == "dexter-key"
    assert settings.speech_backend == "parakeet"
    assert settings.speech_model == "mlx-community/parakeet-tdt-0.6b-v2"
    assert settings.listen_shortcut == "alt_r"


def test_the_retry_setting_has_the_example_value(valid_env: pytest.MonkeyPatch):
    assert Settings.load().model_retries == 2


def test_the_retry_setting_is_read(valid_env: pytest.MonkeyPatch):
    valid_env.setenv("MODEL_RETRIES", "0")

    assert Settings.load().model_retries == 0


def test_a_negative_retry_count_is_rejected(valid_env: pytest.MonkeyPatch):
    valid_env.setenv("MODEL_RETRIES", "-1")

    with pytest.raises(SettingsError, match="model_retries"):
        Settings.load()


def test_model_calls_default_to_two(valid_env: pytest.MonkeyPatch):
    assert Settings.load().max_model_calls == 2


def test_zero_model_calls_are_rejected(valid_env: pytest.MonkeyPatch):
    valid_env.setenv("MAX_MODEL_CALLS", "0")

    with pytest.raises(SettingsError, match="max_model_calls"):
        Settings.load()


def test_timings_carry_every_timing_value(valid_env: pytest.MonkeyPatch):
    timings = Settings.load().timings

    assert timings == Timings(
        snapshot_interval_ms=300,
        pause_snapshot_ms=90,
        end_pause_ms=700,
        observe_wait_ms=50,
    )


def test_a_zero_timing_is_rejected(valid_env: pytest.MonkeyPatch):
    valid_env.setenv("OBSERVE_WAIT_MS", "0")

    with pytest.raises(SettingsError, match="observe_wait_ms"):
        Settings.load()


def test_pauses_out_of_order_are_rejected(valid_env: pytest.MonkeyPatch):
    valid_env.setenv("PAUSE_SNAPSHOT_MS", "800")

    with pytest.raises(SettingsError, match="must rise in this order"):
        Settings.load()


@pytest.mark.parametrize("value", [None, ""])
def test_no_dexter_url_starts_without_dexter(valid_env: pytest.MonkeyPatch, value):
    if value is None:
        valid_env.delenv("DEXTER_SERVER_URL")
    else:
        valid_env.setenv("DEXTER_SERVER_URL", value)

    settings = Settings.load()

    assert settings.dexter_server_url is None
    assert settings.dexter_address is None


def test_a_set_dexter_url_gives_its_address(valid_env: pytest.MonkeyPatch):
    valid_env.setenv("DEXTER_SERVER_URL", "https://api.steelmanlabs.com")
    valid_env.setenv("DEXTER_API_KEY", "dexter-key")

    address = Settings.load().dexter_address

    assert (address.url, address.key, address.hosted) == (
        "https://api.steelmanlabs.com",
        "dexter-key",
        True,
    )


def test_blank_dexter_key_is_none(valid_env: pytest.MonkeyPatch):
    valid_env.setenv("DEXTER_API_KEY", "")

    assert Settings.load().dexter_api_key is None


def test_nested_model_params_keep_their_types(valid_env: pytest.MonkeyPatch):
    valid_env.setenv(
        "OPENAI_MODEL_PARAMS",
        '{"temperature": 0.2, "max_tokens": 64, "stop": ["a", "b"],'
        ' "extra_body": {"think": false, "limits": {"n": 3}}}',
    )

    params = Settings.load().openai_model_params

    assert params == {
        "temperature": 0.2,
        "max_tokens": 64,
        "stop": ["a", "b"],
        "extra_body": {"think": False, "limits": {"n": 3}},
    }
    assert isinstance(params["max_tokens"], int)
    assert params["extra_body"]["think"] is False


def test_dotenv_file_in_working_directory_is_read(clean_env: pytest.MonkeyPatch, tmp_path: Path):
    (tmp_path / ".env").write_text(
        "OPENAI_BASE_URL=http://localhost:11434/v1\n"
        f"OPENAI_API_KEY={SECRET}\n"
        "OPENAI_MODEL=local\n"
        'OPENAI_MODEL_PARAMS={"temperature": 0}\n'
        "DEXTER_SERVER_URL=wss://dexter.example.com/ws\n"
        "DEXTER_API_KEY=\n"
        "SPEECH_MODEL=mlx-community/parakeet-tdt-0.6b-v2\n"
        "LISTEN_SHORTCUT=alt_r\n"
        + "".join(f"{name}={value}\n" for name, value in {**TIMING_ENV, **SESSION_ENV}.items())
    )

    settings = Settings.load()

    assert settings.openai_model == "local"
    assert settings.openai_model_params == {"temperature": 0}
    assert settings.dexter_api_key is None


def test_process_environment_overrides_dotenv(valid_env: pytest.MonkeyPatch, tmp_path: Path):
    (tmp_path / ".env").write_text("OPENAI_MODEL=from-file\n")

    assert Settings.load().openai_model == "gpt-test"


def test_import_reads_no_environment(clean_env: pytest.MonkeyPatch, tmp_path: Path):
    (tmp_path / ".env").write_text("OPENAI_API_KEY=should-not-be-read\n")
    code = (
        "import open_skydive.settings as s\n"
        "print(s.Settings.model_fields['openai_api_key'].is_required())\n"
    )

    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )

    assert result.stdout.strip() == "True"


def test_settings_are_frozen(valid_env: pytest.MonkeyPatch):
    settings = Settings.load()

    with pytest.raises(ValidationError):
        settings.openai_model = "other"


@pytest.mark.parametrize("name", REQUIRED_ENV_NAMES)
def test_the_endpoint_key_and_model_are_required(valid_env: pytest.MonkeyPatch, name: str):
    valid_env.delenv(name)

    with pytest.raises(SettingsError, match=name.lower()):
        Settings.load()


def test_code_defaults_match_the_env_example(clean_env: pytest.MonkeyPatch, tmp_path: Path):
    for name in REQUIRED_ENV_NAMES:
        clean_env.setenv(name, "https://api.example.com/v1" if name == "OPENAI_BASE_URL" else "x")
    defaults = Settings.load()
    (tmp_path / ".env").write_text(ENV_EXAMPLE.read_text())

    from_example = Settings.load()

    assert from_example == defaults


def test_every_optional_setting_has_a_code_default():
    required = {name for name, field in Settings.model_fields.items() if field.is_required()}

    assert required == {name.lower() for name in REQUIRED_ENV_NAMES}
    assert {name.lower() for name in OPTIONAL_ENV_NAMES} == set(Settings.model_fields) - required


@pytest.mark.parametrize("reserved", ["model", "input", "store", "include", "text"])
def test_reserved_model_params_are_rejected(valid_env: pytest.MonkeyPatch, reserved: str):
    valid_env.setenv("OPENAI_MODEL_PARAMS", f'{{"{reserved}": "x"}}')

    with pytest.raises(SettingsError, match=reserved):
        Settings.load()


@pytest.mark.parametrize("text", ["[]", '"text"', "3", "not json", "{"])
def test_model_params_must_be_a_json_object(valid_env: pytest.MonkeyPatch, text: str):
    valid_env.setenv("OPENAI_MODEL_PARAMS", text)

    with pytest.raises(SettingsError, match="openai_model_params"):
        Settings.load()


@pytest.mark.parametrize(
    "url",
    ["ws://example.com/v1", "ftp://example.com", "example.com/v1", "http://", "https:///v1", ""],
)
def test_invalid_openai_base_url_is_rejected(valid_env: pytest.MonkeyPatch, url: str):
    valid_env.setenv("OPENAI_BASE_URL", url)

    with pytest.raises(SettingsError, match="openai_base_url"):
        Settings.load()


@pytest.mark.parametrize(
    "url", ["http://127.0.0.1:8765/ws", "127.0.0.1:8765", "ws://", "wss:///ws"]
)
def test_invalid_dexter_server_url_is_rejected(valid_env: pytest.MonkeyPatch, url: str):
    valid_env.setenv("DEXTER_SERVER_URL", url)

    with pytest.raises(SettingsError, match="dexter_server_url"):
        Settings.load()


def test_blank_listen_shortcut_is_rejected(valid_env: pytest.MonkeyPatch):
    valid_env.setenv("LISTEN_SHORTCUT", "  ")

    with pytest.raises(SettingsError, match="listen_shortcut"):
        Settings.load()


def test_errors_never_contain_secret_values(valid_env: pytest.MonkeyPatch):
    valid_env.setenv("DEXTER_API_KEY", "dexter-secret-value")
    valid_env.setenv("OPENAI_BASE_URL", f"ftp://user:{SECRET}@example.com")
    valid_env.setenv("OPENAI_MODEL_PARAMS", f'{{"model": "{SECRET}"}}')
    valid_env.setenv("DEXTER_SERVER_URL", "http://dexter-secret-value@host")

    with pytest.raises(SettingsError) as error:
        Settings.load()

    assert SECRET not in str(error.value)
    assert "dexter-secret-value" not in str(error.value)


def test_representation_hides_secrets(valid_env: pytest.MonkeyPatch):
    valid_env.setenv("DEXTER_API_KEY", "dexter-secret-value")

    text = repr(Settings.load()) + str(Settings.load())

    assert SECRET not in text
    assert "dexter-secret-value" not in text


@pytest.mark.parametrize(
    "url", ["ws://127.0.0.1:8765/ws", "wss://dexter.example.com/ws", "https://api.steelmanlabs.com"]
)
def test_dexter_address_schemes_that_dexter_accepts_are_accepted(
    valid_env: pytest.MonkeyPatch, url: str
):
    valid_env.setenv("DEXTER_SERVER_URL", url)
    valid_env.setenv("DEXTER_API_KEY", "dexter-key")

    assert Settings.load().dexter_server_url == url


def test_https_dexter_address_without_key_is_rejected(valid_env: pytest.MonkeyPatch):
    valid_env.setenv("DEXTER_SERVER_URL", "https://api.steelmanlabs.com")

    with pytest.raises(SettingsError, match="dexter_api_key"):
        Settings.load()


def test_a_blank_speech_model_is_rejected(valid_env: pytest.MonkeyPatch):
    valid_env.setenv("SPEECH_MODEL", "  ")

    with pytest.raises(SettingsError, match="speech_model"):
        Settings.load()


def test_the_speech_backend_is_read(valid_env: pytest.MonkeyPatch):
    valid_env.setenv("SPEECH_BACKEND", "gigaam")

    assert Settings.load().speech_backend == "gigaam"


def test_an_unknown_speech_backend_is_rejected(valid_env: pytest.MonkeyPatch):
    valid_env.setenv("SPEECH_BACKEND", "vosk")

    with pytest.raises(SettingsError, match="speech_backend"):
        Settings.load()


def test_an_unset_speech_model_uses_the_default(valid_env: pytest.MonkeyPatch):
    valid_env.delenv("SPEECH_MODEL")

    assert Settings.load().speech_model == "mlx-community/parakeet-tdt-0.6b-v2"


def test_pointer_timeout_is_configurable_and_positive(valid_env):
    valid_env.setenv("DEXTER_POINTER_TIMEOUT_S", "0.75")
    assert Settings.load().dexter_pointer_timeout_s == 0.75
    valid_env.setenv("DEXTER_POINTER_TIMEOUT_S", "0")
    with pytest.raises(SettingsError, match="dexter_pointer_timeout_s"):
        Settings.load()


def test_idle_timeout_is_configurable_and_positive(valid_env):
    valid_env.setenv("DEXTER_IDLE_TIMEOUT_S", "0.5")
    assert Settings.load().dexter_idle_timeout_s == 0.5
    valid_env.setenv("DEXTER_IDLE_TIMEOUT_S", "0")
    with pytest.raises(SettingsError, match="dexter_idle_timeout_s"):
        Settings.load()


def test_the_idle_timeout_must_fit_in_the_pointer_timeout(valid_env):
    valid_env.setenv("DEXTER_POINTER_TIMEOUT_S", "2")
    valid_env.setenv("DEXTER_IDLE_TIMEOUT_S", "2.5")
    with pytest.raises(SettingsError, match="dexter_idle_timeout_s must be at most dexter_pointer_timeout_s"):
        Settings.load()
