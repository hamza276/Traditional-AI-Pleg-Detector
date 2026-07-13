"""Coverage for Stage 5 settings-fallback branches.

``StylometryConfig.__post_init__`` resolves ten scalar fields from injected
(or default) settings by looping over their names and filling in any that are
``None``. The pre-existing env-override test in ``test_settings.py`` only
asserts one of those ten fields (``min_document_tokens``), so the other nine
fallback assignments were never individually verified at the value-assertion
level. This test asserts every field on a fully-omitted ``StylometryConfig``
matches the settings default, and adds a second env-override case for a
different field to further prove the loop truly reads settings.
"""

from __future__ import annotations

from plagiarism_engine.settings import PlagEngineSettings, default_settings
from plagiarism_engine.stage5_stylometry.models import StylometryConfig


def test_stylometry_config_all_scalar_fields_fall_back_to_settings_defaults() -> None:
    stage5 = default_settings.stage5
    assert stage5.target_window_tokens == 300
    assert stage5.window_stride_tokens == 150
    assert stage5.min_window_tokens == 120
    assert stage5.min_document_tokens == 500
    assert stage5.anomaly_threshold == 3.5
    assert stage5.high_anomaly_threshold == 5.0
    assert stage5.min_covariance_windows == 12
    assert stage5.covariance_regularization == 1e-3
    assert stage5.min_feature_confidence == 0.50
    assert stage5.author_match_threshold == 0.75

    config = StylometryConfig()

    assert config.target_window_tokens == 300
    assert config.window_stride_tokens == 150
    assert config.min_window_tokens == 120
    assert config.min_document_tokens == 500
    assert config.anomaly_threshold == 3.5
    assert config.high_anomaly_threshold == 5.0
    assert config.min_covariance_windows == 12
    assert config.covariance_regularization == 1e-3
    assert config.min_feature_confidence == 0.50
    assert config.author_match_threshold == 0.75


def test_stylometry_config_target_window_tokens_env_override_flows_through_fallback(
    monkeypatch,
) -> None:
    monkeypatch.setenv("PLAGENGINE_STAGE5__TARGET_WINDOW_TOKENS", "250")
    fresh = PlagEngineSettings()
    assert fresh.stage5.target_window_tokens == 250

    config = StylometryConfig(stage5_settings=fresh.stage5)
    assert config.target_window_tokens == 250

    # Omitting the injected settings still yields the historical default.
    unaffected = StylometryConfig()
    assert unaffected.target_window_tokens == 300
