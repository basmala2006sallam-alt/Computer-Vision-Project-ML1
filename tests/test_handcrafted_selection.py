import json
from dataclasses import asdict

import pytest

from src import finalize_handcrafted_dataset
from src.handcrafted_pipeline import PreprocessingConfig


@pytest.mark.parametrize(
    ("config", "relative_directory"),
    [
        (PreprocessingConfig(), "features/handcrafted_baseline"),
        (
            PreprocessingConfig(size=64, filter_type="gaussian"),
            "features/preprocessing_experiments/size64_filter_gaussian_contrast_none_norm0",
        ),
    ],
)
def test_legacy_selection_uses_the_current_project_root(
    tmp_path, monkeypatch, config, relative_directory
):
    source_directory = tmp_path / relative_directory
    source_directory.mkdir(parents=True)
    (source_directory / "configuration.json").write_text(
        json.dumps(asdict(config)), encoding="utf-8"
    )
    selection_file = tmp_path / "best_preprocessing.json"
    selection_file.write_text(
        json.dumps(
            {
                "configuration": asdict(config),
                "feature_directory": r"Z:\previous-project\old-cache",
                "validation_accuracy_percent": 12.0,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(finalize_handcrafted_dataset, "ROOT", tmp_path)
    monkeypatch.setattr(finalize_handcrafted_dataset, "SELECTION_FILE", selection_file)

    loaded_config, loaded_directory, selection = (
        finalize_handcrafted_dataset.load_selected_configuration()
    )

    assert loaded_config == config
    assert loaded_directory == source_directory
    assert selection["feature_directory"] == relative_directory
    assert selection["validation_accuracy_percent"] == 12.0
