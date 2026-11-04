from breast_cancer_mlp import config


def test_project_folders_exist_on_a_fresh_clone():
    folders = [
        config.RAW_DATA_DIR,
        config.INTERIM_DATA_DIR,
        config.PROCESSED_DATA_DIR,
        config.EXTERNAL_DATA_DIR,
        config.MODELS_DIR,
        config.FIGURES_DIR,
    ]
    missing = [str(folder) for folder in folders if not folder.is_dir()]
    assert not missing, f"Missing folders: {missing}"
