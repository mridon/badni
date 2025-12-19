from pathlib import Path 


def get_project_root()->Path:
    current_file = Path(__file__)
    for parent in current_file.parents:
        if (parent/"pyproject.toml").exists():
            return parent
    raise FileNotFoundError("Could not find project")


def get_data_dir()->Path:
    return get_project_root()/"data"


def get_outputs_dir()->Path:
    return get_project_root()/"outputs"

