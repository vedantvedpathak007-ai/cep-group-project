import os
import yaml

def load_config(config_path="config.yaml"):
    """Loads configuration from YAML file."""
    if not os.path.exists(config_path):
        project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        config_path = os.path.join(project_root, "config.yaml")
        
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config

def get_project_root():
    """Returns project root directory."""
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
