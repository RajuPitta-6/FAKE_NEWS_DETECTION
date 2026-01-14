import os
import yaml

def load_config():
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    config_file = os.path.join(BASE_DIR, "config", "config.yaml")

    if not os.path.exists(config_file):
        raise FileNotFoundError("Config file not found.")

    with open(config_file, "r") as f:
        return yaml.safe_load(f)