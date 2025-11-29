import yaml

def load_config(config_path="config.yaml"):
    """
    Loads the YAML configuration file.
    """
    try:
        with open(config_path, 'r') as file:
            config = yaml.safe_load(file)
        return config
    except FileNotFoundError:
        print(f"Error: The configuration file {config_path} was not found.")
        return None
    except Exception as e:
        print(f"Error loading configuration: {e}")
        return None