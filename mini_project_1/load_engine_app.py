import json
import urllib.parse

from sqlalchemy import create_engine


def load_engine(config_file: str):
    with open(config_file, "r") as f:
        db_config = json.load(f)["database"]

    user = db_config["user"]
    password = urllib.parse.quote_plus(db_config["password"])
    host = db_config["host"]
    port = db_config["port"]
    database = db_config["db"]

    connection_string = f"mysql+pymysql://{user}:{password}@{host}:{port}/{database}"
    engine = create_engine(connection_string)
    return engine


if __name__ == "__main__":
    print(load_engine("config.json"))
