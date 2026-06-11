import json
from glob import glob

import pandas as pd

from load_engine_app import load_engine

CONFIG_PATH = "config.json"


def load_data():
    with open(CONFIG_PATH, "r") as f:
        config = json.load(f)

    files = glob(f"{config['dataset']['path']}/{config['dataset']['file_type']}")

    engine = load_engine(CONFIG_PATH)

    for file in files:
        file_name = file.split("/")[-1]
        table_name = file_name.split(".")[0]
        ext = file_name.split(".")[-1]
        if file.split(".")[-1] == "csv":
            df = pd.read_csv(file)
        else:
            df = pd.read_json(file)

        try:
            df.to_sql(
                name=table_name,
                con=engine,
                index=False,
                chunksize=1000,
                if_exists="append",
            )
            print(f"Loaded data for Table {table_name}")
        except Exception as e:
            print(f"{file} failed with reason: {str(e)}")


if __name__ == "__main__":
    load_data()
