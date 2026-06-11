import pandas
import os
import ast
import csv
from DataClasses import (
    mode_setup,
    data_loader_settings,
    data_processor_settings,
    data_writer_settings,
    feature_settings
)
import logging
logger = logging.getLogger(__name__)


def load_data(settings: data_loader_settings) -> pandas.DataFrame:
    format = settings.path.split('.')[-1]
    match format:
        case 'csv':
            df = load_from_csv(settings.path)
        case 'json':
            df = load_from_json(settings.path)
        case _:
            logger.error("Could not load data from the set path")
            raise ValueError(f"Unsupported file format: {format}")

    return df


def load_from_csv(path) -> pandas.DataFrame:
    df = pandas.read_csv(path).fillna(0)
    return df


def load_from_json(path) -> pandas.DataFrame:
    raise NotImplementedError("JSON loading not implemented yet")


def load_mode_setting():
    return mode_setup(
        logging_mode=os.getenv("LOGGING_MODE", "")
    )


def load_data_settings():
    return data_loader_settings(
        path=os.getenv("LOAD_PATH", "data_storage/data.csv")
    )


def load_processor_setting():
    return data_processor_settings(
        remove_keys=ast.literal_eval(os.getenv("REMOVE_KEYS", "[ ]")),
        conversion_dict=ast.literal_eval(os.getenv("CONVERSION_DICT", "{}")),
        starting_indexes=ast.literal_eval(os.getenv("STARTING_INDEXES", "[0]")),
        segment_length=int(os.getenv("SEGMENT_LENGTH", 120))
    )


def load_writer_settings():
    return data_writer_settings(
        dir_path=os.getenv("WRITE_PATH", "data_storage/"),
        base_file_name=os.getenv("FILE_NAMES", "processed_data")
    )


def save_data(settings: data_writer_settings, data: list[pandas.DataFrame]):
    for i in range(len(data)):
        data[i].to_csv(
            settings.dir_path +
            settings.base_file_name +
            "_" + str(i + 1) +
            ".csv",
            index=False
        )


def load_feature_settings() -> feature_settings:
    return feature_settings(
        path=os.getenv("FEATURE_PATH", "data_storage/features.csv")
    )


def load_features(settings: feature_settings) -> list[tuple[float, float]]:
    # TODO
    return list()


def save_features(settings: feature_settings, features: list[tuple[float, float]]):
    with open(settings.path, "w", newline='') as file:
        writer = csv.writer(file)
        for tup in features:
            writer.writerow(tup)
