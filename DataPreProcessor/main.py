import logging
from dotenv import load_dotenv
from StorageHandler import (
    load_mode_setting,
    load_data_settings,
    load_data,
    load_processor_setting,
    load_writer_settings,
    save_data,
    load_feature_settings,
    save_features
)
from Processor import (
    filter_data,
    replace_data,
    scale_data,
    split_data,
)
logger = logging.getLogger(__name__)


if __name__ == '__main__':
    load_dotenv()

    mode_setting = load_mode_setting()
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        level=mode_setting.get_logging_mode()
    )
    data_settings = load_data_settings()
    processor_settings = load_processor_setting()
    writer_settings = load_writer_settings()
    feature_settings = load_feature_settings()

    logger.info("started loading data")
    data = load_data(data_settings)
    logger.info("loaded data")

    logger.info("started processing data")
    data = filter_data(data, processor_settings.remove_keys)
    data = replace_data(data, processor_settings.conversion_dict)
    data, features = scale_data(data)
    save_features(feature_settings, features)
    p_data = split_data(
        data,
        processor_settings.starting_indexes,
        processor_settings.segment_length
    )
    logger.info("processed data")

    logger.info("started saving data")
    save_data(writer_settings, p_data)
    logger.info("saved data")
