import logging
from dotenv import load_dotenv
from DataClasses import mode, labeled_data, unlabeled_data, output_filter
from DataProcessor import (
    get_labeled_data,
    get_unlabeled_data,
    tensor_to_dataframe,
    convert_data
)
from ModelHandler import ModelHandler
from DataLoader import (
    load_mode_setting,
    load_data_settings,
    load_data,
    load_ai_model_settings,
    load_train_settings,
    load_test_settings,
    load_predict_settings,
    load_output_filter
)
from DataWriter import save_data
logger = logging.getLogger(__name__)


def train(modelHandler: ModelHandler, data: labeled_data):
    logger.info("started training")

    train_setup = load_train_settings()
    modelHandler.train(
        train_setup,
        data.get_input_tensor(),
        data.get_label_tensor()
    )


def test(
    modelHandler: ModelHandler,
    data: labeled_data,
    filter: output_filter
):
    logger.info("started testing")

    test_setup = load_test_settings()
    modelHandler.test(
        test_setup.test_mode,
        data.get_input_tensor(),
        data.get_label_tensor(),
        test_setup.color_mode,
        filter
    )


def predict(
    modelHandler: ModelHandler,
    data: unlabeled_data,
    filter: output_filter
):
    logger.info("started predicting")

    predict_setup = load_predict_settings()
    pred = modelHandler.predict(
        predict_setup.steps,
        data.get_input_tensor()[-1]
    )
    if predict_setup.path != "":
        df = tensor_to_dataframe(pred, filter)
        save_data(df, predict_setup.path)


if __name__ == '__main__':
    load_dotenv()

    mode_setting = load_mode_setting()
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        level=mode_setting.get_logging_mode()
    )

    data_setting = load_data_settings()
    seq_len = data_setting.seq_length

    logger.info("started loading data")
    data = load_data(data_setting)
    logger.info("loaded data")
    logger.info("started converting data")
    conv_data = convert_data(
        data,
        data_setting.data_structure,
        data_setting.target_structure
    )
    logger.info("converted data")

    logger.info("initializing model")
    model_setting = load_ai_model_settings()
    modelHandler = ModelHandler(model_setting)
    logger.info("initialized model")

    match mode_setting.get_ai_mode():
        case mode.TRAINING:
            conv_data = get_labeled_data(conv_data, seq_len)
            train(modelHandler, conv_data)
        case mode.TESTING:
            if isinstance(conv_data, list):
                if len(conv_data) > 1:
                    logger.info(
                        "Can not test on multiple files. " +
                        "Chose the first file to test on.")
                conv_data = conv_data[0]
            out_filter = load_output_filter()
            out_filter.setup_filter(conv_data)
            conv_data = get_labeled_data(conv_data, seq_len)
            test(modelHandler, conv_data, out_filter)
        case mode.PREDICTING:
            if isinstance(conv_data, list):
                conv_data = conv_data[0]
                logger.info(
                    "Can not predict  on multiple files. " +
                    "Chose the first file to predict on.")
            out_filter = load_output_filter()
            out_filter.setup_filter(conv_data)
            conv_data = get_unlabeled_data(conv_data, seq_len)
            predict(modelHandler, conv_data, out_filter)
            # TODO: prediction should be converted back?

# TODO: auto detect cpu or cuda
# on load weights: if device == cpu map_location = torch.device('cpu')