import pandas
from DataClasses import (
    ai_model,
    structure,
    ai_model_data,
    mode_setup,
    train_setup,
    test_mode,
    color_mode,
    test_setup,
    predict_setup,
    data_loader_settings,
    output_filter
)
from DataProcessor import filter_and_sort_data
import os
import ast
import logging
logger = logging.getLogger(__name__)


def load_data(settings: data_loader_settings) -> list[pandas.DataFrame]:

    path_list: list[str] = list()
    data_list: list[pandas.DataFrame] = list()

    # path is a directory
    if settings.path.find('.') == -1:
        for (dir_path, dir_name, file_names) in os.walk(settings.path):
            for file in file_names:
                if file.endswith(".csv") or file.endswith(".json"):
                    path_list.append(os.path.join(settings.path, file))
    else:
        path_list.append(settings.path)

    for path in path_list:
        try:
            format = path.split('.')[-1]
            match format:
                case 'csv':
                    df = load_from_csv(path)
                case 'json':
                    df = load_from_json(path)
                case _:
                    logger.error("Could not load data from the set path")
                    raise ValueError(f"Unsupported file format: {format}")

            df = filter_and_sort_data(
                df=df,
                remove_keys=settings.remove_keys,
                conversion_dict=settings.conversion_dict,
                from_index=settings.start_index,
                to_index=settings.end_index
            )

            data_list.append(df)
        except Exception as e:
            logger.error("could not load from the following path: " + path)
            logger.error("Reason: " + str(e))

    return data_list


def load_from_csv(path) -> pandas.DataFrame:
    df = pandas.read_csv(path).fillna(0)
    return df


def load_from_json(path) -> pandas.DataFrame:
    raise NotImplementedError("JSON loading not implemented yet")


def load_mode_setting():
    return mode_setup(
        ai_mode=os.getenv("AI_MODE", "pr"),
        logging_mode=os.getenv("LOGGING_MODE", "")
    )


def load_data_settings():
    return data_loader_settings(
        path=os.getenv("DATA_PATH", "data_storage/data.csv"),
        remove_keys=ast.literal_eval(os.getenv("REMOVE_KEYS", "[ ]")),
        conversion_dict=ast.literal_eval(os.getenv("CONVERSION_DICT", "{}")),
        start_index=int(os.getenv("START_INDEX", 0)),
        end_index=int(os.getenv("END_INDEX", 100)),
        data_structure=structure.from_str(
            os.getenv("DATA_STRUCTURE", "TOTAL")
        ),
        target_structure=structure.from_str(
            os.getenv("TARGET_STRUCTURE", "TOTAL")
        ),
        seq_length=int(os.getenv("SEQ_LENGTH", 5))
    )


def load_ai_model_settings():
    return ai_model_data(
        model=ai_model.from_str(os.getenv("MODEL", "RNN")),
        storage_path=os.getenv(
            "STORAGE_PATH",
            f"data_storage/{os.getenv("MODEL", "RNN")}.pt"
        ),
        input_size=int(os.getenv("INPUT_SIZE", 1)),
        hidden_layers=int(os.getenv("HIDDEN_LAYERS", 2)),
        hidden_layer_len=int(os.getenv("HIDDEN_LAYER_LEN", 200)),
        dropout=float(os.getenv("DROPOUT", 0.4)),
        linear_hidden_layers=int(os.getenv("LINEAR_HIDDEN_LAYERS", 2)),
        relu=os.getenv("ReLU", "TRUE").lower() in ['true', 't', '1']
    )


def load_train_settings():
    return train_setup(
        epochs=int(os.getenv("EPOCHS", 100)),
        learn_rate=float(os.getenv("LEARN_RATE", 0.01)),
        loss_function=os.getenv("LOSS_FUNCTION", "MSELoss"),
        optimizer=os.getenv("OPTIMIZER", "Adadelta"),
        log_interval=int(os.getenv("LOGGING_INTERVAL", 10)),
        save_loss=os.getenv("Save_LOSS", ""),
        live_plot=os.getenv("LIVE_PLOT", "TRUE").lower() in ['true', 't', '1'],
        plot_max_y=int(os.getenv("PLOT_MAX_Y", 100))
    )


def load_test_settings():
    return test_setup(
        test_mode=test_mode.from_str(os.getenv("TEST_MODE", "m")),
        color_mode=color_mode.from_str(os.getenv("COLOR_MODE", "b")),
    )


def load_predict_settings():
    return predict_setup(
        steps=int(os.getenv("STEPS", 20)),
        path=os.getenv("SAVE_PATH", "data_storage/prediction.csv")
    )


def load_output_filter():
    return output_filter(
        white_list=ast.literal_eval(os.getenv("WHITE_LIST", "[]")),
        black_list=ast.literal_eval(os.getenv("BLACK_LIST", "[]"))
    )
