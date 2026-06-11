import pandas as pd
import numpy as np
import torch
from DataClasses import labeled_data, unlabeled_data, structure, output_filter
import logging
logger = logging.getLogger(__name__)


def get_labeled_data(
        dataFrame: pd.DataFrame | list[pd.DataFrame],
        seq_len: int
) -> labeled_data:
    xs, ys = [], []

    if not isinstance(dataFrame, list):
        li = list()
        li.append(dataFrame)
        dataFrame = li

    for df in dataFrame:
        data = data_to_ndarray(df)
        for i in range(len(data) - seq_len):
            x = data[i:i+seq_len]  # Sequence of length `seq_length`
            y = data[i+seq_len]  # Label is the next value
            xs.append(x)
            ys.append(y)

    labeledData = labeled_data(
        input=[[[]]],
        label=[[]]
    )
    labeledData.set_input_tensor(torch.tensor(np.array(xs)))
    labeledData.set_label_tensor(torch.tensor(np.array(ys)))
    return labeledData


def get_unlabeled_data(
    dataFrame: pd.DataFrame | list[pd.DataFrame],
    seq_len: int
) -> unlabeled_data:
    xs = []

    if not isinstance(dataFrame, list):
        li = list()
        li.append(dataFrame)
        dataFrame = li

    for df in dataFrame:
        data = data_to_ndarray(df)
        for i in range(len(data) - seq_len + 1):
            x = data[i:i+seq_len]  # Sequence of length `seq_length`
            xs.append(x)

    unlabeledData = unlabeled_data(
        input=[[[]]]
    )
    unlabeledData.set_input_tensor(torch.tensor(np.array(xs)))
    return unlabeledData


def data_to_ndarray(df: pd.DataFrame) -> np.ndarray:
    data = np.array(df.values)
    return data


def tensor_to_dataframe(
    tensor: torch.Tensor,
    filter: output_filter
) -> pd.DataFrame:
    df = pd.DataFrame()
    temp_df = pd.DataFrame(tensor.numpy())
    for i in filter.display_idx:
        key = filter.column_names[i]
        df[key] = temp_df[i]
    return df


def filter_and_sort_data(
    df: pd.DataFrame,
    remove_keys: list[str],
    conversion_dict: dict[str, dict[str, float]],
    from_index: int,
    to_index: int
) -> pd.DataFrame:
    keys = df.keys()
    keys = keys.drop(remove_keys).to_list()
    keys.sort()

    new_df = pd.DataFrame()
    for key in keys:
        new_df[key] = df[key][from_index:to_index]

    try:
        with pd.option_context("future.no_silent_downcasting", True):
            new_df = new_df.replace(conversion_dict).infer_objects(copy=False)
    except Exception:
        logger.error(
            "Could not replace values in the dataframe with the given dict: ",
            str(conversion_dict)
        )

    return new_df


def convert_data(
    df_list: list[pd.DataFrame],
    structure: structure,
    target_structure: structure,
    init_values: pd.Series | None = None
) -> list[pd.DataFrame]:
    conv_list: list[pd.DataFrame] = list()
    for df in df_list:
        td = convert_to_total_data(df, structure, init_values)
        ctd = convert_total_data(td, target_structure)
        conv_list.append(ctd)
    return conv_list


def convert_total_data(
    df: pd.DataFrame,
    target_structure: structure
) -> pd.DataFrame:
    match target_structure:
        case structure.TOTAL:
            return df
        case structure.TOTAL_INCREASE:
            df = df.diff()
            df = df.replace([float('inf'), -float('inf')], float('nan'))
            df = df.fillna(0)
            return df
        case structure.FACTOR_INCREASE:
            df = df / df.shift(1)
            df = df.replace([float('inf'), -float('inf')], float('nan'))
            df = df.fillna(0)
            return df
        case structure.PERCENT_INCREASE:
            df = df.pct_change()
            df = df.replace([float('inf'), -float('inf')], float('nan'))
            df = df.fillna(0)
            return df


def convert_to_total_data(
    df: pd.DataFrame,
    structure: structure,
    init_values: pd.Series | None,
) -> pd.DataFrame:

    match structure:
        case structure.TOTAL:
            return df
        case structure.TOTAL_INCREASE:
            df = df.cumsum()
            return df
        case structure.FACTOR_INCREASE:
            if init_values is None:
                logger.error(
                    "could not convert from FACTOR_INCREASE to TOTAL, "
                    "missing value: init_values"
                )
                return df
            df.iloc[0] = 1.0
            return df.cumprod() * init_values
        case structure.PERCENT_INCREASE:
            if init_values is None:
                logger.error(
                    "could not convert from PERCENT_INCREASE to TOTAL, "
                    "missing value: init_values"
                )
                return df
            adjusted_df = 1 + df
            adjusted_df.iloc[0] = 1.0
            return adjusted_df.cumprod() * init_values
