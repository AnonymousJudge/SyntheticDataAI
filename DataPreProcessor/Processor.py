import pandas
import logging
import numpy as np
logger = logging.getLogger(__name__)


def filter_data(data: pandas.DataFrame, remove_keys: list[str]) -> pandas.DataFrame:
    keys = data.keys()
    keys = keys.drop(remove_keys).to_list()
    new_df = pandas.DataFrame()
    for key in keys:
        new_df[key] = data[key]
    return new_df


def replace_data(data: pandas.DataFrame, conversion_dict: dict[str, dict[str, float]]) -> pandas.DataFrame:
    try:
        with pandas.option_context("future.no_silent_downcasting", True):
            data = data.replace(conversion_dict).infer_objects(copy=False)
    except Exception:
        logger.error(
            "Could not replace values in the dataframe with the given dict: ",
            str(conversion_dict)
        )
    return data


def get_feature_ranges(x: np.ndarray) -> list[tuple[float, float]]:
    """
    Returns a list of (min, max) for each feature (column) in the input array.

    Parameters:
        x (np.ndarray): Input array of shape (n_samples, n_features)

    Returns:
        List[Tuple[float, float]]: Min and max per feature
    """
    if x.ndim != 2:
        raise ValueError("Input must be a 2D array (n_samples, n_features)")

    return [(
        float(np.min(x[:, i])),
        float(np.max(x[:, i]))
    ) for i in range(x.shape[1])]


def normalize_features(
    x: np.ndarray,
    feature_ranges: list[tuple[float, float]]
) -> np.ndarray:
    """
    Normalize features to [0, 1], safely handling features where min == max.

    Parameters:
        x (np.ndarray): Input array of shape (n_samples, n_features)
        feature_ranges (list of tuples): List of (min, max) for each feature

    Returns:
        np.ndarray: Normalized array of same shape as x
    """
    x = x.astype(np.float64)  # safer precision

    x_norm = np.empty_like(x, dtype=np.float64)

    for i, (min_val, max_val) in enumerate(feature_ranges):
        denom = max_val - min_val
        if denom == 0:
            x_norm[:, i] = 0.0
        else:
            x_norm[:, i] = (x[:, i] - min_val) / denom

    return x_norm.astype(np.float32)  # convert back if needed


def denormalize_features(
    x_norm: np.ndarray,
    feature_ranges: list[tuple[float, float]]
) -> np.ndarray:
    """
    Denormalize features from [0, 1], safely handling features where min==max.

    Parameters:
        x_norm (np.ndarray): Normalized array of shape (n_samples, n_features)
        feature_ranges (list of tuples): List of (min, max) for each feature

    Returns:
        np.ndarray: Denormalized array of same shape as x_norm
    """
    x_norm = x_norm.astype(np.float64)  # safer precision

    x_denorm = np.empty_like(x_norm, dtype=np.float64)

    for i, (min_val, max_val) in enumerate(feature_ranges):
        denom = max_val - min_val
        if denom == 0:
            x_denorm[:, i] = min_val
        else:
            # Use np.clip or np.where to avoid overflow
            x_denorm[:, i] = np.clip(x_norm[:, i], 0, 1) * denom + min_val

    return x_denorm.astype(np.float32)


def scale_data(data: pandas.DataFrame) -> tuple[pandas.DataFrame, list[tuple[float, float]]]:
    features_r = get_feature_ranges(data.to_numpy())
    feature = normalize_features(data.to_numpy(), features_r)
    scaled = pandas.DataFrame(feature, columns=data.columns)
    return scaled, features_r


def split_data(
        data: pandas.DataFrame,
        indexes: list[int],
        length: int
) -> list[pandas.DataFrame]:
    split_data = list()
    for index in indexes:
        split = data[index: index + length]
        split_data.append(split)

    if len(split_data) == 0:
        split_data.append(data)

    return split_data
