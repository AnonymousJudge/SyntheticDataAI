import pandas
import logging
logger = logging.getLogger(__name__)


def save_data(data: pandas.DataFrame, path: str):
    format = path.split('.')[-1]
    match format:
        case 'csv':
            data.to_csv(path, header=True, index=False)
        case 'json':
            data.to_json(path, index=False)
        case _:
            logger.error(
                "Could not save data to the set path,",
                f"unsupported file format: {format}"
            )
            return
    logger.info(f"saved to {path}")
