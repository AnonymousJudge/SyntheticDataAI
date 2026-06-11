from pydantic import BaseModel
import logging
logger = logging.getLogger(__name__)


class mode_setup(BaseModel):
    logging_mode: str

    def get_logging_mode(self):
        if self.logging_mode.lower() in ['d', 'debug']:
            return logging.DEBUG
        if self.logging_mode.lower() in ['i', 'info']:
            return logging.INFO
        if self.logging_mode.lower() in ['w', 'warn', 'warning']:
            return logging.WARNING
        if self.logging_mode.lower() in ['e', 'error']:
            return logging.ERROR
        if self.logging_mode.lower() in ['c', 'critical']:
            return logging.CRITICAL
        return logging.NOTSET


class data_loader_settings(BaseModel):
    path: str


class data_processor_settings(BaseModel):
    remove_keys: list[str]
    conversion_dict: dict[str, dict[str, float]]
    starting_indexes: list[int]
    segment_length: int


class data_writer_settings(BaseModel):
    dir_path: str
    base_file_name: str


class feature_settings(BaseModel):
    path: str
