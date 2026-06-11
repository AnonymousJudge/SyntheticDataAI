from pydantic import BaseModel
from enum import Enum
from typing import List
import torch
import torch.nn as nn
import torch.optim as optim
import logging
import pandas as pd
logger = logging.getLogger(__name__)


class ai_model(Enum):
    RNN = "RNN"
    LSTM = "LSTM"

    @staticmethod
    def from_str(value: str):
        if value.lower() in ['rnn', 'recurrent neural network']:
            return ai_model.RNN
        if value.lower() in [
            'lstm',
            'long short-term memory',
            'long short term memory'
        ]:
            return ai_model.LSTM
        logger.error(
            f"Unknown ai model: {value}!",
            ", changed to RNN"
        )
        return ai_model.RNN


class mode(Enum):
    TRAINING = "TRAINING"
    TESTING = "TESTING"
    PREDICTING = "PREDICTING"

    @staticmethod
    def from_str(value: str):
        if value.lower() in ['tr', 'training']:
            return mode.TRAINING
        if value.lower() in ['te', 'testing']:
            return mode.TESTING
        if value.lower() in ['pr', 'predicting']:
            return mode.PREDICTING
        logger.error(
            f"Unknown ai mode: {value}!",
            ", changed to  default: PREDICTING"
        )
        return mode.PREDICTING


class structure(Enum):
    TOTAL = "TOTAL"
    TOTAL_INCREASE = "TOTAL_INCREASE"
    FACTOR_INCREASE = "FACTOR_INCREASE"
    PERCENT_INCREASE = "PERCENT_INCREASE"

    @staticmethod
    def from_str(value: str):
        if value.lower() in ['t', 'total']:
            return structure.TOTAL
        if value.lower() in ['ti', 'total_increase']:
            return structure.TOTAL_INCREASE
        if value.lower() in ['fi', 'factor_increase']:
            return structure.FACTOR_INCREASE
        if value.lower() in ['pi', 'percent_increase']:
            return structure.PERCENT_INCREASE
        logger.error(
            f"Unknown data structure: {value}!",
            ", changed to  default: TOTAL"
        )
        return structure.TOTAL


class test_mode(Enum):
    SINGLE = "SINGLE"
    MULTIPLE = "MULTIPLE"
    SINvsMUL = "SINvsMUL"

    @staticmethod
    def from_str(value: str):
        if value.lower() in ['s', 'single']:
            return test_mode.SINGLE
        if value.lower() in ['m', 'multiple']:
            return test_mode.MULTIPLE
        if value.lower() in ['svm', 'sinvsmul']:
            return test_mode.SINvsMUL
        logger.error(
            f"Unknown test mode: {value}!",
            ", changed to default: SINGLE"
        )
        return test_mode.SINGLE


class color_mode(Enum):
    BINARY = "BINARY"
    RANDOM_TRANSPARENT = "RANDOM_TRANSPARENT"
    RANDOM_FULL = "RANDOM_FULL"

    @staticmethod
    def from_str(value: str):
        if value.lower() in ['b', 'binary']:
            return color_mode.BINARY
        if value.lower() in ['r', 'rt', 'random', 'random_transparent']:
            return color_mode.RANDOM_TRANSPARENT
        if value.lower() in ['rf', 'random_full']:
            return color_mode.RANDOM_FULL
        logger.error(
            f"Unknown color mode: {value}!",
            ", changed to default: BINARY"
        )
        return color_mode.BINARY


class mode_setup(BaseModel):
    ai_mode: str
    logging_mode: str

    def get_ai_mode(self):
        return mode.from_str(self.ai_mode)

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
    remove_keys: list[str]
    conversion_dict: dict[str, dict[str, float]]
    start_index: int
    end_index: int
    data_structure: structure
    target_structure: structure
    seq_length: int


class unlabeled_data(BaseModel):
    input: List[List[List[float]]]

    def get_input_tensor(self):
        return torch.tensor(self.input).cuda()

    def set_input_tensor(self, t: torch.Tensor):
        self.input = tensor_to_list3d(t)


class labeled_data(BaseModel):
    input: List[List[List[float]]]
    label: List[List[float]]

    def get_input_tensor(self):
        return torch.tensor(self.input).cuda()

    def get_label_tensor(self):
        return torch.tensor(self.label).cuda()

    def set_input_tensor(self, t: torch.Tensor):
        self.input = tensor_to_list3d(t)

    def set_label_tensor(self, t: torch.Tensor):
        self.label = tensor_to_list2d(t)


def tensor_to_list2d(tensor: torch.Tensor) -> List[List[float]]:
    """
    Converts a 2D torch.Tensor to a List[List[List[float]]].

    Args:
        tensor (torch.Tensor): A 2D tensor.

    Returns:
        List[List[float]]: A nested list representation.
    """
    if not isinstance(tensor, torch.Tensor):
        raise TypeError("Input must be a torch.Tensor")

    if tensor.dim() != 2:
        logger.error(f"Expected a 2D tensor, got {tensor.dim()}D tensor.")
        raise ValueError(
            f"Expected a 2D tensor, got {tensor.dim()}D tensor."
        )
    return tensor.cpu().tolist()


def tensor_to_list3d(tensor: torch.Tensor) -> List[List[List[float]]]:
    """
    Converts a 3D torch.Tensor to a List[List[List[float]]].

    Args:
        tensor (torch.Tensor): A 3D tensor.

    Returns:
        List[List[List[float]]]: A nested list representation.
    """
    if not isinstance(tensor, torch.Tensor):
        raise TypeError("Input must be a torch.Tensor")

    if tensor.dim() != 3:
        logger.error(f"Expected a 3D tensor, got {tensor.dim()}D tensor.")
        raise ValueError(
            f"Expected a 3D tensor, got {tensor.dim()}D tensor."
        )
    return tensor.cpu().tolist()


class ai_model_data(BaseModel):
    model: ai_model
    storage_path: str
    input_size: int
    hidden_layers: int
    hidden_layer_len: int
    dropout: float
    linear_hidden_layers: int
    relu: bool


class train_setup(BaseModel):
    epochs: int
    learn_rate: float
    loss_function: str
    optimizer: str
    log_interval: int
    save_loss: str
    live_plot: bool
    plot_max_y: int

    def get_loss_function(self):
        if self.loss_function.lower() in ["mseloss"]:
            return nn.MSELoss().cuda()
        if self.loss_function.lower() in ["l1loss"]:
            return nn.L1Loss().cuda()
        if self.loss_function.lower() in ["crossentropyloss"]:
            return nn.CrossEntropyLoss().cuda()
        logger.error(
            f"Unknown loss function:{self.loss_function}!",
            ", changed to default: MSELoss."
        )
        return nn.MSELoss().cuda()

    def get_optimizer(self, parameters):
        if self.optimizer.lower() in ["adadelta"]:
            return optim.Adadelta(parameters, lr=self.learn_rate)
        if self.optimizer.lower() in ["adagrad"]:
            return optim.Adagrad(parameters, lr=self.learn_rate)
        if self.optimizer.lower() in ["adam"]:
            return optim.Adam(parameters, lr=self.learn_rate)
        if self.optimizer.lower() in ["rmsprop"]:
            return optim.RMSprop(parameters, lr=self.learn_rate)
        if self.optimizer.lower() in ["sgd"]:
            return optim.SGD(parameters, lr=self.learn_rate)
        logger.error(
            f"Unknown optimizer: {self.optimizer}!",
            ", changed to default: Adadelta"
        )
        return optim.Adadelta(parameters, lr=self.learn_rate)


class test_setup(BaseModel):
    test_mode: test_mode
    color_mode: color_mode


class predict_setup(BaseModel):
    steps: int
    path: str


class output_filter(BaseModel):
    white_list: list[str]
    black_list: list[str]

    column_names: list[str] = []
    output_columns: list[str] = []
    display_idx: list[int] = []

    def setup_filter(self, df: pd.DataFrame):
        self.column_names = df.columns.to_list()
        self.column_names.sort()
        if self.white_list is not None and self.white_list != []:
            self.output_columns = self.white_list
        else:
            self.output_columns = [
                c for c in self.column_names if c not in self.black_list
            ]
        self.display_idx = df.columns.get_indexer(self.output_columns).tolist()
        self.display_idx = list(filter((-1).__ne__, self.display_idx))
