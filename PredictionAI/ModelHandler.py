import torch
import torch.nn as nn
from torch import Tensor
from RNN import BasicRNN
from LSTM import BasicLSTM
from PlotDrawer import LivePlotDrawer, draw_test_plot
from DataClasses import (
    ai_model_data,
    train_setup,
    ai_model,
    test_mode,
    color_mode,
    output_filter
)
import csv
import logging
logger = logging.getLogger(__name__)


class ModelHandler:

    def __init__(self, model_data: ai_model_data):
        self.storage_path = model_data.storage_path
        self.inputs = model_data.input_size
        self.load_model(model_data)

    def load_model(self, model_data: ai_model_data):

        match model_data.model:
            case ai_model.RNN:
                self.model = BasicRNN(
                    model_data.input_size,
                    model_data.hidden_layer_len,
                    model_data.hidden_layers,
                    model_data.linear_hidden_layers,
                    model_data.relu
                ).cuda()
            case ai_model.LSTM:
                self.model = BasicLSTM(
                    model_data.input_size,
                    model_data.hidden_layer_len,
                    model_data.hidden_layers,
                    model_data.dropout,
                    model_data.linear_hidden_layers,
                    model_data.relu
                ).cuda()
        logger.info(f"initialized {model_data.model.value} model")
        try:
            self.model.load_state_dict(torch.load(
                model_data.storage_path,
                weights_only=True)
            )
            self.model.eval().cuda()
            logger.info("loaded model data from given path")
        except Exception:
            logger.error("could not load model data from the set path")
            logger.info("continuing with newly created model data")

    def train(self, train_setup: train_setup, x_train, y_train):
        error = train_setup.get_loss_function()
        optimizer = train_setup.get_optimizer(self.model.parameters())

        loss_list = []
        lpd = None
        if train_setup.live_plot:
            lpd = LivePlotDrawer(
                "Epoch",
                (0, train_setup.epochs),
                "Loss",
                (0, train_setup.plot_max_y),
                {}
            )

        def logging_update_string(epoch, loss) -> str:
            s = f"Epoch [{epoch+1}/{train_setup.epochs}], "
            s += f"Loss: {loss.item():.8f}"
            return s

        for epoch in range(train_setup.epochs):
            # actual training
            self.model.train().cuda()
            output = self.model(x_train)
            loss = error(output, y_train)  # Compute loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            nn.utils.clip_grad_norm_(
                self.model.parameters(),
                max_norm=1.0
            ).cuda()

            if train_setup.save_loss != "":
                loss_list.append(loss.data.item())
            # logging
            if lpd is not None:
                lpd.update({"loss": (epoch + 1, loss.data.item())})

            if train_setup.log_interval > 0:
                if (epoch + 1) % train_setup.log_interval == 0:
                    # in case of turning into app or container
                    # instead of logging -> return
                    logger.info(logging_update_string(epoch, loss))
        try:
            self.model.eval()
            torch.save(self.model.state_dict(), self.storage_path)
            logger.info(f"saved model data to {self.storage_path}")
        except Exception:
            logger.error("could not save model data for the given path")
        if train_setup.save_loss != "":
            try:
                with open(train_setup.save_loss, "a", newline="") as f:
                    writer = csv.writer(f)
                    for lo in loss_list:
                        writer.writerow([lo])
                logger.info(f"saved loss data to {train_setup.save_loss}")
            except Exception:
                logger.info(f"could not save Loss to {train_setup.save_loss}")

    def test(
        self,
        mode: test_mode,
        x_test: Tensor,
        y_test: Tensor,
        cm: color_mode,
        filter: output_filter
    ):
        self.model.eval().cuda()

        given = y_test.reshape(-1, self.inputs).cpu()
        prediction = torch.empty((len(y_test), self.inputs))

        match mode:
            case test_mode.SINGLE:
                logger.info("started test prediction in SINGLE mode")
                with torch.no_grad():
                    prediction = self.model(x_test).cpu()
                logger.info("finished test prediction")
                title = ""  # "SINGLE Prediction vs Actual Values"
                draw_test_plot(title, prediction, given, cm, filter)

            case test_mode.MULTIPLE:
                logger.info("started test prediction in MULTIPLE mode")
                steps = len(y_test)
                prediction = self.predict(steps, x_test[0])
                logger.info("finished test prediction")
                title = ""  # "Multiple Prediction vs Actual Values"
                draw_test_plot(title, prediction, given, cm, filter)

            case test_mode.SINvsMUL:
                logger.info("started test prediction in SINvsMUL mode")
                with torch.no_grad():
                    sin = self.model(x_test).cpu()
                steps = len(y_test)
                mul = self.predict(steps, x_test[0])
                logger.info("finished test prediction")
                title = ""  # "Single prediction vs Multiple Prediction"
                draw_test_plot(title, sin, mul, cm, filter)

    def predict(self, steps: int, input: Tensor) -> Tensor:
        pred_list: list[list[float]] = list()

        self.model.eval().cuda()
        with torch.no_grad():
            for _ in range(steps):
                prediction = self.model(input)
                pred_list.append(prediction.cpu().tolist())
                input = input[1:]
                input = torch.cat((input, prediction.unsqueeze(0)), 0)

        predicted = torch.tensor(pred_list).reshape(-1, self.inputs).cpu()
        return predicted
