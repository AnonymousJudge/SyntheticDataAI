from matplotlib import pyplot as plt
from DataClasses import color_mode as cm, output_filter as filter
import numpy as np


def draw_plot():
    raise NotImplementedError


def draw_test_plot(title: str, prediction, actual, color_mode: cm, f: filter):
    plt.ioff()
    plt.figure(figsize=(10, 4))

    if len(prediction) > len(actual):
        raise ValueError(
            f"to many predictions made: {len(prediction)} > {len(actual)}"
        )
    if len(actual) > len(prediction):
        raise ValueError(
            f"to few predictions made: {len(prediction)} < {len(actual)}"
        )
    # rearrange dimensions
    prediction = prediction.permute(1, 0)
    actual = actual.permute(1, 0)
    # Plot actual vs predicted
    for i in f.display_idx:
        if color_mode == cm.BINARY:
            c1 = (1, 0, 0)
            c2 = (0, 0, 1)
        else:
            r = np.random.random_sample()
            g = np.random.random_sample()
            b = np.random.random_sample()
            if color_mode == cm.RANDOM_TRANSPARENT:
                c1 = (r, g, b, 0.5)
            else:
                c1 = (r, g, b)
            c2 = (r, g, b, 0)
        plt.plot(actual[i], color=c1)
        plt.plot(prediction[i], color=c2)
    plt.title(title)
    plt.xlabel("Time Step")
    plt.ylabel("Value")
    plt.ylim(-0.2, 1.2)
    plt.show()


class LivePlotDrawer:
    def __init__(
        self,
        x_label,
        x_scale: tuple[int, int],
        y_label,
        y_scale: tuple[int, int],
        data: dict[str, list[tuple[int, float]]]
    ):
        self.fig, self.ax = plt.subplots()
        self.ax.set_xlabel(x_label)
        self.ax.set_xlim(x_scale[0], x_scale[1])
        self.ax.set_ylabel(y_label)
        self.ax.set_ylim(y_scale[0], y_scale[1])
        self.data = data
        plt.ion()

    def keep_alive(self, seconds: float = float("inf")):
        plt.pause(seconds)

    def update(self, new_data: dict[str, tuple[int, float]]):
        self.update_data(new_data)
        self.draw_graph()

    def update_data(self, new_data: dict[str, tuple[int, float]]):
        for key, value in new_data.items():
            if key in self.data.keys():
                self.data[key].append(value)
            else:
                self.data[key] = [value]

    def draw_graph(self):
        for key, value in self.data.items():
            x, y = zip(*value)
            has_line = False
            for line in self.ax.lines:
                if line.get_label() == key:
                    line.set_data(x, y)
                    has_line = True
            if not has_line:
                self.ax.plot(x, y, label=key)
        plt.pause(0.00000000001)
