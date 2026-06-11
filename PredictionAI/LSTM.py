import torch.nn as nn


class BasicLSTM(nn.Module):
    def __init__(
        self,
        input_size=2,
        hidden_size=100,
        num_layers=1,
        dropout=0.2,
        lin_hidden_layers=0,
        ReLU: bool = False
    ):
        super(BasicLSTM, self).__init__()
        self.rnn = nn.LSTM(
            input_size,
            hidden_size,
            num_layers,
            batch_first=True,
            dropout=dropout
        )
        self.fc = nn.Sequential()
        for _ in range(lin_hidden_layers - 1):
            self.fc.append(nn.Linear(hidden_size, hidden_size))
            if ReLU:
                self.fc.append(nn.ReLU())
        self.fc.append(nn.Linear(hidden_size, input_size))

    def forward(self, x):
        out, _ = self.rnn(x)  # RNN output for all time steps
        if out.dim() == 3:
            lts_out = out[:, -1, :]  # Take output from the last time step
        if out.dim() == 2:
            lts_out = out[-1, :]  # Take output from the last time step
        return self.fc(lts_out)  # Pass through linear layer
