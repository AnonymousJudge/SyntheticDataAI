# Time Series Predictor

This application is an ai tool to predict future values of a time series.

## Table of Contents

- [Setup](#setup)  
  - [Requirements](#requirements)
  - [Variables](#variables)  
    - [Mode](#mode)
    - [Data Source](#data-source)
    - [AI](#ai)
    - [Training](#training)
    - [Testing](#testing)
    - [Predicting](#predicting)
    - [Output Filter](#output-filter)
  - [Run the App](#run-the-app)  
- [Author](#author)

## Setup

### Requirements

In order to be able to run the program you should first install all the required python modules (and python).

Be aware of the fact that this code uses cuda to speed up computation. Before installing all the requirements you should check if cuda is installed on your device. If cuda is installed, choose a version of torch that is compatible with your version of cuda and your GPU. If you don't have cuda installed, and you do not want to or can not install it, choose the CPU version of torch. Note that this may lead to malfunction of the app.

To install all requirements you can navigate to the [root folder](/) of this application and then use the following command:

```bash
pip install -r requirements.txt
```

Alternatively you can install all requirements manually.  
The current used modules are:

- matplotlib==3.10.6
- numpy==2.3.3
- pandas==2.3.2
- pydantic==2.11.9
- python-dotenv==1.1.1
- torch==2.8.0+cu126  

See also [requirements.txt](requirements.txt)

### Variables

To control what the application will do, you should use the [.env](.env) file.
In this file you can set and edit all the nessecaty variables.  
For reference you can check the following [example](.env.example).  
Note that:

- it does not matter if the values are in caps or lower.
- possible values are shown as ***full version*** - ***alternate version***

#### MODE

| Variable | Description | Default Value | Possible Values |
|:---------|:--|:--------------|:---------------------|
|AI_MODE|Defines in what mode the ai will be.|PREDICTING|TRAINING - TR, TESTING - TE, PREDICTING - PR|
|LOGGING_MODE| Defines the level of console logging. For further information view the following [documentation](https://docs.python.org/3/library/logging.html#logging-levels).|NOTSET|DEBUG - D, INFO - I, WARNING - W, ERROR - E, CRITICAL - C|

#### DATA SOURCE

| Variable | Description | Default Value | Possible Values |
|:---------|:------------|:--------------|:----------------|
|DATA_PATH|Set the path of where the input data shall come from|"data_storage/data.csv"|any valid path to a file, should be a csv file|
|REMOVE_KEYS|A list of headers that should be excluded from the data|"[ ]"|json convertible list|
|CONVERSION_DICT|A dictionary to convert string values to float values, can optionally be column specific|"{}"|json convertible dict|
|START_INDEX|Start index at which the data will be pulled from|1|int >= 0|
|END_INDEX|End index at which the data will be pulled from|100|int >= START_INDEX|
|DATA_STRUCTURE|What kind of data will you input. This value is used to preprocess the data in to the chosen form.|TOTAL|TOTAL - T, TOTAL_INCREASE - TI, FACTOR_INCREASE - FI, PERCENT_INCREASE - PI|
|TARGET_STRUCTURE|What kind of data you want the AI to make a prediction on. Please note, that the ai for now will also output in this structure! Additionally, note that it can be impossible to restore the data, if FI or PI is chosen, since these are multiplicative procedures and zeros will have huge impact.|TOTAL|TOTAL - T, TOTAL_INCREASE - TI, FACTOR_INCREASE - FI, PERCENT_INCREASE - PI|
|SEQ_LENGTH|Length of the data sequence, over which a prediction will be made. In other words, how far back shall be looked to make a prediction|5|int < END_INDEX - START_INDEX|

#### AI

| Variable | Description | Default Value | Possible Values |
|:---------|:------------|:--------------|:----------------|
|MODEL|Defines which kind of neural network shall be used|RNN|Recurrent Neural Network - RNN, Long Short-Term Memory - LSTM|
|STORAGE_PATH|Path to the file in which the model data is / shall be stored|"data_storage/lstm_test.pt"|any valid path, should end with .pt|
|INPUT_SIZE|how many inputs does the data provide|1|int >= 1|
|HIDDEN_LAYERS|How many layers shall the chosen model have|2|int >= 1|
|HIDDEN_LAYER_LEN|How many nodes per hidden layer|200|int >= 1|
|DROPOUT|Dropout rate of the LSTM (ignored if model == RNN)|0.4|float>0|
|LINEAR_HIDDEN_LAYERS|How many linear layers shall the sequential model have. The sequential model is responsible for converting the output of the RNN/LSTM into the actual data.|2|int >= 1|
|ReLU|"Rectified Linear Unit". This variable decides if between every linear layer there shall be a ReLU layer.|False|True - t - 1 else false|

#### TRAINING

| Variable | Description | Default Value | Possible Values |
|:---------|:------------|:--------------|:----------------|
|EPOCHS|How often it will be trained on this train data|100|int > 0|
|LEARN_RATE|learning rate of the ai model|0.01|float > 0|
|LOSS_FUNCTION|Choose the function with which the loss will be calculated|MSELoss|MSELoss, L1Loss, CrossEntropyLoss|
|OPTIMIZER|Choose the optimizer that will update the weights and biases of the model|Adadelta|Adadelta, Adagrad, Adam, RMSprop, SGD|
|LOGGING_INTERVAL|In which interval the loss of the currant epoch will be logged|10|int >= 0 if 0 -> off|
|SAVE_LOSS|Wether the loss should be saved to a file|string|none -> not saved else saved to path|
|LIVE_PLOT|Wether a pyplot with live updates of the loss shall be displayed|True|True - t - 1 else false|
|PLOT_MAX_Y|Sets the y scale of the live plot to (0, value), x scale is set to (0, EPOCHS)|100|>0|

#### TESTING

| Variable | Description | Default Value | Possible Values |
|:---------|:------------|:--------------|:----------------|
|TEST_MODE|Choose the test mode. Single: predict every step on real data (closer to the training) Multiple: predict next step based on previous predictions (closer to real prediction) SINvsMUL: compare the two test modes|SINGLE|SINGLE - S, MULTIPLE - M, SINvsMUL - SVM|
|COLOR_MODE||BINARY|BINARY - B, RANDOM_TRANSPARENT - RT - R, RANDOM_FULL - RF|

#### PREDICTING

| Variable | Description | Default Value | Possible Values |
|:---------|:------------|:--------------|:----------------|
|STEPS|Set how many steps shall be predicted|20|int > 0|
|SAVE_PATH|Set the path to where the prediction shall be exported|"data_storage/prediction.csv"|any valid path to a file, should end with .csv or . json|

#### OUTPUT FILTER

| Variable | Description | Default Value | Possible Values |
|:---------|:------------|:--------------|:----------------|
|WHITE_LIST|The prediction of which inputs shall be displayed.|"[]"|list of stings|
|BLACKLIST|The prediction of which inputs shall not be displayed. Is used if the WHITE_LIST is an empty list.|"[]"|list of stings|

### Run the App

To finally run the application navigate to the [root folder](/) and use the following command:

```bash
python main.py
```

## Author

AnonymousJudge
