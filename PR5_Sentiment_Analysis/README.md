# Deep Learning PR 5 - Sentiment Analysis with RNN, LSTM and GRU

## Aim
To classify movie reviews as positive or negative (many-to-one sequence model).

## Dataset
[IMDB Dataset of 50K Movie Reviews (Kaggle)](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews).
It has two columns: `review` and `sentiment`.

## Steps
1. Clean, tokenise and pad the text
2. Understand RNN forward propagation
3. Train a SimpleRNN
4. Study BPTT and vanishing/exploding gradients
5. Train an LSTM
6. Train a GRU
7. Compare the models, predict new reviews and recommend one

## How to run
Open the notebook in Google Colab, select a GPU, upload `IMDB Dataset.csv` or `archive.zip`, and click **Run all**.

## Results

| Model | Accuracy | F1 score | Parameters | Train time (s) |
|---|---|---|---|---|
| SimpleRNN | 0.8414 | 0.8433 | 648,321 | 82 |
| LSTM | 0.8771 | 0.8801 | 673,089 | 123 |
| GRU | 0.8736 | 0.8695 | 665,025 | 258 |

Training times are from a single-core CPU run and will differ on a Colab GPU. The LSTM and GRU scores are very close, so one run is not enough to say either is clearly better.

**Recommendation:** LSTM, which had the highest F1 score.

| Sample review | Prediction | Positive probability |
|---|---|---|
| This movie was wonderful, I loved every minute of it. | Positive | 0.77 |
| Boring story and terrible acting. A waste of time. | Negative | 0.04 |
| The film was not good at all. | Negative | 0.47 |

The last review is only just on the negative side, so the model is unsure about the negation.

## Graphs

### Model comparison

![Accuracy and F1 score of the three models](images/model_comparison.png)
*Accuracy and F1 score of the three models*

### SimpleRNN

![Training and validation curves](images/simplernn_history.png)
*Training and validation curves*

![Confusion matrix](images/simplernn_confusion_matrix.png)
*Confusion matrix*

![Gradient size at each word position](images/simplernn_gradient_flow.png)
*Gradient size at each word position*

### LSTM

![Training and validation curves](images/lstm_history.png)
*Training and validation curves*

![Confusion matrix](images/lstm_confusion_matrix.png)
*Confusion matrix*

### GRU

![Training and validation curves](images/gru_history.png)
*Training and validation curves*

![Confusion matrix](images/gru_confusion_matrix.png)
*Confusion matrix*

### Gradient flow

![Gradient flow comparison](images/gradient_comparison.png)
*Gradient flow comparison*

In this run the LSTM's gradient changed least across word positions, while SimpleRNN's varied the most. This fits the idea that gates help the signal travel through long sequences.

## Tools
Python, TensorFlow/Keras, scikit-learn, pandas, Matplotlib
