# Summary Report: Deep Learning Practical (Set C)

## Tasks and datasets
I built five small projects. First, an artificial neural network (ANN) that classifies wines into three cultivars using the Wine Recognition dataset (178 rows, 13 features). Second, an OpenCV pipeline on five scikit-image photos covering HSV conversion, red colour masking, erosion and dilation, Sobel edges and Haar-cascade face detection. Third, a convolutional neural network (CNN) for MNIST digits, using 20,000 training and 4,000 test images, compared with a plain ANN. Fourth, a GRU that forecasts the next day's minimum temperature in Melbourne from the previous 30 days. Fifth, three pre-trained Hugging Face pipelines for fill-mask, question answering and text generation.

## Concepts and learning
The main ideas in this project are preventing data leakage and using a baseline. The scaler is fitted on training data only, and the time series is split in date order. A model result means little on its own, so the GRU is compared with a simple rule: tomorrow equals today. The CNN shows why sharing filters across an image is efficient. The Transformer step shows how attention-based models can be used without training them.

## Results
| Step | Dataset | Metric | Result |
|---|---|---|---|
| ANN | Wine (178 rows) | Test accuracy | 97.22% |
| OpenCV | 5 scikit-image photos | Faces detected | 1 |
| CNN | MNIST (20k train, 4k test) | Test accuracy | 97.45% (ANN 95.13%) |
| RNN (GRU) | Melbourne temperatures | RMSE / MAE | 2.36 / 1.87 °C (naive 2.49 / 1.95) |
| Transformers | 5 paragraphs, 10 questions | QA correct | __/10 |

The ANN met the 94% target. It misclassified one of the 36 test wines, so small changes in the split could change the score noticeably.

The CNN scored 97.45%, slightly below the suggested 98 to 99%. Training used only 20,000 images and at most 8 epochs. It still beat the ANN baseline while using about half the parameters (56,714 against 109,386). Its most frequent mistakes were 7 read as 2, 5 read as 3, and 7 read as 9.

The GRU improved on the naive baseline by only about 0.13 °C in RMSE. This is a modest gain, which is reasonable because daily temperature is noisy and only past temperature is used.

In OpenCV, one face was found in the astronaut photo and none in the other four images. Changing minNeighbors between 2, 5 and 8 did not change the count, as the face is clear and front-facing.

## What I would build next
With more time and compute, I would train the CNN on the full MNIST data with data augmentation, and add Dropout. For forecasting, I would compare GRU with LSTM and add calendar features such as day of year. For question answering, I would reject low-confidence answers and test a multilingual model for Hinglish questions. Finally, I would wrap one model in a small web app so that users can try it.
