# Deep Learning Practical: Set C

Five beginner-friendly mini-projects, each with loading, modelling, evaluation and reflection.

## Steps covered
1. **ANN**: wine cultivar classification
2. **OpenCV**: colour masking, morphology, edge and face detection
3. **CNN**: handwritten digit recognition, compared with an ANN
4. **RNN**: temperature forecasting with a GRU
5. **Transformers**: fill-mask, question answering, text generation
6. **Summary**: results and reflection

## Datasets
- [Wine Recognition](https://archive.ics.uci.edu/dataset/109/wine) (`sklearn.datasets.load_wine`)
- [scikit-image sample images](https://scikit-image.org/docs/stable/api/skimage.data.html)
- MNIST (`tensorflow.keras.datasets.mnist`)
- [Daily minimum temperatures, Melbourne](https://raw.githubusercontent.com/jbrownlee/Datasets/master/daily-min-temperatures.csv)
- Five short India-related paragraphs (inside the notebook)

## How to run
**Google Colab:** upload the notebook and choose *Runtime → Run all*.

**Local:**
```bash
pip install -r requirements.txt
jupyter notebook DeepLearning_Practical_Exam_SetC.ipynb
```

## Results
| Step | Dataset | Metric | Result |
|---|---|---|---|
| ANN | Wine (178 rows) | Test accuracy | 97.22% |
| OpenCV | 5 scikit-image photos | Faces detected | 1 |
| CNN | MNIST (20k train, 4k test) | Test accuracy | 97.45% (ANN 95.13%) |
| RNN (GRU) | Melbourne temperatures | RMSE / MAE | 2.36 / 1.87 °C (naive 2.49 / 1.95) |
| Transformers | 5 paragraphs, 10 questions | QA correct | __/10 |

## Files
- `DeepLearning_Practical_Exam_SetC.ipynb`: all code and explanations
- `*.h5`: saved ANN, CNN and GRU models
- `outputs/`: OpenCV results
- `summary_report.md`: short report