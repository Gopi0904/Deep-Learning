**Project chosen: A - CNN from Scratch (CIFAR-10 Image Classifier)**

# Deep Learning PR 4 - CIFAR-10 Image Classifier

## Aim
To classify small colour images into 10 classes using a CNN, and compare it with transfer learning.

## Dataset
CIFAR-10: 60,000 colour images (32x32), with 50,000 for training and 10,000 for testing.
Classes: airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck.
It is loaded with `tf.keras.datasets.cifar10.load_data()` and downloads automatically, so it is not stored in this repository.

## Steps
1. Load and view the data
2. Apply data augmentation
3. Build and train a CNN
4. Use MobileNetV2 for feature extraction
5. Fine-tune its last 30 layers
6. Compare accuracy, predictions and the confusion matrix

## How to run
Open `PR4_CNN_CIFAR10.ipynb` in Google Colab, select a GPU runtime and click **Run all**.

## Files
- `PR4_CNN_CIFAR10.ipynb` - code, plots and results
- `cifar10_cnn.h5` - own CNN model
- `cifar10_mobilenet.h5` - transfer learning model

## Results

| Model | Test accuracy |
|---|---|
| Own CNN | 75.75% |
| MobileNetV2, feature extraction | 83.96% |
| MobileNetV2, fine-tuned | 87.98% |

**Conclusion:** the fine-tuned MobileNetV2 performed best. Its most common mistake was predicting a cat as a dog (100 images).

## Images

![One sample image from each class](images/sample_images.png)
*One sample image from each class*

![Own CNN: accuracy and loss](images/cnn_training.png)
*Own CNN: accuracy and loss*

![Feature extraction: accuracy and loss](images/feature_extraction_training.png)
*Feature extraction: accuracy and loss*

![Fine-tuning: accuracy and loss](images/fine_tuning_training.png)
*Fine-tuning: accuracy and loss*

![True and predicted labels for 10 test images (best model)](images/predictions.png)
*True and predicted labels for 10 test images (best model)*

![Confusion matrix of the best model](images/confusion_matrix.png)
*Confusion matrix of the best model*

## Tools
Python, TensorFlow/Keras, NumPy, Matplotlib
