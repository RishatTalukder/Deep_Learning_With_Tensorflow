<h1 align="center">Deep Learning with TensorFlow</h1>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.11"/>
  <img src="https://img.shields.io/badge/TensorFlow-2.20-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white" alt="TensorFlow 2.20"/>
  <img src="https://img.shields.io/badge/Keras-Deep%20Learning-D00000?style=for-the-badge&logo=keras&logoColor=white" alt="Keras"/>
  <img src="https://img.shields.io/badge/Jupyter-Notebooks-F37626?style=for-the-badge&logo=jupyter&logoColor=white" alt="Jupyter Notebooks"/>
  <img src="https://img.shields.io/badge/Status-In%20Progress-blue?style=for-the-badge" alt="Status: In Progress"/>
</p>

<p align="center">
  A hands-on Deep Learning series with TensorFlow and Keras — covering tensors, regression, classification, CNNs, and transfer learning.<br/>
  If you find this repository helpful, please consider <a href="https://github.com/RishatTalukder/Deep_Learning_With_Tensorflow"><strong>starring it on GitHub</strong></a>.
</p>

<p align="center">
  <a href="https://github.com/RishatTalukder/Deep_Learning_With_Tensorflow">
    <img src="https://img.shields.io/github/stars/RishatTalukder/Deep_Learning_With_Tensorflow?style=social" alt="GitHub stars"/>
  </a>
</p>

---

## Setup

Create the base environment from [`ml_env_environment.yml`](./ml_env_environment.yml) and install TensorFlow and KerasHub:

```bash
git clone https://github.com/RishatTalukder/Deep_Learning_With_Tensorflow.git
cd Deep_Learning_With_Tensorflow

conda env create -f ml_env_environment.yml
conda activate ml_env
pip install tensorflow
```

If large `.zip` archives under `resource/` appear as pointer files, pull them with [Git LFS](https://git-lfs.com/):

```bash
git lfs pull
```

Open the folder in VS Code and select the **`Python 3.11 (ml_env)`** kernel for notebooks, or run `jupyter notebook` from the activated environment.

---

## Repository Structure

Follow the folders in numbered order (`1_BASICS` onward), or start with the two conceptual guides at the root:

| Folder / File | Contents | Topics Covered | Companion PDF |
|---|---|---|---|
| [`Introduction_to_Neural_Networks.ipynb`](./Introduction_to_Neural_Networks.ipynb) | Standalone notebook | Perceptrons, weights, ANN architecture, activation functions | — |
| [`linear_regression_maths/`](./linear_regression_maths/) | [`linear_regression.ipynb`](./linear_regression_maths/linear_regression.ipynb) | Mathematical intuition behind linear regression ($m$, $c$, error minimization) | [`linear_regression.pdf`](./linear_regression_maths/linear_regression.pdf) |
| [`1_BASICS/`](./1_BASICS/) | [`1_tensors.ipynb`](./1_BASICS/1_tensors.ipynb) | `tf.constant`, `tf.Variable`, NumPy vs. TensorFlow, indexing, tensor ops | [`1_tensors.pdf`](./pdfs/1_tensors.pdf) |
| [`2_REGRESSION/`](./2_REGRESSION/) | [`1_neural_network_regression.ipynb`](./2_REGRESSION/1_neural_network_regression.ipynb)<br>[`2_regression_project.ipynb`](./2_REGRESSION/2_regression_project.ipynb) | Sequential API, MAE/MSE, saving/loading `.keras` models, insurance cost prediction | [`2_neural_network_regression.pdf`](./pdfs/2_neural_network_regression.pdf)<br>[`3_regression_project.pdf`](./pdfs/3_regression_project.pdf) |
| [`3_CLASSIFICATION/`](./3_CLASSIFICATION/) | [`1_Neural_Network_Classification.ipynb`](./3_CLASSIFICATION/1_Neural_Network_Classification.ipynb)<br>[`2_Multi_Class_Classification.ipynb`](./3_CLASSIFICATION/2_Multi_Class_Classification.ipynb) | Binary classification, decision boundaries, learning rate tuning, Softmax multi-class classification | [`4_Neural_Network_Classification.pdf`](./pdfs/4_Neural_Network_Classification.pdf)<br>[`5_Multi_Class_Classification.pdf`](./pdfs/5_Multi_Class_Classification.pdf) |
| [`4_Convolutional_Neural_network/`](./4_Convolutional_Neural_network/) | [`1_CNN.ipynb`](./4_Convolutional_Neural_network/1_CNN.ipynb)<br>[`2_CNN_Multiclass.ipynb`](./4_Convolutional_Neural_network/2_CNN_Multiclass.ipynb)<br>[`random_data_extract.py`](./4_Convolutional_Neural_network/random_data_extract.py) | Conv2D, MaxPooling, binary & 10-class food classification, data augmentation, Food-101 sampling script | [`6_Introduction_to_CNN.pdf`](./pdfs/6_Introduction_to_CNN.pdf) |
| [`5_Transfer_Learning/`](./5_Transfer_Learning/) | [`1_Introduction_to_Transfer_Learning.ipynb`](./5_Transfer_Learning/1_Introduction_to_Transfer_Learning.ipynb) *(In Progress)* | Feature extraction & transfer learning with `keras_hub` (`resnet_18_imagenet`) | — |
| [`pdfs/`](./pdfs/) | 6 slide decks | Visual lecture notes corresponding to modules 01–04 | — |
| [`utils/`](./utils/) | [`visualizations.py`](./utils/visualizations.py) | Helpers: `plot_decision_boundary()`, `plot_random_image_classification()`, `load_and_resize()` | — |

---

## Datasets & Where They Are Used

### Repository Datasets

| Dataset | Location & Download | Used In | Description |
|---|---|---|---|
| `insurance.csv` | [`2_REGRESSION/insurance.csv`](./2_REGRESSION/insurance.csv) ([Raw](https://raw.githubusercontent.com/RishatTalukder/Deep_Learning_With_Tensorflow/refs/heads/main/2_REGRESSION/insurance.csv)) | [`2_regression_project.ipynb`](./2_REGRESSION/2_regression_project.ipynb) | 1,338 rows (`age`, `sex`, `bmi`, `children`, `smoker`, `region`, `charges`) for regression modeling |
| `cheese_cake_pizza.zip` | [`4_Convolutional_Neural_network/resource/cheese_cake_pizza.zip`](./4_Convolutional_Neural_network/resource/cheese_cake_pizza.zip) ([Download](https://github.com/RishatTalukder/Deep_Learning_With_Tensorflow/raw/refs/heads/main/4_Convolutional_Neural_network/resource/cheese_cake_pizza.zip)) | [`1_CNN.ipynb`](./4_Convolutional_Neural_network/1_CNN.ipynb) | 2 classes (`cheesecake`, `pizza`) from Food-101 — train (1,600), val (200), test (200) |
| `10FoodClasses.zip` | [`4_Convolutional_Neural_network/resource/10FoodClasses.zip`](./4_Convolutional_Neural_network/resource/10FoodClasses.zip) ([Download](https://github.com/RishatTalukder/Deep_Learning_With_Tensorflow/raw/refs/heads/main/4_Convolutional_Neural_network/resource/10FoodClasses.zip)) | [`2_CNN_Multiclass.ipynb`](./4_Convolutional_Neural_network/2_CNN_Multiclass.ipynb) | 10 food classes from Food-101 — train (2,500), val (500) |
| `cheesecake.jpeg` | [`4_Convolutional_Neural_network/cheesecake.jpeg`](./4_Convolutional_Neural_network/cheesecake.jpeg) | [`1_CNN.ipynb`](./4_Convolutional_Neural_network/1_CNN.ipynb) | Sample image for testing binary CNN predictions |
| `hamburger.png` | [`4_Convolutional_Neural_network/hamburger.png`](./4_Convolutional_Neural_network/hamburger.png) | [`2_CNN_Multiclass.ipynb`](./4_Convolutional_Neural_network/2_CNN_Multiclass.ipynb) | Sample image for testing 10-class CNN predictions |

### Built-In & Synthetic Datasets

| Dataset | Source | Used In | Description |
|---|---|---|---|
| Tilted Sine Wave | NumPy | [`1_neural_network_regression.ipynb`](./2_REGRESSION/1_neural_network_regression.ipynb) | 100 noisy points along a 20° tilted sine wave |
| `make_moons` | `sklearn.datasets` | [`1_Neural_Network_Classification.ipynb`](./3_CLASSIFICATION/1_Neural_Network_Classification.ipynb) | 1,000 two-moon samples (`noise=0.1`) for binary decision boundaries |
| MNIST | `keras.datasets.mnist` | [`2_Multi_Class_Classification.ipynb`](./3_CLASSIFICATION/2_Multi_Class_Classification.ipynb), [`test.ipynb`](./test.ipynb) | 28×28 grayscale handwritten digits (`0`–`9`) |
| Fashion MNIST | `keras.datasets.fashion_mnist` | [`1_CNN.ipynb`](./4_Convolutional_Neural_network/1_CNN.ipynb) | 28×28 grayscale clothing images (10 classes) |

---



## Contributing

Issues and pull requests are welcome at [GitHub Issues](https://github.com/RishatTalukder/Deep_Learning_With_Tensorflow/issues) and [Pull Requests](https://github.com/RishatTalukder/Deep_Learning_With_Tensorflow/pulls). If you enjoy the series, consider giving the repo a star.
