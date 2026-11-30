# Fundamentals of Machine Learning – L4

## Image Processing with PyTorch

**Received in:** L4
**Due in:** L5

---

Before installing the required packages, make sure you have at least 8 GB of free space on your disk.

If you have an Nvidia GPU, install [CUDA](https://developer.nvidia.com/cuda) so that PyTorch can use GPU acceleration. The required version depends on your exact GPU model; see [here](https://developer.nvidia.com/cuda/gpus).

If you have a GPU from another vendor, other libraries / bindings are needed. The process can get complicated, and some of the dependencies may be cumbersome and / or unsupported. Search online for the full model name of your GPU. It also works for [Apple](https://developer.apple.com/metal/pytorch/). If you don't need PyTorch locally for other purposes, you can skip this and work on the CPU or in the cloud.

If you have access to a cloud environment, you can skip all of this. Google Colab and the Azure account provided by the university (log in [here](https://portal.azure.com/auth/login/) with your @stud.ubbcluj.ro account) offer limited free GPU runtime.

Install PyTorch and torchvision ([link](https://pytorch.org/)). If you have a suitable GPU, check that it is recognized. See [here](https://pytorch.org/get-started/locally/). If you already have experience with TensorFlow and a working installation on your machine, you can use it instead of PyTorch.

## Task

Build a classification algorithm using the Flowers dataset from [here](https://www.tensorflow.org/datasets/catalog/tf_flowers). If reading the whole dataset on your machine is too slow or not possible at all, downscale it and / or load it in batches. The dataset contains no bounding boxes.

Experiment (grid-search style) with 1–3 hidden layers, 0–6 convolution layers, with / without pooling layers, with different numbers of neurons per layer, with several activation functions, learning rates, and values for L1 and L2 regularization, with or without batch normalization, recurrence, and with different dropout values between 0 and 0.5. Also use augmentation if necessary. Use early stopping. Find out how to print the sizes of the vectors / matrices, and show them for the best model. Also compute the total number of parameters per model. How do the hyperparameters affect prediction quality and training time? [Save your models](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html) and compare their sizes on disk.

Create plots of train / validation loss and train / validation macro-F1 per epoch, as well as the confusion matrix, for all experiments. Interpret these plots. Display some photos that were misclassified by most models, and explain why.

> **Note:** use 5-fold cross-validation with the same random seed so that the experiments are comparable.

## Runtime

On a laptop with a quad-core Intel Core i7 and 16 GB RAM, without GPU support, a training run of 60 epochs takes a few minutes; with a GPU (Nvidia GeForce RTX 3050 Laptop GPU) it takes under a minute. The exact duration depends on the architecture and size of the neural network. If you have a GPU or use cloud compute, compare CPU vs. GPU runtime for 3–4 different experiments. Note the model for both.

Once you have the experiments working, start the process and the logging, and feel free to do something else while it runs. If needed, the full process (with plots and logging of the results and times of all experiments) can also be left running overnight.

## Bonus

**Bonus × 1.5, × 1.0, × 0.5** for the three teams with the best macro-F1.
