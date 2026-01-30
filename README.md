# Groupe 5 - Image Classification Project

This project focuses on the classification of medical images using Deep Learning techniques. Specifically, we utilize the **PneumoniaMNIST** dataset from the [MedMNIST](https://medmnist.com/) collection to detect pneumonia presence in chest X-ray images.

We implemented and compared three different model architectures using PyTorch:
1.  **SimpleCNN**: A custom, lightweight Convolutional Neural Network.
2.  **ResNet-18 (Scratch)**: A standard ResNet-18 architecture modified for 1-channel input, trained from scratch.
3.  **ResNet-18 (Pre-trained)**: A ResNet-18 model pre-trained on ImageNet, fine-tuned for our specific medical dataset.

## Project Structure

The project is organized into three main Jupyter Notebooks, each corresponding to a specific approach:

*   **`simplecnn.ipynb`**:
    *   Implements a basic CNN with 2 convolutional layers, max pooling, and fully connected layers.
    *   Serves as a baseline model.
    *   Includes data loading, training loop, and basic evaluation.

*   **`resnetavant.ipynb`**:
    *   Implements `PneumoniaResNetScratch`.
    *   Uses a ResNet-18 architecture where the first layer is modified to accept grayscale images (1 channel).
    *   The model is trained completely from random initialization.
    *   Basic data augmentation is applied.

*   **`Projetresnetapres.ipynb`**:
    *   Implements `PneumoniaResNet` (Transfer Learning).
    *   Leverages a ResNet-18 pre-trained on ImageNet.
    *   The first layer is adapted, and the model is fine-tuned.
    *   Uses more extensive data augmentation (RandomAffine, ColorJitter) to improve robustness.
    *   **Results**: This approach generally yields the best performance due to the leverage of learned features from ImageNet.

## Key Technologies

*   **Python 3.x**
*   **PyTorch**: Core deep learning framework (`torch`, `torchvision`).
*   **MedMNIST**: Dataset provider.
*   **TorchMetrics**: For calculating Accuracy and AUC scores.
*   **Matplotlib**: For visualization of images and training history.
*   **tqdm**: Process bars for training loops.

## Installation & Usage

To run these notebooks, you need a Python environment with the necessary dependencies installed.

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/wilsonDenis/groupe5_image_classification.git
    cd groupe5_image_classification
    ```

2.  **Install Dependencies:**
    It is recommended to use a virtual environment.
    ```bash
    pip install torch torchvision medmnist torchmetrics matplotlib tqdm
    ```
    *Note: If you have a GPU, ensure you install the CUDA-compatible version of PyTorch.*

3.  **Run the Notebooks:**
    You can run the notebooks using Jupyter Lab, Jupyter Notebook, or Google Colab.
    ```bash
    jupyter notebook
    ```
    Open any of the `.ipynb` files and execute the cells.

## Dataset Details

*   **Dataset**: PneumoniaMNIST (Binary Class)
*   **Input**: 1x28x28 grayscale images.
*   **Classes**: 0 (Normal), 1 (Pneumonia).
*   **Split**: The dataset is automatically split into train, validation, and test sets by the `medmnist` library.

## Results Summary

*   **SimpleCNN**: Provides a good baseline but may struggle with generalization compared to deeper models.
*   **ResNet (Scratch)**: Improved capacity but requires careful training to avoid overfitting on smaller medical datasets.
*   **ResNet (Pre-trained)**: typically achieves the highest AUC and Accuracy, benefiting from transfer learning and robust data augmentation.