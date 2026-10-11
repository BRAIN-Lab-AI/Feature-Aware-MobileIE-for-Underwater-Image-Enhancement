# Feature-Aware MobileIE for Underwater Image Enhancement

## Project Metadata

### Authors

- Rawad Alshubber
- Layla Al Homoud
- Hessah Alqahtani

**Supervisor Name:** Dr. Muzammil Behzad  
**Affiliation:** King Fahd University of Petroleum and Minerals (KFUPM)

## Introduction

Underwater images often suffer from color distortion, low contrast, haze, and loss of visual details due to light absorption and scattering in water. These degradations can negatively affect underwater computer vision applications such as marine inspection, underwater robotics, and visual monitoring.

This project investigates **MobileIE**, a lightweight convolutional neural network designed for efficient image enhancement. The goal is to evaluate a resource-constrained implementation of MobileIE for underwater image enhancement using the **UIEB dataset** and investigate whether a more perceptually aware training objective can improve the quality of the enhanced images.

The project also uses **DICAM** as a supporting reference for structural and perceptual supervision using SSIM and features extracted from a pretrained VGG19 network.

## Problem Statement

MobileIE is designed to provide fast and lightweight image enhancement while maintaining competitive visual quality.

In our current baseline implementation, the training objective combines an **outlier-aware pixel loss**, **cosine similarity**, and a **PSNR-based loss** to guide image reconstruction.

Although these objectives provide strong reconstruction guidance, they may not explicitly capture all structural and high-level perceptual information in the enhanced images.

Therefore, this project investigates whether a DICAM-inspired training objective that combines **L1 loss**, **SSIM loss**, and **VGG19-based perceptual feature loss** can provide better structural and perceptual supervision for underwater image enhancement.

Because the project is implemented using limited Google Colab resources, we use a **resource-constrained simplified implementation of MobileIE** rather than reproducing every component of the original architecture. The implementation differences and their reasons will be clearly documented.

## Application Area and Project Domain

This project belongs to the areas of **Computer Vision**, **Deep Learning**, and **Underwater Image Enhancement**.

Potential applications include:

- Underwater robotics
- Marine inspection
- Underwater infrastructure monitoring
- Diving and underwater photography
- Improving visual input for downstream computer vision tasks such as object detection and segmentation

The project focuses on improving the visual quality of degraded underwater images while maintaining a computationally efficient model suitable for limited-resource environments.

## What is the paper trying to do, and what are you planning to do?

The main reference paper introduces **MobileIE**, an extremely lightweight convolutional neural network designed for real-time image enhancement on resource-constrained devices.

The original MobileIE method uses lightweight feature extraction, feature transformation, attention mechanisms, re-parameterization, and specialized training strategies to achieve a balance between image quality and computational efficiency. It is evaluated on several image enhancement tasks, including underwater image enhancement using the **UIEB dataset**.

For our project, we are implementing a **resource-constrained simplified version of MobileIE** that can be trained and evaluated using the computational resources available in Google Colab.

Our implementation retains key lightweight concepts such as feature transformation and attention while simplifying computationally expensive parts of the original architecture.

We plan to compare two training approaches:

1. **Baseline training objective**  
   The baseline implementation uses an outlier-aware pixel loss combined with cosine similarity and a PSNR-based loss.

2. **DICAM-inspired perceptual training objective**  
   The modified experiment uses a combination of L1 loss, SSIM loss, and VGG19-based perceptual feature loss.

For the perceptual loss, the enhanced image and its corresponding ground-truth image are passed through a pretrained **VGG19** network to extract high-level features. These features are compared during training to provide additional perceptual supervision.

VGG19 is used only during the training process and is **not included in the final inference model**, allowing the deployed MobileIE model to remain lightweight.

Both approaches will be evaluated on the **UIEB dataset** using quantitative metrics and visual comparisons. The objective is to determine whether the DICAM-inspired perceptual training objective improves the structural and perceptual quality of enhanced underwater images compared with the baseline training approach.

## Project Documents

- **Presentation PDF:** Project Presentation
- **Presentation PPTX:** Project Presentation
- **Term Paper PDF:** Term Paper
- **Term Paper LaTeX Files:** Term Paper LaTeX Files

## Reference Paper

**MobileIE: An Extremely Lightweight and Effective ConvNet for Real-Time Image Enhancement on Mobile Devices**

https://arxiv.org/abs/2507.01838

## Reference GitHub

**MobileIE Official Repository**

https://github.com/AVC2-UESTC/MobileIE

## Reference Dataset

**UIEB – Underwater Image Enhancement Benchmark**

https://li-chongyi.github.io/proj_benchmark.html


## Project Technicalities

### Terminologies
- **Diffusion Model:** A generative model that progressively transforms random noise into coherent data.
- **Latent Space:** A compressed, abstract representation of data where complex features are captured.
- **UNet Architecture:** A neural network with an encoder-decoder structure featuring skip connections for better feature preservation.
- **Text Encoder:** A model that converts text into numerical embeddings for downstream tasks.
- **Perceptual Loss:** A loss function that measures high-level differences between images, emphasizing perceptual similarity.
- **Tokenization:** The process of breaking down text into smaller units (tokens) for processing.
- **Noise Vector:** A randomly generated vector used to initialize the diffusion process in generative models.
- **Decoder:** A network component that transforms latent representations back into image space.
- **Iterative Refinement:** The process of gradually improving the quality of generated data through multiple steps.
- **Conditional Generation:** The process where outputs are generated based on auxiliary inputs, such as textual descriptions.

### Problem Statements
- **Problem 1:** Achieving high-resolution and detailed images using conventional diffusion models remains challenging.
- **Problem 2:** Existing models suffer from slow inference times during the image generation process.
- **Problem 3:** There is limited capability in performing style transfer and generating diverse artistic variations.

### Loopholes or Research Areas
- **Evaluation Metrics:** Lack of robust metrics to effectively assess the quality of generated images.
- **Output Consistency:** Inconsistencies in output quality when scaling the model to higher resolutions.
- **Computational Resources:** Training requires significant GPU compute resources, which may not be readily accessible.

### Problem vs. Ideation: Proposed 3 Ideas to Solve the Problems
1. **Optimized Architecture:** Redesign the model architecture to improve efficiency and balance image quality with faster inference.
2. **Advanced Loss Functions:** Integrate novel loss functions (e.g., perceptual loss) to better capture artistic nuances and structural details.
3. **Enhanced Data Augmentation:** Implement sophisticated data augmentation strategies to improve the model’s robustness and reduce overfitting.

### Proposed Solution: Code-Based Implementation
This repository provides an implementation of the enhanced stable diffusion model using PyTorch. The solution includes:

- **Modified UNet Architecture:** Incorporates residual connections and efficient convolutional blocks.
- **Novel Loss Functions:** Combines Mean Squared Error (MSE) with perceptual loss to enhance feature learning.
- **Optimized Training Loop:** Reduces computational overhead while maintaining performance.

### Key Components
- **`model.py`**: Contains the modified UNet architecture and other model components.
- **`train.py`**: Script to handle the training process with configurable parameters.
- **`utils.py`**: Utility functions for data processing, augmentation, and metric evaluations.
- **`inference.py`**: Script for generating images using the trained model.

## Model Workflow
The workflow of the Enhanced Stable Diffusion model is designed to translate textual descriptions into high-quality artistic images through a multi-step diffusion process:

1. **Input:**
   - **Text Prompt:** The model takes a text prompt (e.g., "A surreal landscape with mountains and rivers") as the primary input.
   - **Tokenization:** The text prompt is tokenized and processed through a text encoder (such as a CLIP model) to obtain meaningful embeddings.
   - **Latent Noise:** A random latent noise vector is generated to initialize the diffusion process, which is then conditioned on the text embeddings.

2. **Diffusion Process:**
   - **Iterative Refinement:** The conditioned latent vector is fed into a modified UNet architecture. The model iteratively refines this vector by reversing a diffusion process, gradually reducing noise while preserving the text-conditioned features.
   - **Intermediate States:** At each step, intermediate latent representations are produced that increasingly capture the structure and details dictated by the text prompt.

3. **Output:**
   - **Decoding:** The final refined latent representation is passed through a decoder (often part of a Variational Autoencoder setup) to generate the final image.
   - **Generated Image:** The output is a synthesized image that visually represents the input text prompt, complete with artistic style and detail.

## How to Run the Code

1. **Clone the Repository:**
    ```bash
    git clone https://github.com/yourusername/enhanced-stable-diffusion.git
    cd enhanced-stable-diffusion
    ```

2. **Set Up the Environment:**
    Create a virtual environment and install the required dependencies.
    ```bash
    python3 -m venv venv
    source venv/bin/activate  # On Windows use: venv\Scripts\activate
    pip install -r requirements.txt
    ```

3. **Train the Model:**
    Configure the training parameters in the provided configuration file and run:
    ```bash
    python train.py --config configs/train_config.yaml
    ```

4. **Generate Images:**
    Once training is complete, use the inference script to generate images.
    ```bash
    python inference.py --checkpoint path/to/checkpoint.pt --input "A surreal landscape with mountains and rivers"
    ```

## Acknowledgments
- **Open-Source Communities:** Thanks to the contributors of PyTorch, Hugging Face, and other libraries for their amazing work.
- **Individuals:** Special thanks to bla, bla, bla for the amazing team effort, invaluable guidance and support throughout this project.
- **Resource Providers:** Gratitude to ABC-organization for providing the computational resources necessary for this project.
