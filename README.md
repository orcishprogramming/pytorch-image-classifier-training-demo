# PyTorch Image Classifier Training Demo

This is a beginner-friendly PyTorch project for training a small cats-vs-dogs image classifier locally.

The project uses transfer learning with ResNet18. That means it starts from a model that already learned useful image features, then replaces the final classification layer so it can learn the two classes in this dataset.

## Project Description

This project trains a simple cats-vs-dogs image classifier with PyTorch.

It uses transfer learning with ResNet18, so the model starts with pretrained image features and only learns a new final layer for the two classes: `cats` and `dogs`.

## Project Purpose

The goal is to practice the full image classification workflow:

- Organizing an image dataset
- Loading images with `torchvision`
- Training a model
- Checking validation accuracy
- Saving a trained checkpoint
- Predicting the class of a new image

## Dataset Structure

Put your images in this structure:

```text
dataset/
  train/
    cats/
      cat1.jpg
      cat2.jpg
    dogs/
      dog1.jpg
      dog2.jpg
  val/
    cats/
      cat3.jpg
    dogs/
      dog3.jpg
```

The folder names become the class names, so keep them as `cats` and `dogs`.

## Installation Steps

Create and activate a virtual environment:

```bash
python -m venv venv
venv\Scripts\activate
```

Install PyTorch and torchvision manually from the official PyTorch website so you can choose the right CUDA version for your computer.

Then install the rest of the requirements:

```bash
pip install -r requirements.txt
```

## Training Command

Run:

```bash
python train.py
```

By default, training runs for 10 epochs.

The script will print:

- Device name
- Class names
- Number of training images
- Number of validation images
- Training loss
- Validation accuracy

After training, it saves:

- `model.pth`
- `training_loss.png`
- `validation_accuracy.png`

## Prediction Command

After training, predict one image like this:

```bash
python predict.py path\to\image.jpg
```

Example:

```bash
python predict.py test_images\my_dog.jpg
```

The script prints the predicted class name and confidence percentage.

## Example Results

Final validation accuracy: 100%

Final training loss: 0.1984

Example prediction: `dog`, confidence around 74-83%

Training charts:

![Training loss](screenshots/training_loss.png)

![Validation accuracy](screenshots/validation_accuracy.png)

## What I Learned

In this project, I learned how to:

- Prepare images in a folder structure that PyTorch can read
- Use `ImageFolder` and image transforms from `torchvision`
- Use transfer learning with ResNet18
- Train only the final layer of a pretrained model
- Validate a model after each epoch
- Save and load a PyTorch checkpoint
- Use a trained model to make predictions on new images

