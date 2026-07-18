# Cat and Dog Image Classifier

This is a simple image classification project. The model can classify cartoon pictures into two classes: Cats and Dogs.

I used 5 cat pictures and 5 dog pictures for training. I also used two different pictures for testing. These test pictures were not included in the training data.

## Project files

```text
dataset/cats/       5 cartoon cat pictures
dataset/dogs/       5 cartoon dog pictures
test_images/        pictures used for testing
keras_model.h5      trained Keras model
labels.txt          names of the classes
predict.py          Python prediction script
train.py            optional local training script
screenshots/output.png
```

## Steps in Teachable Machine

1. Open [Teachable Machine](https://teachablemachine.withgoogle.com/).
2. Click **Get Started**, then choose **Image Project** and **Standard image model**.
3. Change the first class name to `Cats` and the second class name to `Dogs`.
4. Upload the 5 cat pictures to the Cats class.
5. Upload the 5 dog pictures to the Dogs class.
6. Click **Train Model** and wait until the training is finished.
7. Use the Preview section to test the model with pictures that were not used for training.
8. Click **Export Model**, choose **TensorFlow**, then choose **Keras**.
9. Click **Download my model**. Extract the downloaded ZIP file and put `keras_model.h5` and `labels.txt` in the project folder.

The model included in this repository is a Keras model and works with the same file names used by the Teachable Machine export. The `train.py` file can also rebuild this model locally from the 10 pictures.

## How to install

First, create a virtual environment:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

Install the required libraries:

```powershell
pip install -r requirements.txt
```

## How to use the program

Give the image path after the script name:

```powershell
python predict.py test_images\cat_test.png
python predict.py test_images\dog_test.png
```

The program prints the predicted class, confidence, and the score for both classes.

## Model evaluation

I tested the model with one cat picture and one dog picture. They were not part of the training pictures.

| Test picture | Correct class | Model prediction | Confidence |
|---|---|---|---:|
| `cat_test.png` | Cats | Cats | 73.49% |
| `dog_test.png` | Dogs | Dogs | 99.65% |

The model predicted 2 out of 2 pictures correctly, so the accuracy in this small test was 100%.

However, this does not mean the model will always have 100% accuracy. Two test pictures are not enough for a reliable evaluation. More pictures with different colors, backgrounds, and drawing styles should be used in a real project.

![Program output](screenshots/output.png)

## Code explanation

The program starts by loading `keras_model.h5`. I used `compile=False` because the model is only used for prediction and not for more training.

The `read_labels` function reads the class names from `labels.txt`. It also removes the number before each class name.

The input picture is changed to RGB and resized to 224 by 224 pixels. `ImageOps.fit` keeps the picture shape better by cropping it from the center when needed.

The line `[None, ...]` adds one batch dimension. The final input shape becomes `(1, 224, 224, 3)` because the model expects a group of images, even when there is only one image.

`model.predict` gives a score for Cats and Dogs. `np.argmax` finds the class with the highest score. Finally, the program prints the class name and confidence percentage.

## Final note

Using only 5 pictures for each class is enough for this small assignment, but it is not enough for a strong real model. The model can be improved by adding more training and test pictures.
