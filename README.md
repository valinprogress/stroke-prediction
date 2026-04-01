# Stroke Prediction – End‑to‑End Machine Learning Project
This project is part of my learning path in Python, scikit‑learn, supervised learning and neural networks.
My goal is to build a complete machine learning workflow, from data exploration to model evaluation, using the Stroke Prediction Dataset from Kaggle (fedesoriano).

The task is a binary classification problem: predicting whether a person has had a stroke.
Because this is a medical diagnosis, missing a positive case (False Negative) is more serious than a False Positive.
For this reason, I focus on recall and on the percentage of actual positives correctly classified as positives.

### Project Structure

![Project Structure](images/project_structure.png)

This structure helps me keep the workflow clear and easy to follow.

### To Run the Project

Running from a Development Tool (VS Code, PyCharm, etc.)
Install the Python extension (VS Code) or configure a Python interpreter (PyCharm).

Open the project folder.

Install dependencies:

`pip install -r requirements.txt`

 - Open model_evaluation.py in src/utils and run it
 - Open any notebook in the notebooks/ folder and run the cells.