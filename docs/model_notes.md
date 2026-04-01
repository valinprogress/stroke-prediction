# Model Notes

These are my notes about the models I used in the project.  

---

## Random Forest

### Hyperparameters I tuned:
- **n_estimators**: number of trees  
    200 is a good baseline: fast and stable.
    400 usually improves performance without being too slow.
    600 is more robust and reduces variance.
- **max_depth**: how deep each tree can grow 
    Lower values (8–12) help avoid overfitting.
    Higher values (16–20) allow the model to learn more complex patterns.
    None means a fully expanded tree, useful as a comparison point.
  
- **min_samples_split**: minimum samples to split a node  
    Controls how many samples are needed to split a node.
    Higher values reduce overfitting.

- **min_samples_leaf**: minimum samples in a leaf  
    1–2 allow more flexible trees.
    4–8 create more stable and less noisy models.
  
- **max_features**: number of features considered at each split  
    "sqrt" is the standard for classification.
    "log2" is more conservative.
    0.5 uses half of the features, useful when many dummy variables are created by OneHotEncoder.
  
- **class_weight**: important for imbalanced datasets: These settings help the model pay more attention to the minority class (stroke = 1).
---

## MLPClassifier (Neural Network)

- Learns non‑linear relationships  
- Needs scaled data (already done in the pipeline)  
- More sensitive to hyperparameters  
- Training time depends on architecture  

### Hyperparameters I tuned:

The MLPClassifier is a neural network model.  
It can learn complex non‑linear patterns, but it is also sensitive to hyperparameters.  
For this reason, I used GridSearchCV to test different combinations.

- **hidden_layer_sizes**
    This defines the architecture of the neural network.  
    For example:
    (50,) means one hidden layer with 50 neurons  
    (50,25) means two hidden layers  
    (100,) is a larger network  

    Smaller networks train faster and reduce overfitting.  
    Larger networks can learn more complex patterns but may need more data.

- **activation**
    I tested:
    "relu": fast and stable  
    "tanh": smoother and sometimes better when data is scaled  

- **alpha**
    It helps prevent overfitting:
    0.0001 → low regularization  
    0.001 → medium  
    0.01 → strong  

- **learning_rate**
    "constant": the learning rate stays the same  
    "adaptive": the learning rate decreases when the model stops improving  

    Adaptive is often more stable for imbalanced datasets.

- **max_iter**
    This is the number of training iterations.  
    Neural networks sometimes need more iterations to converge.  
    I tested 300 and 500.

### Why this grid?
I wanted a balance between:
- training time  
- model complexity  
- stability  
- ability to learn non‑linear patterns  


---

## Evaluation

I use:
- confusion matrix  
- recall  
- ROC curve  
- AUC  
- threshold tuning  

These metrics help me understand how well the models detect positive cases.