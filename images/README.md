# Figures

This folder contains the visual outputs generated during the project.

## Included Figures
- **ROC curves** for RandomForestClassifier and MLPClassifier  
- **Feature importance charts** (Random Forest)

## How to Reproduce the Figures
Run the notebook in the `notebooks/` folder

The notebook saves the figures automatically using:

```python
plt.savefig("../images/filename.png", dpi=300, bbox_inches="tight")
