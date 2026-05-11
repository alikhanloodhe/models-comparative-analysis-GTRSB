# GTSRB Project: Key Methodological Discussions

This document captures the key theoretical and methodological discussions regarding the training pipeline, model checkpointing, and dataset quirks observed during the MLP baseline experiments. These insights are highly valuable for the final project report.

## 1. Model Checkpointing vs. Final Epoch Weights

**Question:** *Why save the model `.pth` files during training instead of just using the weights from the final epoch (e.g., epoch 20)?*

**Explanation:**
This practice is known as **Model Checkpointing** (or Early Stopping).
- **The Overfitting Problem:** As a model trains for many epochs, it continuously minimizes the training loss. However, past a certain point, it begins to *memorize* the training data rather than learning general features.
- **U-Shaped Validation Curve:** The validation loss typically decreases, hits a minimum (e.g., around epoch 10-12), and then starts increasing again, even as training accuracy keeps improving.
- **Capturing Peak Generalization:** By tracking the `val_acc` and saving the model via `torch.save()` *only* when it reaches a new high, we ensure we capture the model's weights exactly when its ability to generalize to unseen data is at its absolute peak. If we just took the weights at the final epoch, we would likely get an overfitted model with lower actual test accuracy.

## 2. The Validation-Test Gap (Data Leakage)

**Observation:** *The "Best" model achieved ~96.9% accuracy on the validation set, but plunged by 11% (to ~85.9%) on the actual test set, despite the availability of regularizations like Dropout and BatchNorm.*

**Explanation:**
This massive gap perfectly illustrates a classic machine learning "gotcha": **Data Leakage**, combined with a specific quirk in how the GTSRB dataset was built.

- **The GTSRB "Video Track" Quirk:** The training images in GTSRB (`Train.csv`) were extracted from 1-second video clips. This means there are about 30 nearly identical frames of the *exact same physical traffic sign* as the car approaches it.
- **The Split Flaw:** When we use `random_split` to create an 80/20 Train/Validation set, frames of the *exact same sign* end up in both sets. 
- **Memorization instead of Generalization:** The model easily scores 96%+ on validation because it recognizes the specific backgrounds, lighting, and defects of the signs it functionally already saw in training. The `Test.csv` contains completely different physical signs from different cities, revealing the "true" generalization accuracy (85.9%).

## 3. Why the Un-regularized Model "Won"

**Observation:** *Why did a model with `Dropout: 0.0` and `BatchNorm: False` win the "Best Validation Accuracy" contest?*

- Because of the data leakage, the validation set inadvertently rewards **memorization**.
- A model with zero regularization is completely unrestrained and free to perfectly memorize the data. 
- Highly regularized models (with Dropout, L2 decay, etc.) artificially suppress memorization. Ironically, this makes them score *lower* on our flawed (leaked) validation set, even though they are learning better generalized features.

## 4. Recommendations for the Final Report

These findings show a deep analytical understanding of dataset dynamics and ought to be highlighted in the report:
1.  **Acknowledge Data Leakage:** Explain that random sampling over video frames causes artificial inflation of validation metrics.
2.  **Theoretical Fix:** State that in a real-world/industry setting, you would fix this by doing a **Grouped Split** (e.g., `GroupKFold` in sklearn) based on the physical sign track ID, keeping all frames of a specific sign strictly in Train *or* Validation, but never both.
3.  **Analyzing the Gap:** Frame the 11% drop not as a "bad model," but as a successful metric of true generalization vs. memorization.