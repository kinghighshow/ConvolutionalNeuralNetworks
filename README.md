# Fine-Tuning VGG16 for Better Performance

**Workshop:** Fine Tuning ANN Workshop: the challenge at the bottom of `CourseNotebooks/05D_fine_tuning_vgg16.ipynb`, completed in that notebook under **✅ Challenge Solutions**
**Course:** CSCN8010, Conestoga College (Applied AI and Machine Learning)

| Student | ID | Part |
|---|---|---|
| Sultan Akinola Atanda | 9114837 | Task 3: test-set comparison, overfitting analysis, reflection, merge and submission |
| Echezona Oji | 9078881 | Dataset split (05A), "To the Student" answers, fast feature extraction |
| Juan Antonio Sainz Gálvez | 9072844 | Task 1: frozen VGG16 feature-extraction baseline |
| John Buni | 9115726 | Task 2: fine-tuning (FT4, plus bonus FT8 and FT4_NoAug) |

## Subject

Convolutional neural networks learn a hierarchy of features. Early layers pick up edges and textures, and later layers pick up object parts. A CNN pretrained on ImageNet can therefore be reused for a new task with very little data. This workshop applies **transfer learning** to the Dogs vs Cats problem with **VGG16**. First we use the pretrained network as a frozen feature extractor. Then we **fine-tune** its top convolutional layers with a low learning rate and measure whether that improves accuracy, and whether it increases overfitting.

**Data:** the Kaggle Dogs vs Cats (Asirra) images, split as in `05A`: per class, indices 0–999 for training, 1000–1499 for validation and 1500–2499 for testing. That gives 2,000 / 1,000 / 2,000 images at 180×180. The test split was used only once, in Task 3.

## Work summary

| Model | Trainable params | Val acc | Val loss | Test acc | Test log loss | Test errors | Train−val gap |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Baseline**: frozen VGG16 + Dense(256, ReLU) head, augmentation, RMSprop 1e-3 | 3.28 M | 97.90% | 0.152 | 97.85% | 0.176 | 43 | −1.20 pp |
| **FT4**: unfreeze block 5, RMSprop 1e-5 | 10.36 M | 98.10% | 0.112 | 97.85% | 0.143 | 43 | +0.60 pp |
| **FT8**: unfreeze blocks 4–5, RMSprop 1e-5 (bonus) | 16.26 M | **98.20%** | **0.096** | 97.80% | **0.132** | 44 | +1.00 pp |
| **FT4_NoAug**: FT4 without augmentation (bonus) | 10.36 M | 98.00% | 0.128 | 97.40% | 0.187 | 52 | +1.85 pp |

All runs used 10 epochs, batch 32 and seed 42, and kept the checkpoint with the best validation loss. Validation figures are at that checkpoint.

- **Validation accuracy improved only slightly** with fine-tuning (+0.1 to +0.3 pp, i.e. 1–3 images). Validation loss improved clearly (−26% for FT4, −37% for FT8).
- **Test accuracy did not change** (97.80–97.85% vs 97.85%), but **test log loss fell by 19–25%**. Fine-tuning made the model's probabilities more reliable rather than flipping many decisions.
- **Overfitting increased** by the train–validation gap (−1.2 pp → +0.6 / +1.0 pp). The 1e-5 learning rate kept validation loss stable after its minimum. **Without augmentation** the gap tripled and the model became worse than the baseline on the test set (52 errors).
- **28 test images are misclassified by all four models.** They have unusual poses, people in the frame, small or hidden animals, and one non-photo placeholder.
- **Bonus, backbone:** with the same pooled head, frozen **ResNet50** beats frozen VGG16 on test (97.90% vs 97.60% accuracy, 0.063 vs 0.100 log loss). That makes fine-tuning ResNet50 the most promising next step.

All solutions are in `CourseNotebooks/05D_fine_tuning_vgg16.ipynb`, directly under the challenge cell. Part 4 has the full comparison, the charts and the reflection answers.

## Repository layout

```
CourseNotebooks/
  05D_fine_tuning_vgg16.ipynb        course notebook; challenge solutions (Parts 1–4, executed outputs) at the bottom
  05D_eche.ipynb                     standalone Part 1: dataset split, To the Student answers, feature extraction
  05D_antonio.ipynb                  standalone Part 2: Task 1 baseline
  05D_john.ipynb                     standalone Part 3: Task 2 fine-tuning experiments
  05D_sultan.ipynb                   standalone Part 4: Task 3 comparison, overfitting, bonus, reflection
src/
  model_evaluation.py                TrainingRecord, TestSetEvaluator, BackboneComparison
  results_visuals.py                 ResultsVisualizer (Plotly charts)
models/antonio/, models/john/        trained checkpoints (.keras) and training histories
outputs/antonio/, outputs/john/, outputs/sultan/   results JSON/CSV and figures
requirements.txt                     pinned direct dependencies
requirements-lock.txt                full pinned environment (pip freeze)
```

## Reproduce

1. Use **Python 3.12** and install the pinned versions: `pip install -r requirements.txt` (or `requirements-lock.txt` for the exact environment).
2. Put the Kaggle Dogs vs Cats `train.zip` somewhere local, set `DOGS_CATS_ZIP=/path/to/train.zip`, and run `05D_eche.ipynb`. It builds `data/kaggle_dogs_vs_cats_small/` (git-ignored).
3. Run the notebooks in order: `05D_antonio.ipynb` → `05D_john.ipynb` (set `RUN_TRAINING = True`) → `05D_sultan.ipynb`. Each one reads the previous part's artifacts from `models/` and `outputs/`. On CPU, the baseline takes about 65 min and the three fine-tuning runs about 105 min. Task 3 takes about 20 min, because it only runs inference plus the bonus feature extraction.

Every notebook was executed top to bottom with TensorFlow 2.16.2 / Keras 3.15.1 / NumPy 1.26.4. `05D_sultan.ipynb` checks SHA-256 hashes to confirm that John's three models were trained from Antonio's exact baseline checkpoint.

---

## Original course lab notes

MNIST Convolutional Neural Network (CNN) Lab

Learning Objectives:

- Understand the architecture and training process of Convolutional Neural Networks (CNNs) using Keras and TensorFlow.
- Learn how to preprocess image data for use in deep learning models.
- Compare the performance of CNNs to dense (fully connected) neural networks on the MNIST digit classification task.
- Gain experience with model evaluation, prediction, and saving/exporting models in modern Keras.

Instructions:

This notebook provides a step-by-step guide to building, training, and evaluating a CNN for the MNIST handwritten digit dataset. You will:

- Explore the MNIST dataset and visualize sample images.
- Build and train a CNN model for digit classification.
- Compare the CNN's performance to a dense neural network.
- Practice making predictions and interpreting model outputs.
- Learn about saving and exporting models in Keras 3.

Assignment Preparation:

This notebook is your starting point for a future assignment on Convolutional Neural Networks and image classification.

- You will use the concepts and code patterns from this lab to tackle a more advanced classification problem: distinguishing between images of dogs and cats.
- Make sure you understand each step, as you will be asked to adapt and extend this workflow for the dogs/cats dataset in your assignment.

Next Steps:

- Look at the 11 topics in the **ConvolutionalNeuralNetworks notebook**.
- Hit the links in the table, run the demos, and understand the CNN architectures.
- Open and read the 7 notebooks in the **CourseNotebooks folder**.
- Execute all the code cells and answer the challenge questions in each notebook.
- Experiment with changing the model architecture, training parameters, or data preprocessing to see how it affects performance.
- Save your work and keep this notebook for reference when you begin the dogs/cats classification assignment.

----------------------------------------

Happy Learning!

If you have questions, refer to the Keras and TensorFlow documentation or ask your instructor for guidance.
