# Sentiment Detection in Romanised Punjabi-English Comments

Many Punjabi speakers write online in English letters and mix the two languages:

> *Bai podcast vadia c, love you*

This project reads a comment like this and predicts if it is **negative (0)**, **neutral (1)** or **positive (2)**.

It is hard for a computer for three reasons:
- **Spelling is not fixed.** *vadia*, *vadiya* and *wadiya* are the same word.
- **Two languages** appear in one sentence.
- **Little labelled data** exists for Roman Punjabi.

Made for UCS551, Conversational AI: Accelerated Data Science.

## How it works
1. **Collect:** get comments from 38 Punjabi YouTube videos with the YouTube Data API. A language classifier keeps the Punjabi ones.
2. **Clean:** remove links, tags and duplicates, change emojis to words, and correct common spellings.
3. **Turn text into numbers:** TF-IDF on words and on pieces of 2 to 5 letters, so different spellings still look similar. Chi-square keeps the best 2,000 features.
4. **Train:** compare six machine learning models with a deep neural network **written from scratch in NumPy**.
5. **Test:** compare all models on the same 688 unseen comments and study the mistakes.

The network supports any number of layers, four activation functions, three weight initializations, six optimizers (Batch GD, SGD, Mini-Batch GD, Momentum, RMSProp and Adam), L1, L2, dropout and early stopping.

## Results
Macro F1 gives the three classes equal importance.

| Model | Accuracy | Macro F1 |
|---|---|---|
| Always guessing negative | 43.0% | 0.201 |
| Decision Tree | 59.9% | 0.587 |
| Random Forest | 65.4% | 0.636 |
| K-NN | 68.2% | 0.646 |
| SVM | 69.5% | 0.679 |
| Logistic Regression | 70.2% | 0.680 |
| Naive Bayes | 70.5% | 0.682 |
| Scratch network, settings chosen by tuning | 71.8% | 0.695 |
| **Scratch network with RMSProp** | **72.2%** | **0.704** |

![Machine learning models against the neural networks](results/ml_vs_dnn.png)

**What we found**
- The scratch network scores highest, but its lead over the best ML models is small enough to be chance.
- The learning rate and the optimizer matter most. RMSProp and Adam are the most stable.
- Overfitting is the main problem. Dropout and early stopping both reduce it by about half.
- Neutral comments are the hardest: 42% are predicted wrong.

## Data
*Note: Dataset files are excluded from this repository (code-only submission). To reproduce from scratch, download the public datasets from the sources below or collect YouTube comments using notebook 2.*

| Source | Used for |
|---|---|
| [Yadav et al. (2020)](https://github.com/gptansh/Bilingual_Sentiment_Analysis_Pun-En), 4,812 labelled Punjabi-English comments | Training, validation and testing |
| Our own YouTube comments | Second test set |
| SentiMix, IIIT-H Hindi-English and NLTK English tweets | Training the language classifier |

Usernames of commenters are not saved. **Some comments in the data contain abusive language.**

## Run it
```
pip install numpy pandas scipy scikit-learn matplotlib seaborn nltk requests jupyter
```

| Order | Notebook | What it does | Time |
|---|---|---|---|
| 1 | `Language_Classifier.ipynb` | Separates Punjabi, Hindi and English | 1 min |
| 2 | `Task1_Data_Collection.ipynb` | Collects YouTube comments and makes the labelling sheets | 5 min, then labelling |
| 3 | `Task2_EDA_Preprocessing.ipynb` | Explores, cleans and splits the data | 1 min |
| 4 | `Task3_Task4_Features_ML_Models.ipynb` | Makes the features and tunes six ML models | 15 min |
| 5 | `Optimizers.ipynb` | Six optimizers from scratch (loaded by the others) | seconds |
| 6 | `Task5_DNN_Scratch.ipynb` | Neural network from scratch | seconds |
| 7 | `Task6_Optimizer_Comparison.ipynb` | Compares the optimizers | 10 min |
| 8 | `Task7_Hyperparameter_Tuning.ipynb` | Finds good network settings | 15 min |
| 9 | `Task8_Regularization.ipynb` | Reduces overfitting | 15 min |
| 10 | `Task9_Evaluation.ipynb` | Final test and error analysis | 5 min |

All notebooks already contain their saved outputs, and the graphs and tables are in `results/`.

**To run notebook 2,** make a notebook called `youtubeapi.ipynb` in this folder with one cell:
```python
API_key='PASTE_YOUR_KEY_HERE'
```
It is not in this repository, because an API key must stay private.

**After labelling new comments,** run Task 1 (Step 6), Task 2, Task 3 and Task 9 again.
