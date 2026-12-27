# UCS551 Mini Project: Requirements and Working Notes

**Course:** UCS551, Conversational AI: Accelerated Data Science
**Title:** End-to-End Data Science Pipeline using Machine Learning and Deep Neural Networks
**Source:** Lab Assignment / Mini Project PDF, 8 pages

- **Part A** is what the PDF says. Page numbers are in brackets.
- **Part B** is our own notes: lab code style, conflicts, risks. These are not from the PDF.

---

# PART A: WHAT THE PDF REQUIRES

## A1. Problem statement [p1]

- Pick a **real-world classification problem**, *preferably* in an Indian regional language (Punjabi, Hindi, Bengali, Tamil, Telugu, Marathi, Gujarati).
- **Collect and annotate** a dataset, do EDA and preprocessing, then build ML and DL models.
- Implement a **DNN from scratch**. Experiment with activation functions, optimizers and regularization. Compare it with traditional ML.
- **High accuracy is not the only goal.** The project must investigate how design choices affect performance, convergence, computational efficiency and generalization.

## A2. Tasks

### Task 1: Data collection and annotation [p1]
- [ ] Identify a real-world problem and clearly define its objectives
- [ ] Collect data by web scraping, APIs, surveys or other relevant sources
- [ ] Document the data sources, collection methodology and annotation procedure
- [ ] Ensure data privacy, ethical collection and compliance with source usage policies

### Task 2: EDA and preprocessing [p1]
- [ ] Find and handle missing values, duplicate samples and inconsistent data
- [ ] Analyse class distribution and statistical properties
- [ ] Text normalization, tokenization, removal of irrelevant information, stopword removal (wherever applicable)
- [ ] Handle class imbalance (if required)
- [ ] Visualize important characteristics of the dataset
- [ ] Split into **training, validation and testing** sets

### Task 3: Feature extraction and dimensionality reduction [p2]
- [ ] Implement and compare **at least two** feature representations (for text, e.g. BoW and TF-IDF)
- [ ] Investigate feature selection or dimensionality reduction (such as Chi-square, Mutual Information, PCA or Truncated SVD)
- [ ] Compare models **with and without** feature selection / dimensionality reduction

### Task 4: Traditional ML models [p2]
- [ ] Implement **at least four** suitable classifiers. Listed: K-Nearest Neighbors, Decision Tree, Random Forest, Naive Bayes
- [ ] Tune hyperparameters with Grid Search, Random Search or equivalent, using **cross-validation on the training data**
- Libraries are allowed here: Scikit-learn, RAPIDS or others.

### Task 5: DNN from scratch [p2-3]
Fully connected network in **NumPy only**. No deep learning framework and no automatic differentiation library.

| Done | Component | Requirement |
|---|---|---|
| [ ] | Network architecture | Configurable number of hidden layers and neurons |
| [ ] | Weight initialization | Random, Xavier **and** He |
| [ ] | Forward propagation | Matrix operations |
| [ ] | Activation functions | Sigmoid, Tanh, ReLU **and** Leaky ReLU |
| [ ] | Output activation | Sigmoid or Softmax |
| [ ] | Loss function | Binary or Categorical Cross-Entropy |
| [ ] | Backward propagation | Manual computation of gradients |
| [ ] | Parameter updates | Update weight matrices and bias vectors |
| [ ] | Mini-batch training | Batch generation, shuffling and training |
| [ ] | Prediction | Class prediction on unseen data |
| [ ] | Performance monitoring | Training **and** validation loss **and** accuracy |

- Changing the number of layers or neurons must not require rewriting the implementation.
- **NOT PERMITTED for the scratch implementation: TensorFlow, Keras, PyTorch, JAX, Scikit-learn's MLPClassifier.**

### Task 6: Optimizers from scratch [p3]
- [ ] 1. Batch Gradient Descent
- [ ] 2. Stochastic Gradient Descent
- [ ] 3. Mini-Batch Gradient Descent
- [ ] 4. Gradient Descent with Momentum
- [ ] 5. RMSProp
- [ ] 6. Adam

**Must** compare them on:
- [ ] Convergence rate
- [ ] Training time
- [ ] Number of parameter updates
- [ ] Training and validation loss
- [ ] Classification performance
- [ ] Stability of the training process

Rules for the comparison:
- Use the **same architecture, same initial weights and same dataset partitions**.
- Report the **learning rate, batch size and computational budget** for each experiment.

### Task 7: Hyperparameter tuning of the DNN [p3-4]

| Hyperparameter | Suggested values |
|---|---|
| Number of hidden layers | 1, 2, 3, 4 |
| Neurons per hidden layer | 16, 32, 64, 128 |
| Learning rate | 0.1, 0.01, 0.001, 0.0001 |
| Batch size | 16, 32, 64, 128 |
| Number of epochs | 50, 100, 200 |
| Activation function | Sigmoid, Tanh, ReLU, Leaky ReLU |
| Weight initialization | Random, Xavier, He |
| Optimization algorithm | Mini-Batch GD, Momentum, RMSProp, Adam |
| Momentum coefficient | 0.8, 0.9, 0.99 |

- [ ] Write **our own** tuning procedure for the scratch DNN
- [ ] Choose the configuration by **validation performance**
- An exhaustive search is not required. Random Search or systematic experimentation is fine.

### Task 8: Regularization and generalization [p4]
Implement from scratch:
- [ ] L1 regularization
- [ ] L2 regularization
- [ ] Inverted dropout
- [ ] Early stopping

Then:
- [ ] Analyse overfitting and underfitting with training and validation learning curves
- [ ] Compare the network before and after regularization

### Task 9: Evaluation and comparative analysis [p4-5]
Evaluate **all** ML and DL models on the **same independent test set**:
- [ ] Accuracy
- [ ] Precision
- [ ] Recall
- [ ] F1-score (Macro and Weighted)
- [ ] Confusion matrix
- [ ] ROC-AUC, wherever applicable
- [ ] Training and inference time
- [ ] Comparative analysis of the results
- [ ] **Error analysis (must do):** identify misclassified samples and discuss possible reasons

Suggested results table:

| Model | Accuracy | Macro F1 | Training time | Inference time |
|---|---|---|---|---|
| Logistic Regression | | | | |
| Decision Tree | | | | |
| Random Forest | | | | |
| SVM | | | | |
| DNN – Mini-Batch GD | | | | |
| DNN – Momentum | | | | |
| DNN – RMSProp | | | | |
| DNN – Adam | | | | |
| DNN – Best configuration | | | | |

## A3. Suggested project ideas [p5-6]

| No. | Project | Labels | Possible data sources |
|---|---|---|---|
| 1 | Punjabi News Classification | Politics, Sports, Agriculture, Entertainment, Business, Education | Regional news websites |
| 2 | Punjabi Sentiment Analysis | Positive, Negative, Neutral | Public reviews and comments |
| 3 | Emotion Detection in Regional Languages | Happiness, Sadness, Anger, Fear, Surprise, Neutral | Public comments and dialogues |
| 4 | Punjabi-English Code-Mixed Language Identification | Punjabi, English, Code-mixed | Public social media text |
| 5 | Offensive Language Detection in Punjabi | Offensive, Non-offensive | Public online comments |
| 6 | Agricultural Query Classification in Punjabi | Irrigation, Fertilizers, Crop Diseases, Weather, Market Prices | Agricultural portals and farmer queries |
| 7 | Intent Classification for a Punjabi Conversational Agent | Admission, Fees, Hostel, Examination, Placement | FAQs and manually collected queries |
| 8 | Punjabi Headline Clickbait Detection | Clickbait, Non-clickbait | Regional news portals |
| 9 | Question Classification in Hindi or Punjabi | Who, What, When, Where, Why, How | Educational websites and FAQs |
| 10 | Regional Language Product Review Classification | Positive, Negative, Neutral | E-commerce reviews where collection is permitted |
| 11 | Punjabi Dialect Identification | Majhi, Malwai, Doabi, Puadhi | Consented surveys and regional literature |
| 12 | Punjabi Sentence Type Classification | Declarative, Interrogative, Imperative, Exclamatory | Regional literature and educational resources |
| 13 | Punjabi News Headline Sentiment Classification | Positive, Negative, Neutral | Punjabi newspapers |
| 14 | Romanized Punjabi Text Classification | Punjabi, Hindi, English, Mixed | Public comments and consented surveys |
| 15 | Punjabi Handwritten Character Recognition | Gurmukhi characters | Manually collected handwriting samples |
| 16 | Punjabi Spam Message Detection | Spam, Non-spam | Consented message collections and public examples |
| 17 | Regional Language Complaint Classification | Electricity, Water, Roads, Sanitation, Public Transport | Public grievance portals and surveys |
| 18 | Educational Question Difficulty Classification | Easy, Moderate, Difficult | Regional language textbooks and question banks |

## A4. Recommended projects [p6-7]

| Project | What to do | Difficulty | Noted strength |
|---|---|---|---|
| **Punjabi News Classification** | Collect **3,000–5,000** headlines or articles across categories. Compare **word-level and character-level TF-IDF** using ML and scratch DNN models | Easy to moderate | Good data availability |
| **Punjabi Agricultural Query Classification** | Build a dataset of farmer queries: crop diseases, irrigation, fertilizers, government schemes, weather, market prices. Can later serve as an agricultural chatbot's intent module | Moderate | High societal relevance |
| **Punjabi Dialect Identification** | Collect and annotate Majhi, Malwai, Doabi and Puadhi sentences. Test whether character N-grams and neural networks can tell dialects apart | Advanced | High research potential |
| **Intent Classification for a Regional Language Chatbot** | Collect Punjabi or Hindi queries on university admissions, academics, examinations, hostels, placements. Include spelling variations, paraphrases and code-mixed sentences | Moderate | Direct conversational AI application |
| **Emotion Detection in Punjabi Text** | Manually annotate Punjabi sentences by emotion. Investigate class imbalance, ambiguous expressions and limits of traditional features | Moderate to advanced | High research potential |

## A5. Plots for the final report [p7-8]

**Mandatory:**
- [ ] Optimizer comparison (Mini-batch GD, Momentum, Adam)
- [ ] Overfitting analysis (training loss vs validation loss)
- [ ] Activation function comparison
- [ ] ML vs. DNN performance

**Additional ("should include"):**
- [ ] Learning rate comparison
- [ ] Batch size comparison
- [ ] Confusion matrices
- [ ] Class distribution
- [ ] Regularization comparison
- [ ] Training time comparison

Plots must come from **our actual experimental results**. The ordering in the teacher's illustration is not an expected outcome.

## A6. Submission: one ZIP file per group [p8]

| Done | Deliverable | Contents |
|---|---|---|
| [ ] | Raw dataset | Original collected data **with source information** |
| [ ] | Processed dataset | Cleaned and annotated dataset |
| [ ] | Data collection code | Scripts for API access or web scraping |
| [ ] | Preprocessing notebook | Data cleaning, EDA, feature extraction |
| [ ] | ML notebook | ML implementation and hyperparameter tuning |
| [ ] | DNN notebook | Complete scratch neural network |
| [ ] | Optimization module | Scratch optimizers |
| [ ] | Experimental results | Tables, graphs, comparative analysis |
| [ ] | Project report | Methodology, experiments, observations, conclusions |

---

# PART B: OUR WORKING NOTES (NOT FROM THE PDF)

## B1. Rule for all code: match the lab files

The deep learning lab is the main reference.

- Architecture: `nn_arch=[{'layer_units':30,'activation':'none'},{'layer_units':5,'activation':'relu'},...]`
- Functions: `initialize_parameters`, `forward_propagation`, `compute_cost`, `relu_backward`, `sigmoid_backward`, `backward_propagation`, `update_parameters`, `training`
- Names: `parameters['W'+str(l)]`, `parameters['B'+str(l)]`, `forward_cache['Z'+str(l)]`, `forward_cache['A'+str(l)]`, `grads['dW'+str(l)]`, `grads['dB'+str(l)]`, `dA_prev`, `AL`, `lr`, `costs`
- Data shape: features x examples (`X_train.T`)
- Plain functions and `for` loops, no classes. Tuning uses nested loops and a `best_model` dictionary.
- Text: `preprocess(text)` with `re.sub`, then `preprocessed_docs`, then `CountVectorizer`
- Feature selection: `SelectKBest_chi2_scratch(df,k)` pattern, scratch first, then built-in
- Evaluation: `metrics.classification_report`, `metrics.confusion_matrix`
- Scraping: `requests` + `BeautifulSoup(html_content,'html.parser')`, `find`, `find_all`

## B2. What the labs and slides cover, and what is new

| Requirement | In course files? |
|---|---|
| Forward/backward propagation, ReLU, sigmoid, binary cross-entropy | Yes, DL lab |
| Random init (x 0.01), full-batch gradient descent | Yes, DL lab |
| Xavier init, tanh, Leaky ReLU, softmax with cross-entropy (`dZ=S-Y`) | Slides only |
| BoW, chi-square, information gain, PCA, SVD, K-NN, Naive Bayes | Yes, labs |
| TF-IDF | Named in Lab 3(b), no code in the part we have |
| He init, mini-batches, SGD, Momentum, RMSProp, Adam | **New** |
| L1, L2, inverted dropout, early stopping | **New** |
| Decision Tree, Random Forest, Logistic Regression, SVM, cross-validation | **New** (library use is allowed) |

New parts will be written in the same style as the lab functions.

## B3. Conflicts and gaps in the PDF

1. **ML models differ.** Task 4 lists K-NN, Decision Tree, Random Forest, Naive Bayes. The Task 9 table lists Logistic Regression, Decision Tree, Random Forest, SVM. **Safe plan: run all six.**
2. **Optimizers differ.** Task 6 needs six. The mandatory plot names three and the results table four. **Safe plan: include all six in the plot and table.**
3. **Agriculture labels differ.** Idea 6 has five labels. The recommended version adds government schemes.
4. **The example plots are missing.** Page 7 has headings and legends but no images.
5. **Not stated:** deadline, group size, marks, and report format or length. Ask the teacher.

## B4. Things that will go wrong if we are not careful

1. **Keras is in the DL lab but banned for the scratch DNN.** Leave it out of the DNN notebook.
2. **The lab's text cleaning is for English only.** For Punjabi/Hindi:
   - `re.sub(r'[^a-zA-Z0-9]',' ',text)` deletes all the text. Use the script's Unicode range (Gurmukhi: `\u0A00-\u0A7F`).
   - `word.isalpha()` is False for words with vowel signs, so they would be dropped.
   - `token_pattern='(?u)\\b\\w+\\b'` splits words at vowel signs. Use a whitespace pattern such as `r'\S+'` after cleaning.
   - `PorterStemmer` and the English stopword list do not apply. We need a stopword list for the language.
3. **The lab picks its best model on the test set.** Here, tune on validation and use the test set once at the end.
4. **The lab network often fails to learn** with small random weights. Compare Random, Xavier and He over several seeds, and report failed runs.
5. **Fit on training data only:** vocabulary, TF-IDF, scaling, chi-square and SVD.
6. **Remove duplicates before splitting,** or the same headline can land in both train and test.
7. **Save each item's URL, source and collection date while scraping.** The raw dataset must include source information. Check each site's terms and robots.txt first.
8. **"Annotated" matters.** If labels come from website sections, say so, and manually check a sample.

## B5. Decisions and status

**Topic:** Sentiment detection in Punjabi-English mixed comments in Roman letters. Labels: 0 negative, 1 neutral, 2 positive.

**Data plan**
- Yadav et al. 2020 (4,812 comments): training, validation and main test set (70/15/15).
- Our own 2026 YouTube comments (up to about 1,500 to label): second test set, to see if the model works on new comments.
- Instagram is not used, because collecting other people's comments breaks its rules.

**Status**
- [x] Labs, slides and brief reviewed; topic and dataset chosen; 38 videos chosen
- [x] Task 1 code and language classifier written
- [x] Task 2 done on the Yadav data
- [x] Tasks 3 to 9 done, with all outputs and graphs in `results/`
- [x] Report written (`Project_Report.docx`)

**Left for us**
- [ ] Run Task 1 with the API key
- [ ] Label the comments (two people) and run Task 1, Step 6
- [ ] Check `language_check.csv` and run `Language_Classifier.ipynb` again
- [ ] Run Tasks 2, 3 and 9 again
- [x] AI use is disclosed in section 10 of the report
- [ ] Fill the yellow parts of the report
- [ ] Ask the teacher about the deadline, group size, and use of the Yadav data
- [ ] Replace the API key, and leave `youtubeapi.ipynb` out of the ZIP

**Main decisions**
- Features: TF-IDF words + characters, best 2000 by chi-square (chosen with 5-fold cross-validation)
- Oversampling on training data only, and inside each fold
- Final network: 3 layers of 32, Leaky ReLU, Xavier, RMSProp, lr 0.0001, batch 16, dropout 0.5
- Main measure: macro F1. The test set is used only in Task 9.
