# Sentiment Detection in Romanised Punjabi-English Comments
UCS551 Mini Project. Labels: 0 negative, 1 neutral, 2 positive.

## Install
```
pip install numpy pandas scipy scikit-learn matplotlib seaborn nltk requests jupyter
```

## Run in this order
| # | Notebook | Brief | Time |
|---|---|---|---|
| 1 | `Language_Classifier.ipynb` | Task 1 | 1 min |
| 2 | `Task1_Data_Collection.ipynb` (needs an API key in `youtubeapi.ipynb`) | Task 1 | 5 min, then labelling |
| 3 | `Task2_EDA_Preprocessing.ipynb` | Task 2 | 1 min |
| 4 | `Task3_Task4_Features_ML_Models.ipynb` | Tasks 3, 4 | 15 min |
| 5 | `Optimizers.ipynb` (loaded by the others) | Task 6 | seconds |
| 6 | `Task5_DNN_Scratch.ipynb` | Task 5 | seconds |
| 7 | `Task6_Optimizer_Comparison.ipynb` | Task 6 | 10 min |
| 8 | `Task7_Hyperparameter_Tuning.ipynb` | Task 7 | 15 min |
| 9 | `Task8_Regularization.ipynb` | Task 8 | 15 min |
| 10 | `Task9_Evaluation.ipynb` | Task 9 | 5 min |

All notebooks except Task 1 already contain their outputs.

## After labelling our own comments
Run Task 1 (Step 6), Task 2, Task 3 and Task 9 again. Tasks 5 to 8 do not need to be run again, because the new comments are used only as a second test set.

## Submission files
| Deliverable in the brief | File |
|---|---|
| Raw dataset | `yadav2020_original.csv`, `raw_youtube_comments.csv` (made by Task 1), `youtube_videos.csv` |
| Processed dataset | `processed_dataset.csv`, `train.csv`, `train_balanced.csv`, `val.csv`, `test.csv` |
| Data collection code | `Task1_Data_Collection.ipynb`, `Language_Classifier.ipynb` |
| Preprocessing notebook | `Task2_EDA_Preprocessing.ipynb` |
| ML notebook | `Task3_Task4_Features_ML_Models.ipynb` |
| DNN notebook | `Task5_DNN_Scratch.ipynb` |
| Optimization module | `Optimizers.ipynb` |
| Experimental results | `results/`, Tasks 6 to 9 |
| Project report | `Project_Report.docx` |

**Do not submit `youtubeapi.ipynb` if it contains your key.**
