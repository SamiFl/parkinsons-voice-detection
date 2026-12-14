# Parkinson's Disease Detection from Voice Data

Can short voice recordings tell people with Parkinson's disease apart from healthy people, and which voice features matter most? In this notebook I train four classifiers on biomedical voice measurements and then use feature importance to find the strongest predictors.

I did this project for a first-year data science module at Swansea University.

## Results

| Model | Test accuracy | Recall (healthy) | Recall (Parkinson's) |
| --- | --- | --- | --- |
| k-nearest neighbours | 94.9% | 0.71 | 1.00 |
| Random Forest | 94.9% | 0.71 | 1.00 |
| SVM (RBF kernel) | 89.7% | 0.43 | 1.00 |
| Linear SVM | 87.2% | 0.57 | 0.94 |

Permutation importance (on the k-NN model) and Random Forest feature importance both rank **PPE, spread1, spread2, MDVP:Fo and MDVP:Flo** among the strongest predictors. All five describe the pitch of the voice and how it varies. This matches clinical research that treats pitch period entropy (PPE) as a key marker of Parkinson's.

## Limitations

These numbers come from a small dataset, so read them with care:

- **Small test set.** It holds 39 recordings, only 7 of them from healthy people.
- **Speakers overlap between training and testing.** Each person has about 6 recordings, and the random split can put recordings from the same person in both sets. The models may partly recognise speakers rather than the disease, so the accuracy is likely optimistic.
- **Class imbalance.** 75% of recordings come from people with Parkinson's. Always guessing "Parkinson's" would already score 82% on this test set.
- **One split.** The results come from a single 80/20 split, with no cross-validation.

Next steps would be to split by person, use cross-validation, and retrain on only the five top features.

## What's in the notebook

1. Exploratory analysis: class balance, a correlation heatmap and box plots of every feature by class
2. Preprocessing: an 80/20 train/test split and feature standardisation
3. Training and evaluating Linear SVM, SVM, k-NN and Random Forest models, with confusion matrices
4. Feature importance with permutation importance and Random Forest importances
5. Conclusions and limitations

## Running it

You need Python 3.10+.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook parkinsons_voice_detection.ipynb
```

The notebook reads the data from `data/parkinsons.data`, so run it from the repository root.

## Data

The data is the [UCI Parkinson's dataset](https://archive.ics.uci.edu/dataset/174/parkinsons): 195 sustained-vowel recordings from 31 people, 23 of them with Parkinson's, with 22 voice measurements each. It is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

> Max A. Little, Patrick E. McSharry, Stephen J. Roberts, Declan A. E. Costello and Irene M. Moroz. 2007. Exploiting Nonlinear Recurrence and Fractal Scaling Properties for Voice Disorder Detection. *BioMedical Engineering OnLine* 6, 23. https://doi.org/10.1186/1475-925X-6-23

## Built with

Python, pandas, scikit-learn, seaborn, Matplotlib and Jupyter.
