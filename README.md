# Spotify Genre Classification & Audio Feature Analysis

Audio-feature analysis of 114,000 Spotify tracks across 114 genres, with a genre classifier trained on 20 of them, using machine learning and statistical analysis of Spotify API audio features.

## Key Highlights

- **114,000 tracks** across 114 genres (1,000 per genre) — perfectly balanced dataset
- **Genre classification** with Random Forest and Gradient Boosting (20-class problem)
- **Top-1, Top-3, and Top-5 accuracy** metrics for practical recommendation use
- **PCA genre clustering** visualizes genre separation in audio feature space
- **ANOVA, Pearson correlation, and t-tests** validate all findings
- **15 publication-quality visualizations** in a 17-section Word document

## Tools & Technologies

| Category | Tools |
|---|---|
| **Language** | Python 3 |
| **Data Analysis** | pandas, NumPy |
| **Visualization** | matplotlib, seaborn |
| **Statistical Testing** | scipy (ANOVA, Pearson correlation, t-test) |
| **Machine Learning** | scikit-learn (Random Forest, Gradient Boosting, PCA, StandardScaler) |
| **Report Generation** | python-docx |

## Project Structure

```
spotify-genre-classification/
├── README.md
├── genre_analysis/
│   ├── analyze.py                                    # Full analysis pipeline
│   ├── Spotify_Genre_Classification_Report.docx      # Final report
│   └── figures/                                      # All generated charts (15 figures)
```

## Dataset

**Source:** [Spotify Tracks Dataset](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset) (Kaggle, ODbL 1.0)

To reproduce:
1. Download the dataset from Kaggle and place `dataset.csv` in the project root
2. Install dependencies: `pip install pandas numpy matplotlib seaborn scipy scikit-learn python-docx`
3. Run: `python genre_analysis/analyze.py`

## Report Sections

1. Executive Summary
2. Introduction & Objectives
3. Data Overview & Methodology
4. Popularity Analysis
5. Audio Feature Distributions
6. Feature Correlation Analysis
7. Genre Audio Profiles
8. Musical Key, Tempo & Duration
9. Explicit Content & Mode Analysis
10. Energy vs. Danceability
11. PCA: Genre Clustering
12. What Drives Popularity?
13. Statistical Significance Testing
14. Machine Learning: Genre Classification
15. Key Findings & Recommendations
16. Limitations & Future Research
17. Appendix

## Key Findings

- **Audio features carry some genre information** — the classifier picks the right genre 48.6% of the time across 20 genres (random guessing: 5%). The other 94 genres were not modelled
- **Top-5 accuracy is strong** — practical for recommendation systems where suggesting similar genres is acceptable
- **PCA reveals genre clusters** — classical and hip-hop occupy distinct regions, while pop/rock overlap
- **Popularity is acoustic-independent** — streaming success depends on non-acoustic factors (artist fame, playlisting, marketing)
- **Known limit:** duplicate tracks were not removed before splitting the data, so accuracy may be overstated
- **All statistical tests significant** — ANOVA confirms real audio differences across genres

## Author

Rebecca Wu
