# Cross-Subject EEG Eye-State Classification (Berger Effect)

Cross-subject classification of **Eyes Open** vs. **Eyes Closed** resting-state EEG on the PhysioNet `eegmmidb` dataset (`Subjects 1–10`, `160 Hz`, standardized 10-10 montage via `mne.datasets.eegbci.standardize`). The project demonstrates the classic **Berger Effect**—increased occipital alpha-band (`8–12 Hz`) power when eyes are closed—and evaluates whether simple Welch PSD bandpower features generalize to unseen subjects.

## Visual Walkthrough

### 1. The Berger Effect — Subject 1 (`Oz`)
Raw Eyes Open vs. Eyes Closed EEG traces (`5–10 s`, `160 Hz`) recorded at occipital electrode `Oz`.

![Eyes Open vs. Eyes Closed EEG on Oz (Subject 1)](fig0_berger_effect_subject1.png)

### 2. Band-Pass Filtering (`1–40 Hz`) — Subject 1 (`Oz`)
Raw vs. zero-phase FIR band-pass filtered (`1.0–40.0 Hz`) Eyes Closed EEG trace (`5–10 s`), removing slow baseline drift and high-frequency noise prior to spectral estimation.

![Raw vs. 1–40 Hz Filtered EEG on Oz (Subject 1)](fig1_raw_vs_filtered.png)

### 3. Alpha Power Across All 10 Subjects (`Oz`)
Distribution of raw alpha power (`8–12 Hz`, µV²) and relative alpha power (`Alpha / Total 1–30 Hz`) across all 600 2-second epochs (`300` Eyes Open, `300` Eyes Closed). Relative normalization compresses extreme subject-level amplitude outliers while preserving clear separation between states.

![Raw vs. Relative Alpha Power Boxplots Across 10 Subjects](fig2_alpha_sanity_check.png)

### 4. Random Forest Evaluation (`Oz`, Test Subjects S9–S10)
Confusion matrix on held-out subjects `S9–S10` (`120` epochs) alongside Gini feature importances from the model trained on `S1–S8` (`480` epochs).

![Random Forest Confusion Matrix and Gini Feature Importance](fig3_model_evaluation.png)

## Dataset & Pipeline

- **Source:** PhysioNet EEG Motor Movement/Imagery Database (`eegmmidb` v1.0.0), fetched automatically via `mne.datasets.eegbci.load_data`.
- **Subset:** Subjects `1–10`, Runs `1` (Eyes Open, label `0`) and `2` (Eyes Closed, label `1`).
- **Signal Specs:** `160.0 Hz` sampling rate, ~`61 s` per run (`9,760` samples, `0.000–60.994 s`), converted from Volts to microvolts (`µV`).
- **Filtering:** Zero-phase FIR band-pass filter (`1.0–40.0 Hz`) via MNE.
- **Epoching:** Non-overlapping `2 s` windows (`320` samples/epoch) → `30` epochs/run → `60` epochs/subject → **`600` total epochs** (`300` Eyes Open, `300` Eyes Closed, `0` missing values).
- **Spectral Features (8 per epoch):** Welch PSD (`scipy.signal.welch`, `fs=160.0`, `nperseg=256`), integrated with `scipy.integrate.trapezoid`:
  - Absolute bandpower (`µV²`): `Delta` (`1–4 Hz`), `Theta` (`4–8 Hz`), `Alpha` (`8–12 Hz`), `Beta` (`13–30 Hz`)
  - Relative bandpower (proportion of `1–30 Hz` total power): `Delta_Rel`, `Theta_Rel`, `Alpha_Rel`, `Beta_Rel`
- **Channels Compared:** `Oz` (occipital, primary Berger Effect site) and `Fp1` (frontal comparison channel).

## Results

### Subject-Level Holdout (`Train: S1–S8` [480 epochs] | `Test: S9–S10` [120 epochs])

| Model / Split | Channel | Features | Train Accuracy | Test Accuracy |
| :--- | :--- | :--- | :---: | :---: |
| Decision Tree (`random_state=42`) | `Oz` | All 8 | `100.00%` | `76.67%` |
| Random Forest (`n_estimators=100, random_state=42`) | `Oz` | All 8 | `100.00%` | `79.17%` |
| Random Forest (`n_estimators=100, random_state=42`) | `Fp1` | All 8 | — | `80.00%` |
| Random Forest (Naive 80/20 random split — leaky baseline) | `Oz` | All 8 | — | `77.50%` |
| Random Forest (`Alpha_Rel` only) | `Oz` | 1 | — | `66.67%` |
| Random Forest (`Alpha_Rel` only) | `Fp1` | 1 | — | `62.50%` |

**`Oz` Confusion Matrix (`S9–S10`, 120 epochs):**
- Eyes Open (true `0`, `n = 60`): `57` predicted Eyes Open, `3` predicted Eyes Closed (`95.0%` class recall).
- Eyes Closed (true `1`, `n = 60`): `22` predicted Eyes Open, `38` predicted Eyes Closed (`63.3%` class recall).
- Overall accuracy: `95 / 120 = 79.17%`.

**Per-Subject Test Accuracy (`S9` vs. `S10`):**
- `S9`: `Oz` **`73.33%`** | `Fp1` **`85.00%`**
- `S10`: `Oz` **`85.00%`** | `Fp1` **`75.00%`**

### 10-Subject Leave-One-Group-Out (LOGO) Cross-Validation

Using `LeaveOneGroupOut` grouped by `Subject` (`RandomForestClassifier(n_estimators=100, random_state=42)`):

| Channel | Mean Accuracy ± Std |
| :--- | :---: |
| `Oz` (occipital) | **`73.67% ± 10.82%`** |
| `Fp1` (frontal) | **`69.33% ± 9.32%`** |

### Gini Feature Importance (`S1–S8` Random Forest)

| Feature | `Oz` | `Fp1` |
| :--- | :---: | :---: |
| `Alpha` | `0.194` | `0.168` |
| `Alpha_Rel` | `0.187` | `0.189` |
| `Delta_Rel` | `0.143` | `0.095` |
| `Theta_Rel` | `0.110` | `0.091` |
| `Beta_Rel` | `0.106` | `0.109` |
| `Beta` | `0.102` | `0.114` |
| `Theta` | `0.080` | `0.119` |
| `Delta` | `0.079` | `0.115` |

## Key Findings & Honest Limitations

1. **Alpha drives predictions, but isn't sufficient alone:** `Alpha` and `Alpha_Rel` rank #1 and #2 in Gini importance on `Oz` (combined `0.381`) and `Fp1` (combined `0.357`). However, using `Alpha_Rel` alone drops holdout accuracy from `79.17%` to `66.67%` on `Oz` (and `80.00%` to `62.50%` on `Fp1`), showing that multi-band spectral context matters.
2. **Small holdout splits can mislead:** On `S9–S10` alone, `Fp1` slightly edges out `Oz` (`80.00%` vs. `79.17%`) due to subject-specific variance (`S9`: `85.00%` on `Fp1` vs. `73.33%` on `Oz`). Under full 10-subject LOGO CV, occipital `Oz` outperforms frontal `Fp1` (`73.67% ± 10.82%` vs. `69.33% ± 9.32%`), matching neurophysiological expectations for the Berger Effect.
3. **High inter-subject variance & overfitting:** Both Decision Tree and Random Forest reach `100.00%` training accuracy with default depth while LOGO CV exhibits ~`±10%` standard deviation across subjects. The `Oz` model also shows asymmetric errors on `S9–S10` (missing `22/60` Eyes Closed epochs vs. `3/60` Eyes Open epochs).
4. **Scope & potential artifact confounds:** Single-channel analysis (`Oz` or `Fp1`) without ICA/EOG artifact removal means frontal `Fp1` accuracy likely captures blink/ocular EMG differences alongside cortical activity. Feature normalization is computed per epoch (`1–30 Hz` total power), and only 10 of 109 `eegmmidb` subjects are analyzed.

## Repository Contents

| File | Description |
| :--- | :--- |
| `EEG_Berger_Effect.ipynb` | End-to-end notebook: PhysioNet download, preprocessing, visualization, Welch PSD feature extraction, evaluation, and `Oz` vs. `Fp1` LOGO CV |
| `fig0_berger_effect_subject1.png` | Raw Eyes Open vs. Eyes Closed EEG trace on `Oz` (Subject 1, `5–10 s`) |
| `fig1_raw_vs_filtered.png` | Raw vs. `1–40 Hz` filtered Eyes Closed EEG trace on `Oz` (Subject 1, `5–10 s`) |
| `fig2_alpha_sanity_check.png` | Raw vs. relative alpha power boxplots across Subjects `1–10` |
| `fig3_model_evaluation.png` | Random Forest confusion matrix (`S9–S10`) and Gini feature importance |

Running `EEG_Berger_Effect.ipynb` reproduces all four figures as well as `eeg_bandpower_10subjects.csv` and `eeg_bandpower_10subjects_fp1.csv`.

## Reproducing the Analysis

```bash
pip install mne numpy pandas scipy scikit-learn matplotlib seaborn
jupyter notebook EEG_Berger_Effect.ipynb
```

Running the notebook downloads Subjects `1–10` (runs `1` and `2`, ~`2.4 MB` per subject) directly from PhysioNet via MNE, extracts the `Oz` and `Fp1` feature CSVs, saves all four figures (`300 dpi`), and reproduces the holdout and LOGO CV evaluations.
