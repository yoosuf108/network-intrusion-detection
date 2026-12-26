# SecureNet AI: Network Intrusion Detection using CNN-LSTM

CSE-685 project, Yoosuf S and Viju B. Rebuilt from the project
report, slides and screenshots after the original copy was lost.

## Run it

You need Python 3.12, 3.13 or 3.14 (python.org) and internet for the first run. Later runs work offline.

- **Mac / Linux:** open Terminal in this folder and type `sh run.sh`
- **Windows:** double-click `run.bat`

Open the address it prints (normally http://127.0.0.1:5000), choose **Get Started**,
create an account and press **Start Simulation**. The trained model is included, so you
do not need the dataset or any training to show the project.

## Email alerts

Copy `.env.example` to `.env`, fill in your Gmail address and a Gmail **app password**
(not your normal password), then restart. Alerts go to `ALERT_EMAIL`, or to your
own Gmail if that is empty, not to the email people register with. An alert is sent when an attack is found with
confidence at or above the threshold, at most one per attack type per minute.
Never share your `.env` file.

## Files

| File | Report section | What it does |
|---|---|---|
| `preprocessing.py` | 4.1, Module 1 | Cleaning, Min-Max scaling, label encoding, sliding windows |
| `augmentation.py` | Modules 2 and 3 | Balanced sampling, SMOTE, scaling and noise, GAN |
| `model.py` | 4.2 | CNN-LSTM network, plus CNN-only for comparison |
| `train.py` | 4.4, 5.1, 5.2 | Training, evaluation, plots |
| `compare_models.py` | 5.3 | Decision Tree, SVM, ANN and CNN comparison |
| `app.py` | 4.4 | Website, login, simulation, SQLite log, email alerts |
| `models/` | | Trained model and measured results |
| `tests/` | | Automatic tests: `myenv/bin/python -m pytest` |

## How the model works

1. Each network flow becomes 68 numbers between 0 and 1.
2. Ten flows in a row form one sequence. The model classifies the last one.
3. The CNN looks for patterns among the features inside each flow.
4. The LSTM reads the ten flows in order and learns how traffic changes over time.
5. A softmax layer gives a probability for each of the 15 classes (normal + 14 attacks).

## Measured results

Tested on 477,650 flows that were kept out of training, with the natural mix of traffic.
Everything here comes from `models/metrics.json` and `models/comparison.json`.

| Model | Accuracy % | Macro F1 % | Attack precision % | Attack recall % |
|---|---|---|---|---|
| Decision Tree | 99.61 | 74.34 | 98.24 | 99.82 |
| SVM | 97.96 | 57.95 | 91.6 | 97.5 |
| ANN | 99.13 | 68.6 | 96.34 | 99.23 |
| CNN (only) | 99.36 | 74.53 | 97.96 | 98.77 |
| CNN-LSTM | 99.61 | 77.0 | 98.38 | 99.7 |

"Macro F1" gives every class equal weight, so it shows the weakness on rare attacks that
accuracy hides. "Attack" precision and recall only ask: attack or normal?

**These numbers are not the ones in the report.** The report gives 97.2%, the slides 96.8%
and the old website 97.4%. This is a newly trained model, so it has its own results.

Also checked: 13% of the test flows are identical to a training flow, mostly port scans.
Without them accuracy is 99.68%, so repeated flows do not explain the result. Port scan
detection alone drops from 99.8% to 91.6% on the 357 port scan flows that are new.

## Security of the website

- Passwords are stored as scrypt hashes; 5 wrong passwords lock that login for 5 minutes.
- Sessions are kept on the server: signing out ends them, and they expire after 12 hours.
- Every form and API call needs a CSRF token; database queries use parameters (no SQL injection).
- Security headers block injected scripts and showing the site inside another page.
- The mail server's certificate is checked before the Gmail app password is sent.
- The database and secret key files are readable only by your own computer account.
- The site uses plain HTTP and Flask's development server. That is fine on your own computer;
  do not put it on the internet like this.

## Limits to know before a viva

- A Decision Tree gets the same accuracy as CNN-LSTM on this dataset. CNN-LSTM is better
  on macro F1. The large gap in report table 5.3 was not reproduced.
- Rare classes are weak. SQL Injection has only 21 records in the whole dataset and
  none of the 8 in the test set were recognised. XSS and web brute force are often confused.
- The report mentions phishing and malware. CIC-IDS2017 has no phishing class; the
  nearest to malware are Bot and Infiltration.
- The simulation replays real test-set traffic. It does not capture live packets, and the
  IP addresses are made up because the dataset files contain none.
- The included model was trained with SMOTE. The GAN works but was not used for it.

## Train again (optional)

    myenv/bin/python download_dataset.py     # 860 MB
    myenv/bin/python train.py                # took about 8 minutes on 4 CPU cores
    myenv/bin/python compare_models.py       # took about 6 minutes

On Windows use `myenv\Scripts\python` instead of `myenv/bin/python`.
Add `--augment gan` to `train.py` to use the GAN for rare classes.

Dataset: CIC-IDS2017, Canadian Institute for Cybersecurity, University of New Brunswick.
