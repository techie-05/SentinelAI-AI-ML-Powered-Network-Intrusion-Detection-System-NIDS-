# 🛡️ SentinelAI

### AI/ML-Powered Network Intrusion Detection System

```{=html}
<p align="center">
```
`<strong>`{=html}Intelligent Network Monitoring • Machine Learning •
Live Threat Detection`</strong>`{=html}
```{=html}
</p>
```
```{=html}
<p align="center">
```
`<img src="https://img.shields.io/badge/Python-3.11-blue?logo=python&logoColor=white" alt="Python 3.11">`{=html}
`<img src="https://img.shields.io/badge/Machine%20Learning-Scikit--learn-orange" alt="Scikit-learn">`{=html}
`<img src="https://img.shields.io/badge/Network%20Capture-Scapy-green" alt="Scapy">`{=html}
`<img src="https://img.shields.io/badge/Dashboard-Streamlit-red?logo=streamlit" alt="Streamlit">`{=html}
`<img src="https://img.shields.io/badge/Database-SQLite-blue" alt="SQLite">`{=html}
```{=html}
</p>
```
**SentinelAI** is a Python-based Network Intrusion Detection System
(NIDS) that combines rule-based detection, machine learning, and live
network traffic monitoring.

It captures network packet metadata, groups packets into bidirectional
flows, extracts traffic features, and uses a Random Forest classifier to
label supported flows as **BENIGN** or **ATTACK**. A Streamlit dashboard
provides monitoring and prediction views, while SQLite stores flow-level
prediction records.

The project explores the practical integration of network security
techniques and machine learning. It is intended for educational and
research use, not as a production-grade enterprise security system.

------------------------------------------------------------------------

## 🎯 Project at a Glance

  Component              Implementation
  ---------------------- ------------------------------------------
  Detection approach     Rule-based detection + machine learning
  ML algorithm           Random Forest
  Training dataset       CICIDS2017
  Live packet capture    Scapy
  Flow analysis          Bidirectional flow aggregation
  Selected ML features   20
  Prediction classes     BENIGN / ATTACK
  Database               SQLite
  Dashboard              Streamlit
  Model evaluation       Stratified random split + Friday holdout
  Feature validation     Controlled synthetic PCAP comparison

## ✨ Key Features

-   **Rule-based detection:** Identifies configured suspicious network
    behaviours, including port-scanning and excessive-traffic patterns.
-   **ML-based classification:** Uses a trained Random Forest model to
    classify supported network flows as BENIGN or ATTACK.
-   **Live packet monitoring:** Displays packet metadata such as
    timestamps, IP addresses, ports, protocol, packet size, and TCP
    flags.
-   **Bidirectional flow analysis:** Groups packets into flows and
    calculates 20 selected features for model inference.
-   **Interactive dashboard:** Provides a Streamlit interface for
    network monitoring and detection results.
-   **Prediction logging:** Stores flow-level prediction information in
    SQLite.

------------------------------------------------------------------------

## 🏗️ System Architecture

SentinelAI is organized into three functional phases.

``` mermaid
flowchart TD
    A["Network Traffic"] --> B["Phase 1: Rule-Based Detection"]
    C["CICIDS2017 Dataset"] --> D["Phase 2: Model Training and Evaluation"]
    A --> E["Phase 3: Live Packet Capture"]

    B --> F["Rule-Based Alerts"]
    D --> G["Trained Random Forest Model"]

    E --> H["Scapy Packet Capture"]
    H --> I["Bidirectional Flow Extraction"]
    I --> J["20 Selected Flow Features"]
    G --> K["ML Inference"]
    J --> K
    K --> L["BENIGN / ATTACK Prediction"]
    L --> M["SQLite Prediction Storage"]

    F --> N["Streamlit Dashboard"]
    L --> N
    M --> N
```

### Phase 1 --- Rule-Based Intrusion Detection

Analyzes network traffic using predefined detection rules to identify
configured suspicious behaviour, including port-scanning and
excessive-traffic patterns. This mechanism operates independently of the
Phase 3 machine-learning pipeline.

### Phase 2 --- CICIDS2017 Model Training and Evaluation

Uses the CICIDS2017 dataset to train and evaluate a Random Forest
classifier.

Main steps:

1.  Load network traffic CSV files.
2.  Clean and preprocess selected features.
3.  Map original labels into BENIGN and ATTACK.
4.  Select the 20 features used by the live-compatible model.
5.  Train the Random Forest classifier.
6.  Evaluate the model using classification metrics and a separate
    holdout experiment.

### Phase 3 --- Live Flow-Based ML Detection

Connects live packet capture with machine-learning inference.

1.  Capture supported IPv4 traffic using Scapy.
2.  Group packets into bidirectional flows.
3.  Extract 20 selected flow features.
4.  Pass the features to the trained Random Forest model.
5.  Generate BENIGN or ATTACK predictions.
6.  Store flow-level prediction records in SQLite.

------------------------------------------------------------------------

## 📡 Live Packet Monitoring

The Live Packet Monitor displays metadata from individual packets
observed on the selected network interface.

  Field              Description
  ------------------ --------------------------------------------
  Timestamp          Packet capture time
  Source IP          Source network address
  Destination IP     Destination network address
  Source Port        Source transport port, when available
  Destination Port   Destination transport port, when available
  Protocol           TCP, UDP, ICMP, etc.
  Packet Size        Captured packet length
  TCP Flags          TCP control flags, when applicable

### Packet monitoring workflow

``` mermaid
flowchart LR
    A["Network Interface"] --> B["Scapy Capture"]
    B --> C["Packet Metadata Extraction"]
    C --> D["In-Memory Display Buffer"]
    D --> E["Live Streamlit Table"]
```

**Privacy design:** The packet monitor is implemented to extract packet
metadata rather than intentionally inspect or store packet payload
contents. Individual packet records are held in an in-memory display
buffer and are not written to the database by this monitor. Phase 3
separately stores flow-level prediction records.

The current packet monitor focuses on IPv4 traffic; IPv6 monitoring is
not implemented.

------------------------------------------------------------------------

## 🧠 Machine Learning Pipeline

The live-compatible Random Forest model uses 20 selected features:

1.  Destination Port
2.  Flow Duration
3.  Total Fwd Packets
4.  Total Backward Packets
5.  Total Length of Fwd Packets
6.  Total Length of Bwd Packets
7.  Fwd Packet Length Max
8.  Fwd Packet Length Min
9.  Fwd Packet Length Mean
10. Bwd Packet Length Max
11. Bwd Packet Length Min
12. Bwd Packet Length Mean
13. Flow Bytes/s
14. Flow Packets/s
15. SYN Flag Count
16. ACK Flag Count
17. FIN Flag Count
18. RST Flag Count
19. PSH Flag Count
20. URG Flag Count

The live inference pipeline uses the selected feature names and ordering
expected by the trained model.

``` mermaid
flowchart TD
    A["CICIDS2017 Dataset"] --> B["Data Cleaning"]
    B --> C["Binary Label Mapping"]
    C --> D["Feature Selection"]
    D --> E["Train / Test Split"]
    E --> F["Random Forest Classifier"]
    F --> G["Model Evaluation"]
    F --> H["Saved Model"]
    H --> I["Live Flow Features"]
    I --> J["BENIGN / ATTACK Prediction"]
```

------------------------------------------------------------------------

## 📊 Model Performance

### 1. Stratified Random Test Split

The live-compatible Random Forest model was evaluated on a stratified
random test split of CICIDS2017.

  Metric                      Result
  --------------------- ------------
  Accuracy                **99.54%**
  Attack Precision        **99.77%**
  Attack Recall           **99.30%**
  Attack F1-Score         **99.54%**
  False Positive Rate     **0.225%**

**Confusion matrix**

  Actual / Predicted     BENIGN   ATTACK
  -------------------- -------- --------
  BENIGN                 19,955       45
  ATTACK                    140   19,860

These results describe performance on a random split of CICIDS2017.
Because records from the same dataset collection can share traffic
characteristics across the split, these metrics should not be
interpreted as expected performance on unseen networks or real-world
traffic.

### 2. Friday Holdout Evaluation

A separate experiment trained on Monday--Thursday CICIDS2017 data and
evaluated on Friday traffic to investigate generalization to traffic
from a held-out day. The holdout model was saved separately; it did not
overwrite the original live-compatible model.

**Cleaned Friday holdout results**

  Metric                      Result
  --------------------- ------------
  Accuracy                **70.85%**
  Attack Precision        **96.56%**
  Attack Recall           **30.24%**
  Attack F1-Score         **46.06%**
  False Positive Rate      **0.75%**

**Detection recall by attack family**

  Traffic Category     Recall
  ------------------ --------
  DDoS                 63.18%
  PortScan              0.29%
  Bot                   0.00%

**Key finding:** The model performed strongly on the random split but
struggled with some attack categories in the Friday holdout experiment,
particularly PortScan and Bot traffic. This highlights a generalization
challenge and the need for further evaluation on different traffic
distributions and independent datasets.

**Important:** Both evaluations are offline CICIDS2017 experiments. They
do not establish real-world live detection accuracy.

------------------------------------------------------------------------

## 🧪 Feature Compatibility Validation

The live feature extractor was compared with the installed Python
`cicflowmeter` package using a controlled synthetic PCAP containing one
TCP flow and one UDP flow.

  Protocol      Matching Features
  ----------- -------------------
  TCP                       20/20
  UDP                       20/20
  **Total**             **40/40**

All 20 tested feature calculations matched for each of the two
controlled flows. This is a limited comparison against the Python
reference package for those synthetic examples; it does not establish
complete equivalence with the original Java CICFlowMeter implementation,
all traffic patterns, or flow timeout behaviour.

------------------------------------------------------------------------

## ✅ Unit Testing

The project includes tests for:

-   Phase 1 detection logic
-   Bidirectional flow feature extraction
-   Model loading and inference
-   Batch prediction
-   Phase 3 processing pipeline

**Previously recorded test result:** 23 passed, 0 failed. Re-run the
tests against the version you publish to confirm the current result.

Run tests locally:

``` bash
python -m unittest discover -s tests -p "test_*.py" -v
```

------------------------------------------------------------------------

## 🛠️ Technology Stack

  Technology      Purpose
  --------------- -----------------------------
  Python          Core development
  Scikit-learn    Machine learning
  Random Forest   Binary classification
  Scapy           Packet capture and analysis
  Pandas          Dataset processing
  NumPy           Numerical operations
  SQLite          Prediction storage
  Streamlit       Interactive dashboard
  Joblib          Model serialization
  Git & GitHub    Version control

------------------------------------------------------------------------

## 📁 Project Structure

``` text
SentinelAI/
│
├── app.py
├── README.md
├── requirements.txt
├── .gitignore
├── LICENSE                 # Optional; include only if you choose a license
│
├── screenshots/            # Add screenshots from your actual application
│   ├── dashboard.png
│   ├── live_packet_monitor.png
│   └── model_evaluation.png
│
├── sentinel/
│   ├── __init__.py
│   ├── capture.py
│   ├── config.py
│   ├── database.py
│   ├── detector.py
│   ├── live_features.py
│   ├── live_model.py
│   ├── model.py
│   ├── phase3_capture.py
│   ├── phase3_store.py
│   └── schema.py
│
├── models/
│   └── cicids2017/
│       ├── live_compatible_rf.joblib
│       ├── live_feature_columns.json
│       ├── live_model_metrics.json
│       ├── evaluation_metrics.json
│       ├── feature_columns.json
│       ├── friday_holdout_metrics.json
│       └── friday_holdout_cleaned_metrics.json
│
├── tests/
│   ├── test_detection_phase1.py
│   ├── test_live_features.py
│   ├── test_live_model.py
│   ├── test_live_model_batch.py
│   └── test_phase3_pipeline.py
│
└── tools/
    ├── offline_demo.py
    ├── train_cicids2017.py
    ├── train_live_model.py
    ├── validate_friday_holdout.py
    └── validate_friday_holdout_cleaned.py
```

This is the intended layout. Keep the README structure synchronized with
the files actually committed to the repository. The `screenshots/` and
`LICENSE` entries are optional until you add them.

------------------------------------------------------------------------

## 🚀 Installation and Usage

### Prerequisites

-   Python 3.11
-   Git
-   Npcap installed on Windows for live packet capture
-   Appropriate permissions for packet capture
-   CICIDS2017 CSV files if you want to retrain the model

### 1. Clone the repository

Replace `YOUR_GITHUB_USERNAME` with your GitHub username.

``` bash
git clone https://github.com/YOUR_GITHUB_USERNAME/SentinelAI.git
cd SentinelAI
```

### 2. Create and activate a virtual environment

``` bash
python -m venv .venv
```

Windows PowerShell:

``` powershell
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

``` bash
python -m pip install -r requirements.txt
```

For compatibility with the serialized model, use the scikit-learn
version with which it was saved. The inspected model metadata indicates
scikit-learn 1.6.1; ensure `requirements.txt` pins a compatible version,
for example:

``` text
scikit-learn==1.6.1
```

Keep the other dependencies listed in your project's `requirements.txt`.

### 4. Start the dashboard

``` bash
python -m streamlit run app.py
```

Open the local address shown by Streamlit, normally:

``` text
http://localhost:8501
```

### 5. Start live packet monitoring

1.  Run the application with the required packet-capture permissions.
2.  Select the appropriate network interface.
3.  Open the **Live Packet Monitor** tab.
4.  Click **Start Monitoring**.
5.  View incoming packet metadata.
6.  Click **Stop Monitoring** when finished.

The included trained live-compatible model is used for Phase 3
inference. The CICIDS2017 dataset is needed for model retraining, not
for ordinary inference with the included model.

------------------------------------------------------------------------

## 🔐 Privacy and Responsible Use

SentinelAI is designed for authorized network monitoring and educational
research.

-   The live packet monitor extracts packet metadata rather than
    intentionally inspecting or storing payload content.
-   Individual packet monitor records are held in memory for display.
-   Phase 3 stores flow-level prediction records in SQLite.
-   IP addresses, ports, timestamps, and flow metadata can still be
    sensitive.
-   Do not commit local databases, PCAP files, datasets containing
    sensitive information, or personal network captures.
-   Only monitor networks for which you have explicit permission.

------------------------------------------------------------------------

## ⚠️ Current Limitations

-   Model evaluation is based on CICIDS2017, not a comprehensive
    independent real-world benchmark.
-   Random train-test splits may overestimate performance on unseen
    traffic patterns.
-   Friday holdout results show weak detection of PortScan and Bot
    traffic.
-   The ML classifier produces binary BENIGN/ATTACK predictions, not
    detailed attack-family classifications.
-   Live detection accuracy has not been established through
    comprehensive real-world attack testing.
-   The packet monitor currently focuses on IPv4 traffic.
-   The project is intended for research and education, not as a
    production-grade enterprise NIDS.

------------------------------------------------------------------------

## 🔮 Future Improvements

-   Improve generalization to unseen attack patterns.
-   Evaluate on additional independent network datasets.
-   Explore multi-class attack classification.
-   Improve low-volume and distributed attack detection.
-   Add alert severity and investigation workflows.
-   Extend live packet monitoring to IPv6.
-   Expand integration and live-capture testing.
-   Investigate model monitoring and decision-threshold optimization.

------------------------------------------------------------------------

## 👨‍💻 Author

**Parth Ravriya**

GitHub: <https://github.com/techie-05>

------------------------------------------------------------------------

## 📄 License

No license is specified by default. If you want others to use, modify,
and distribute this project, choose and add an appropriate open-source
license. Do not claim a license until its file is included in the
repository.

------------------------------------------------------------------------

```{=html}
<p align="center">
```
`<strong>`{=html}SentinelAI --- Bringing Machine Learning and Network
Security Together.`</strong>`{=html}
```{=html}
</p>
```
