# TALÖVSIS AI Assistant

**TALÖVSIS** steht für *Trägerübergreifendes, autonom lernendes, ÖPNV-berücksichtigendes Vertretungsmanagement-System für Inklusion – Schulbegleitung*. Das Forschungsprojekt entwickelt einen KI-gestützten Demonstrator, der Träger der Schulbegleitung bei der kurzfristigen Organisation von Vertretungen unterstützt. Auf Basis verfügbarer Mitarbeitender und offener Begleitbedarfe werden geeignete Zuordnungen vorgeschlagen. Dabei berücksichtigt das System unter anderem Qualifikation und Eignung, zeitliche Verfügbarkeit, Mobilität und Reisezeiten, Entfernung sowie bisherige Einsatzerfahrungen.

Dieses Repository enthält den KI- und Optimierungskern des TALÖVSIS-Demonstrators. Der Python-Code ruft relevante Planungsdaten aus den angebundenen Fachsystemen ab, bereitet sie auf und erzeugt unter Berücksichtigung fachlicher Randbedingungen mehrere mögliche Vertretungszuordnungen. Ergänzende lernende und erklärende Komponenten dienen dazu, ungewöhnliche Zuordnungen zu erkennen und die erzeugten Empfehlungen nachvollziehbar bereitzustellen. Das Repository bildet damit insbesondere das Backend des AI Assistant ab und nicht die vollständige Fachanwendung beziehungsweise deren Benutzeroberfläche.

## Setup (For Linux - also deployable on Windows with small adaptations)



### Install UV for Virtual Environment (Recommended)

Full installation instructions for UV: [https://docs.astral.sh/uv/getting-started/installation/#standalone-installer](https://docs.astral.sh/uv/getting-started/installation/#standalone-installer)

`curl -LsSf https://astral.sh/uv/install.sh | sh`

### Install Supported Python Version (3.11)

`uv python install 3.11`

### Clone Git Repository

`git clone https://github.com/Bizis-Thowl/TAL-VSIS-AI_Assistant.git`

### Setup Virtual Environment

`cd TAL-VSIS-AI_Assistant`  
`uv venv .venv`  
`source .venv/bin/activate`  
`uv pip install -r requirements`

### Setup config and .env



#### config

The configuration can be adapted for the live- or test-system via
the variables. Additionally, it can be specified a specific date for the run, or alternatively provided `relevant_test_date = False`

In the first run, the relatively static data is fetched. Whenever changes occur to the basic data, the cache should be updated (delete + restart).

#### .env

There is a file called `.env_example` create a copy of it and name it `.env`. Then fill in the necessary entries (REQUEST_INFO).

### Store and Update Necessary Data

To save all vertretungsfälle from a starting date to an end date. Also, extract necessary information from the vertretungsfälle and prepare the data to be used in the main script:

```
python test2.py
```



### Train Machine Learning Model (iForest)

```
python train_iforest.py
```

For the fairness experiment, train from the existing planner-assignment cache
without API calls or SHAP generation:

```powershell
.venv/Scripts/python.exe train_iforest.py --cached-data
.venv/Scripts/python.exe analysis.py
.venv/Scripts/python.exe run_client_day_log_analysis.py --log-dir data/analysis_iforest_client_day_logs_optimal
```

To rebuild `data/final_dataset.csv` from the full March 3–May 29 human
baseline, run `.venv/Scripts/python.exe rebuild_human_training_export.py`
before training. This uses run 0005's served human client-days and local
source caches. Experience counts and priority come from the human baseline;
remaining features are reconstructed from cached employee, client, distance,
and substitution records. The export retains rows with unavailable features,
which training excludes. The prior export is backed up on the first rebuild.

The `default-iforest` variant uses the same weights as `default`, plus an
abnormality weight of 200. `iforest-high` uses the same default weights with
an abnormality weight of 1000 (five times higher). Other variants use zero
abnormality weight. Rerunning `analysis.py` resumes the same run, skips completed
variant-days, and runs new variants with their own initially empty experience
history. If a new variant is interrupted, its saved days are skipped on resume.
Change that weight in `analysis.py`; simulation dates, output directory,
solver time limit and worker count are configured in `config.py`.
The current experiment intentionally trains on evaluation-period assignments.
The model stays fixed during simulation; each variant maintains its own
simulated experience history. New logs use a separate directory so previous
runs are preserved and all variants start with consistent histories.

iForest inference runs once per variant/day on all eligible pairs, using the
training feature order. The minimized penalty is the negative sample score,
multiplied by the assignment variable and weight. Per-client logs include
`objective_abnormality`. Zero-weight variants skip inference and feature
preparation. SHAP explainers are loaded only when requested and are optional
for models trained with `--cached-data`.

Simulation uses OR-Tools minimum-cost flow (`simulation_solver_backend` in
`config.py`). The current constraints form a one-to-one assignment problem;
flow capacities enforce the same eligibility and exclusivity rules, and edge
costs use the exact same integer weighted objective, including unassigned
penalties and iForest scores. Flow returns an optimal solution without CP-SAT's
branch-and-bound search. Tied optima can select different assignments and thus
change later experience histories. A fresh output directory ending in `_optimal`
keeps these results separate from earlier time-limited feasible solutions.

Interrupted simulations resume from their saved CSV results. Startup reconciles
completion markers and reconstructs each variant's experience history from the
CSV assignments, including results saved before a checkpoint failure. Checkpoints
use unique temporary files and bounded retries for Windows file locks; the large
experience checkpoint is saved once per day. Duplicate or inconsistent CSV panels
are rejected to prevent an unsafe resume.

`main.py` and objective-bounded alternative recommendations retain CP-SAT.
The flow path rejects modified constraints or objectives: additional scheduling
rules must use CP-SAT or be explicitly represented in the flow formulation.
For CP-SAT, each solve uses one worker to avoid CPU oversubscription and the
180-second time limit still applies. Run regression checks with
`.venv/Scripts/python.exe -m unittest discover -s tests -v`.



## Running the Code (Continuously)

```
python main.py
```



## Bonus



### Analysis

To run a basic data analysis you can run the jupyter notebook `analysis.ipynb`. The file `analysis.py` contains further methods that can be used and adapted in the notebook, as well as extended for deeper and broader data analysis.
