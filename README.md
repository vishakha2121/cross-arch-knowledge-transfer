# Cross-Architecture Knowledge Transfer

> Transfer knowledge from a large **CNN teacher** (ResNet / MobileNet) to a compact **student** (TinyViT / small CNN) using **Knowledge Distillation**, with a FastAPI backend, a React dashboard, a SQL database for history, and Gemini-powered insights.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-backend-009688)
![React](https://img.shields.io/badge/React-Vite-61DAFB)
![PyTorch](https://img.shields.io/badge/PyTorch-ML-EE4C2C)
![License](https://img.shields.io/badge/License-MIT-green)

---

## Table of Contents

1. [Overview](#1-overview)
2. [Key Features](#2-key-features)
3. [Tech Stack](#3-tech-stack)
4. [System Architecture](#4-system-architecture)
5. [Knowledge Distillation Methodology](#5-knowledge-distillation-methodology)
6. [Project Structure](#6-project-structure)
7. [Prerequisites](#7-prerequisites)
8. [Installation and Setup](#8-installation-and-setup)
9. [Environment Variables](#9-environment-variables)
10. [ML Pipeline: Step by Step](#10-ml-pipeline-step-by-step)
11. [Running the Application](#11-running-the-application)
12. [API Reference](#12-api-reference)
13. [Database Schema](#13-database-schema)
14. [Frontend Pages](#14-frontend-pages)
15. [Testing](#15-testing)
16. [Results](#16-results)
17. [Screenshots](#17-screenshots)
18. [Docker (Optional)](#18-docker-optional)
19. [Troubleshooting](#19-troubleshooting)
20. [Roadmap](#20-roadmap)
21. [Contributing](#21-contributing)
22. [License](#22-license)

---

## 1. Overview

Large models are accurate but slow and heavy. Small models are fast but usually less accurate. **Knowledge Distillation (KD)** closes this gap by training a small *student* model to imitate a large, pretrained *teacher* model.

This project focuses on **cross-architecture** distillation, meaning the teacher and student have *different* architectures (for example, a convolutional teacher and a transformer-based student). The system lets you:

- Train and evaluate the teacher and student models on CIFAR-10 / FashionMNIST.
- Extract and store teacher features for efficient distillation.
- Upload an image and get predictions from the student (and compare with the teacher).
- Visualize training curves, confusion matrices, and feature spaces (t-SNE / PCA).
- Generate natural-language descriptions and insights with the **Gemini API**.
- Keep a history of runs and predictions in a database.

---

## 2. Key Features

| Area | Feature |
|------|---------|
| **ML** | Teacher and student models, feature extraction, KL-divergence + MSE distillation loss, evaluation with confusion matrix |
| **Backend** | FastAPI REST API, SQLAlchemy ORM, Pydantic schemas, service-layer architecture, logging |
| **Frontend** | React + Vite + Tailwind, dark/light theme, drag-and-drop upload, interactive charts |
| **AI Insights** | Gemini-generated image descriptions and training insights |
| **Data** | Persistent history of uploads, predictions, and training runs |
| **Quality** | Unit tests for backend and ML modules, Jupyter notebooks for experiments |

---

## 3. Tech Stack

**Machine Learning**
- PyTorch, torchvision, (optional) timm for TinyViT
- NumPy, scikit-learn (t-SNE / PCA, metrics)
- Matplotlib / Seaborn for static plots

**Backend**
- Python 3.10+
- FastAPI, Uvicorn
- SQLAlchemy, Pydantic
- python-dotenv, Pillow
- Google Generative AI SDK (Gemini)

**Frontend**
- React 18 + Vite
- Tailwind CSS + PostCSS
- Axios, React Router
- A charting library (e.g., Recharts or Chart.js)

**Database**
- SQLite (default, zero-config) or PostgreSQL via `DB_URL`

**DevOps**
- Docker and docker-compose (optional)
- pytest

---

## 4. System Architecture

```
┌────────────────────┐        HTTP / JSON        ┌─────────────────────────────┐
│   React Frontend   │ ────────────────────────► │        FastAPI Backend      │
│  (Vite + Tailwind) │ ◄──────────────────────── │                             │
└────────────────────┘                           │  routes/  → HTTP endpoints  │
                                                 │  services/→ business logic  │
                                                 │  ml/      → models & training│
                                                 └──────┬──────────┬───────────┘
                                                        │          │
                                         ┌──────────────▼──┐   ┌───▼─────────────┐
                                         │  SQL Database   │   │  ml_artifacts/  │
                                         │ (history, runs) │   │ checkpoints,    │
                                         └─────────────────┘   │ features,metrics│
                                                               └───┬─────────────┘
                                                                   │
                                                          ┌────────▼────────┐
                                                          │   Gemini API    │
                                                          │ (descriptions)  │
                                                          └─────────────────┘
```

**Layering rules**
- `routes/` only handles HTTP concerns (validation, status codes).
- `services/` contains business logic and calls into `ml/`.
- `ml/` is framework-agnostic PyTorch code and can run without the web server.

More detail: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)

---

## 5. Knowledge Distillation Methodology

Let the teacher logits be `z_t`, the student logits `z_s`, the ground-truth label `y`, and the temperature `T`.

**Soft targets (response-based KD)**

```
p_t = softmax(z_t / T)
p_s = softmax(z_s / T)
L_KD = T² · KL(p_t || p_s)
```

**Hard-label loss**

```
L_CE = CrossEntropy(z_s, y)
```

**Feature-based loss (cross-architecture)**

Because teacher and student have different feature dimensions, a small projection layer `P` maps student features `f_s` into the teacher's feature space:

```
L_feat = MSE(P(f_s), f_t)
```

**Total loss**

```
L = α · L_KD + (1 − α) · L_CE + β · L_feat
```

| Hyperparameter | Meaning | Typical value |
|----------------|---------|---------------|
| `T` | Temperature, softens the teacher distribution | 2 to 6 |
| `α` | Weight between soft and hard loss | 0.5 to 0.9 |
| `β` | Weight of feature-matching loss | 0.1 to 1.0 |

Teacher features are extracted **once** and saved as `.npy` files, so the student can train without re-running the teacher every epoch. Note: if you use data augmentation, features must be extracted with the same augmentations, or the teacher must be run online instead.

More detail: [`docs/ML_METHODOLOGY.md`](docs/ML_METHODOLOGY.md)

---

## 6. Project Structure

```
cross-architecture-knowledge-transfer/
├── README.md
├── .gitignore
├── .env.example
├── LICENSE
├── requirements.txt
├── docker-compose.yml
│
├── docs/                    # Report, architecture, API reference, screenshots, diagrams
├── backend/                 # FastAPI app
│   ├── main.py              # App entry point
│   ├── config.py            # Settings / env loading
│   ├── database.py          # SQLAlchemy engine + session
│   ├── models.py            # ORM models
│   ├── schemas.py           # Pydantic schemas
│   ├── routes/              # upload, predict, training, gemini, history
│   ├── services/            # teacher, student, distillation, gemini, image, metrics
│   ├── ml/                  # models, dataset loader, losses, trainer, evaluator
│   ├── utils/               # logger, file handler, response builder
│   └── scripts/             # download dataset, extract features, train, evaluate
│
├── frontend/                # React + Vite + Tailwind
│   └── src/
│       ├── api/             # Axios client and API wrappers
│       ├── components/      # common, charts, upload, transfer, gemini
│       ├── pages/           # Dashboard, UploadPredict, KnowledgeTransfer, ...
│       ├── hooks/           # useUpload, useMetrics, useHistory, useGemini
│       ├── context/         # ThemeContext
│       └── utils/           # formatDate, constants, validators
│
├── database/                # schema.sql, seed.sql, migrations/
├── ml_artifacts/            # datasets, checkpoints, features, metrics, visualizations
├── uploads/                 # Runtime: user-uploaded images
├── logs/                    # Runtime: application logs
├── tests/                   # test_backend/, test_ml/
└── notebooks/               # Jupyter experiments
```

---

## 7. Prerequisites

| Tool | Version | Check |
|------|---------|-------|
| Python | 3.10 or newer | `python --version` |
| Node.js | 18 or newer | `node --version` |
| npm | 9 or newer | `npm --version` |
| Git | any recent | `git --version` |
| VS Code | latest | optional but recommended |
| Gemini API key | n/a | get one from Google AI Studio |
| GPU (optional) | CUDA-capable | training is much faster, CPU also works for CIFAR-10 |

---

## 8. Installation and Setup

### 8.1 Clone the repository

```bash
git clone https://github.com/<your-username>/cross-architecture-knowledge-transfer.git
cd cross-architecture-knowledge-transfer
```

### 8.2 Backend setup (Windows)

```cmd
python -m venv venv
venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

**macOS / Linux**

```bash
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

> For GPU training, install the CUDA build of PyTorch from <https://pytorch.org/get-started/locally/> before running `pip install -r requirements.txt`.

### 8.3 Frontend setup

```bash
cd frontend
npm install
copy .env.example .env        # Windows
# cp .env.example .env        # macOS / Linux
cd ..
```

### 8.4 Configure environment variables

```cmd
copy .env.example .env
```

Then open `.env` and fill in your values (see the next section).

### 8.5 Initialize the database

With SQLite (default), tables are created automatically on first run. For PostgreSQL:

```bash
psql -U <user> -d <dbname> -f database/schema.sql
psql -U <user> -d <dbname> -f database/seed.sql   # optional
```

---

## 9. Environment Variables

**Root `.env`**

```env
# Gemini
GEMINI_API_KEY=your_gemini_api_key_here

# Database (SQLite default)
DB_URL=sqlite:///./app.db
# PostgreSQL example:
# DB_URL=postgresql://user:password@localhost:5432/knowledge_transfer

# App
APP_ENV=development
UPLOAD_DIR=uploads
LOG_FILE=logs/app.log
CORS_ORIGINS=http://localhost:5173
```

**`frontend/.env`**

```env
VITE_API_URL=http://localhost:8000
```

> Never commit `.env`. It is already listed in `.gitignore`.

---

## 10. ML Pipeline: Step by Step

Run all commands from the **project root** with the virtual environment activated.

| Step | Command | Output |
|------|---------|--------|
| 1. Download dataset | `python -m backend.scripts.download_dataset` | `ml_artifacts/datasets/cifar10/` |
| 2. Prepare teacher | Train or load pretrained weights | `ml_artifacts/checkpoints/teacher/teacher_best.pth` |
| 3. Extract teacher features | `python -m backend.scripts.extract_teacher_features` | `ml_artifacts/features/*.npy` |
| 4. Train student with KD | `python -m backend.scripts.train_distillation` | `ml_artifacts/checkpoints/student/*.pth`, `ml_artifacts/metrics/training_metrics.json` |
| 5. Evaluate | `python -m backend.scripts.evaluate_models` | `evaluation_report.json`, `confusion_matrix.json` |

Notes:
- Run steps in order. Each step depends on the previous one's output.
- Checkpoints are saved every few epochs (e.g., `student_epoch_5.pth`) and the best one as `student_best.pth`.
- Visualizations (`tsne_before.png`, `tsne_after.png`, `loss_curve.png`) are written to `ml_artifacts/visualizations/`.

---

## 11. Running the Application

**Terminal 1: Backend**

```cmd
venv\Scripts\activate
uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```

- API root: <http://localhost:8000>
- Interactive docs (Swagger): <http://localhost:8000/docs>
- ReDoc: <http://localhost:8000/redoc>

**Terminal 2: Frontend**

```cmd
cd frontend
npm run dev
```

- App: <http://localhost:5173>

---

## 12. API Reference

Base URL: `http://localhost:8000`

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/upload` | Upload an image (multipart/form-data, field `file`). Returns the saved file id/path. |
| `POST` | `/predict` | Run the student (and optionally teacher) on an uploaded image. Returns top-5 predictions. |
| `GET` | `/metrics` | Return training metrics, evaluation report, and confusion matrix. |
| `POST` | `/train` | Start a distillation training run with given hyperparameters. |
| `POST` | `/gemini-describe` | Send an image or prediction to Gemini and return a text description or insight. |
| `GET` | `/history` | List past uploads, predictions, and training runs. |

**Example: predict**

```bash
curl -X POST http://localhost:8000/upload -F "file=@cat.jpg"
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" \
     -d '{"image_id": 1, "compare_with_teacher": true}'
```

**Standard response wrapper**

```json
{
  "success": true,
  "message": "Prediction complete",
  "data": { }
}
```

Full documentation: [`docs/API_REFERENCE.md`](docs/API_REFERENCE.md)

---

## 13. Database Schema

Suggested core tables (see `database/schema.sql`):

| Table | Key columns |
|-------|-------------|
| `uploads` | `id`, `filename`, `path`, `created_at` |
| `predictions` | `id`, `upload_id`, `model_name`, `top_label`, `confidence`, `top5_json`, `created_at` |
| `training_runs` | `id`, `epochs`, `temperature`, `alpha`, `beta`, `final_accuracy`, `status`, `started_at`, `finished_at` |
| `gemini_outputs` | `id`, `upload_id`, `prompt`, `response`, `created_at` |

Migrations live in `database/migrations/` (start with `001_initial.sql`).

---

## 14. Frontend Pages

| Page | Route | Purpose |
|------|-------|---------|
| Dashboard | `/` | Overview of models, accuracy, recent activity |
| Upload and Predict | `/predict` | Drag-and-drop image, view top-5 predictions |
| Knowledge Transfer | `/transfer` | Teacher vs student comparison, feature visualizer, explanation |
| Gemini Insights | `/gemini` | AI-generated descriptions and insights |
| Training History | `/history` | Table of past runs from the database |
| Metrics | `/metrics` | Loss and accuracy curves, confusion matrix |
| About | `/about` | Project background and credits |

---

## 15. Testing

```cmd
pip install pytest
pytest tests/ -v
```

- `tests/test_backend/`: upload, predict, Gemini (mocked), and history endpoints.
- `tests/test_ml/`: teacher model, student model, and distillation loss.

> Mock the Gemini API in tests so they run offline and do not consume quota.

---

## 16. Results

Fill this in after your own experiments. Do not publish numbers you have not measured.

| Model | Architecture | Params | Accuracy (%) | Inference (ms/img) |
|-------|--------------|--------|--------------|--------------------|
| Teacher | ResNet / MobileNet | _TBD_ | _TBD_ | _TBD_ |
| Student (no KD) | TinyViT / small CNN | _TBD_ | _TBD_ | _TBD_ |
| Student (with KD) | TinyViT / small CNN | _TBD_ | _TBD_ | _TBD_ |

---

## 17. Screenshots

| Dashboard | Upload and Predict |
|-----------|--------------------|
| ![Dashboard](docs/SCREENSHOTS/dashboard.png) | ![Upload](docs/SCREENSHOTS/upload_page.png) |

| Training Curves | Gemini Insights |
|-----------------|-----------------|
| ![Curves](docs/SCREENSHOTS/training_curves.png) | ![Gemini](docs/SCREENSHOTS/gemini_insights.png) |

---

## 18. Docker (Optional)

```bash
docker-compose up --build
```

This starts the backend, frontend, and database together. Make sure `.env` is configured first.

---

## 19. Troubleshooting

| Problem | Fix |
|---------|-----|
| `ModuleNotFoundError: backend` | Run commands from the project root and use `python -m backend...` |
| CORS error in browser | Add your frontend URL to `CORS_ORIGINS` in `.env` |
| `CUDA out of memory` | Reduce batch size or train on CPU |
| Gemini returns 401/403 | Check `GEMINI_API_KEY` and that the API is enabled for your key |
| `FileNotFoundError: teacher_best.pth` | Complete pipeline steps 1 to 3 first |
| Port already in use | Change the port: `--port 8001` (and update `VITE_API_URL`) |
| Empty `.ipynb` will not open | Create notebooks via VS Code "New Jupyter Notebook" instead of empty files |

---

## 20. Roadmap

- [ ] Add more teacher/student pairs (e.g., ViT teacher to CNN student)
- [ ] Support additional datasets (CIFAR-100, Tiny-ImageNet)
- [ ] Attention-transfer and relation-based distillation
- [ ] Model export to ONNX / TorchScript
- [ ] User authentication and per-user history
- [ ] CI pipeline with GitHub Actions

---

## 21. Contributing

1. Fork the repository.
2. Create a feature branch: `git checkout -b feature/your-feature`.
3. Commit your changes: `git commit -m "Add your feature"`.
4. Push the branch: `git push origin feature/your-feature`.
5. Open a Pull Request.

Please run `pytest` before submitting.

---

## 22. License

Distributed under the **MIT License**. See [`LICENSE`](LICENSE) for details.

---

## Acknowledgements

- Hinton et al., *Distilling the Knowledge in a Neural Network* (2015)
- PyTorch, FastAPI, React, and Tailwind CSS communities
- Google Gemini API