# RecoverAI 

An AI-powered post-discharge healthcare platform that monitors patients after hospital discharge, detects red-flag symptoms, and keeps doctors informed in real time.

---

## Features

- **AI Chatbot** — Groq API (LLaMA 3.1-8b-instant), scoped strictly to post-discharge recovery guidance
- **Symptom Logging** — red-flag detection with automated emergency email alerts to all hospital staff via Nodemailer
- **ML Pipeline** (Python/Flask on port 5000):
  - Disease classification from symptom text (cosine similarity + TF-IDF)
  - Red-flag / severity detection (keyword model)
  - Sentiment analysis with distress scoring (Naive Bayes + TF-IDF)
  - Readmission risk prediction (Random Forest, 0–100%)
- **AI Recovery Assessment** — Groq generates surgery-specific questionnaires; answers are scored and auto-flagged if high risk
- **AI Discharge Plan Generator** — structured bullet-point recovery plan tailored to diagnosis, surgery, and medications
- **Medication Tracking** — add medications, log taken/missed, view adherence stats
- **Real-time Messaging** — patient ↔ hospital staff direct messaging with unread badge counts
- **Hospital Staff Dashboard** — patient list, red-flag alerts feed, symptom trend chart, edit/delete patients, assessment overview
- **Patient Dashboard** — chat, symptom log, medications, recovery quiz, discharge plan, messaging

---

## Tech Stack

| Layer | Technology |
|---|---|
| Frontend | HTML, CSS, Vanilla JS |
| Backend | Node.js, Express.js |
| AI | Groq API — LLaMA 3.1-8b-instant |
| ML Server | Python 3, Flask, scikit-learn |
| Database | PostgreSQL |
| Auth | JWT + bcrypt |
| Email Alerts | Nodemailer (Gmail) |
| Security | express-rate-limit, validator (XSS/CSRF mitigation) |

---

## Project Structure

```
RecoveryAI/
├── api.js                  # Express server — all REST API routes
├── package.json
├── .env                    # Environment variables (not committed)
├── public/
│   ├── index.html          # Landing page
│   ├── auth-patient.html   # Patient login/register
│   ├── auth-hospital.html  # Hospital staff login/register
│   ├── patient-dashboard.html
│   ├── hospital-dashboard.html
│   ├── app.js              # Frontend JS
│   └── style.css
└── ml/
    ├── serve.py            # Flask ML API (port 5000)
    ├── train.py            # Model training scripts
    ├── requirements.txt
    ├── data/
    │   └── Diseases_Symptoms.csv
    └── models/             # Pre-trained .pkl files
        ├── disease_matrix.pkl
        ├── tfidf_vectorizer.pkl
        ├── red_flag_model.pkl
        ├── sentiment_classifier.pkl
        ├── sentiment_tfidf.pkl
        ├── sentiment_le.pkl
        ├── readmission_risk_model.pkl
        └── disease_lookup.pkl
```

---

## Setup

### 1. Clone the repo
```bash
git clone https://github.com/your-username/RecoveryAI.git
cd RecoveryAI
```

### 2. Install Node dependencies
```bash
npm install
```

### 3. Install Python dependencies
```bash
cd ml
pip install -r requirements.txt
```

### 4. Create `.env` file in the project root
```env
PORT=3000
GROK_API_KEY=your_groq_api_key
DB_HOST=localhost
DB_PORT=5432
DB_NAME=recoverai
DB_USER=postgres
DB_PASSWORD=your_db_password
JWT_SECRET=your_jwt_secret
ALERT_EMAIL=your_gmail@gmail.com
ALERT_EMAIL_PASS=your_gmail_app_password
ALLOWED_ORIGIN=http://localhost:3000
```

> For `ALERT_EMAIL_PASS`, use a [Gmail App Password](https://myaccount.google.com/apppasswords), not your regular password.

### 5. Set up PostgreSQL
Create a database named `recoverai`. Tables are auto-created on first run.

```sql
CREATE DATABASE recoverai;
```

### 6. Start the ML server (Terminal 1)
```bash
cd ml
python serve.py
```
Runs on `http://localhost:5000`

### 7. Start the Node server (Terminal 2)
```bash
node api.js
# or for development:
npm run dev
```
Runs on `http://localhost:3000`

### 8. Open in browser
```
http://localhost:3000
```

---

## ML Endpoints (port 5000)

| Method | Endpoint | Description |
|---|---|---|
| POST | `/predict/disease` | Symptom text → top 3 diseases + treatments |
| POST | `/predict/redflag` | Symptom text → severity + flagged boolean |
| POST | `/predict/sentiment` | Chat message → sentiment + distress score |
| POST | `/predict/readmission` | Patient stats → readmission risk % |
| GET | `/health` | Health check |

---

## API Endpoints (port 3000)

### Auth
| Method | Route | Description |
|---|---|---|
| POST | `/api/auth/register` | Register patient or hospital staff |
| POST | `/api/auth/login` | Login |

### Patient
| Method | Route | Description |
|---|---|---|
| GET/POST | `/api/patient/symptoms` | Log or fetch symptom history |
| GET/POST | `/api/patient/medications` | Manage medications |
| POST | `/api/patient/medication-log` | Log taken/missed dose |
| GET | `/api/patient/medication-adherence` | Adherence stats |
| GET/PUT | `/api/patient/profile` | View or update patient profile |
| GET | `/api/patient/chat-history` | Fetch AI chat history |
| POST | `/api/chat` | Send message to AI chatbot |
| POST | `/api/patient/quiz/generate` | Generate recovery assessment questions |
| POST | `/api/patient/quiz/evaluate` | Evaluate quiz answers, get score |
| GET | `/api/patient/assessments` | Past assessment results |
| GET/POST | `/api/patient/discharge-plan` | Generate or fetch discharge plan |
| GET | `/api/patient/doctors` | List hospital staff to message |

### Hospital Staff
| Method | Route | Description |
|---|---|---|
| GET | `/api/hospital/patients` | All patients (filterable by status) |
| GET | `/api/hospital/alerts` | Flagged symptom alerts |
| GET | `/api/hospital/stats` | 14-day symptom trend data |
| GET | `/api/hospital/assessments` | All patient assessment scores |
| GET | `/api/hospital/patient/:id` | Patient detail + symptoms + meds |
| PUT | `/api/hospital/patient/:id` | Edit patient info / profile |
| DELETE | `/api/hospital/patient/:id` | Delete patient |
| GET | `/api/hospital/message-inbox` | Patients with message threads |

### Messaging (both roles)
| Method | Route | Description |
|---|---|---|
| POST | `/api/messages/send` | Send a message |
| GET | `/api/messages/thread/:other_id` | Full conversation thread |
| GET | `/api/messages/unread` | Unread message count |

---

## Database Schema

| Table | Purpose |
|---|---|
| `users` | Patients and hospital staff accounts |
| `patient_profiles` | Diagnosis, surgery type, discharge date, risk level |
| `symptom_logs` | Logged symptoms with severity and flagged status |
| `chat_logs` | AI chatbot conversation history |
| `medications` | Patient medication list |
| `medication_logs` | Taken/missed dose records |
| `recovery_assessments` | Quiz scores and risk levels |
| `discharge_plans` | AI-generated discharge plan text |
| `messages` | Patient ↔ staff direct messages |

---

## Security

- JWT authentication on all protected routes (Authorization header — CSRF-safe by design)
- Rate limiting: 20 req/15 min on auth routes, 100 req/min on API routes
- Input sanitization via `validator` (XSS prevention on all user-supplied data in emails)
- Content-Type enforcement on all mutation routes (blocks form-based CSRF)
- Groq API URL hardcoded — no user-supplied URLs (prevents SSRF)
- Passwords hashed with bcrypt (10 rounds)

---

## License

MIT
