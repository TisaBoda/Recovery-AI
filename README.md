# RecoverAI 🏥

An AI-powered post-discharge healthcare platform that monitors patients after hospital discharge.

## Features
- 🤖 AI Chatbot (Groq API — LLaMA 3.1) for patient recovery guidance
- 🩺 Symptom logging with red-flag detection
- 📊 ML pipelines — disease classification, sentiment analysis, readmission risk prediction
- 💊 Medication tracking & adherence
- 📋 AI-generated recovery assessments & discharge plans
- 💬 Real-time doctor ↔ patient messaging
- 🚨 Automated emergency email alerts (Nodemailer) to doctors on red-flag symptoms
- 🏥 Hospital staff dashboard with patient overview, alerts, and recovery scores

## Tech Stack
- **Frontend:** HTML, CSS, Vanilla JS
- **Backend:** Node.js, Express.js
- **AI:** Groq API (LLaMA 3.1-8b-instant)
- **ML:** Python, Flask, scikit-learn
- **Database:** PostgreSQL
- **Auth:** JWT + bcrypt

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

### 4. Create `.env` file
```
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

### 5. Start ML server (Terminal 1)
```bash
cd ml
python serve.py
```

### 6. Start Node server (Terminal 2)
```bash
node api.js
```

### 7. Open browser
```
http://localhost:3000
```
