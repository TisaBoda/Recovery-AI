require("dotenv").config();

const express = require("express");
const axios = require("axios");
const bcrypt = require("bcryptjs");
const jwt = require("jsonwebtoken");
const { Pool } = require("pg");
const path = require("path");
const cors = require("cors");
const nodemailer = require("nodemailer");
const rateLimit = require("express-rate-limit");
const validator = require("validator");

// ===============================
// EMAIL SETUP
// ===============================
const mailer = nodemailer.createTransport({
  service: "gmail",
  auth: { user: process.env.ALERT_EMAIL, pass: process.env.ALERT_EMAIL_PASS },
});

async function sendEmergencyAlert(patientName, patientEmail, symptoms, severity) {
  try {
    const staff = await pool.query("SELECT email FROM users WHERE role='hospital_staff'");
    if (!staff.rows.length) return;
    const toList = staff.rows.map(s => s.email).join(", ");
    // Sanitize all values before embedding in email HTML (fixes XSS CWE-79)
    const safeName = validator.escape(String(patientName));
    const safeEmail = validator.escape(String(patientEmail));
    const safeSymptoms = validator.escape(String(symptoms));
    const safeSeverity = validator.escape(String(severity));
    await mailer.sendMail({
      from: `"RecoverAI Alerts" <${process.env.ALERT_EMAIL}>`,
      to: toList,
      subject: `Emergency Alert - ${safeName} needs immediate attention`,
      html: `
        <div style="font-family:sans-serif;max-width:520px;margin:auto;border:1px solid #e0e0e0;border-radius:12px;overflow:hidden">
          <div style="background:#c62828;padding:20px 24px">
            <h2 style="color:white;margin:0">Red-Flag Emergency Alert</h2>
          </div>
          <div style="padding:24px">
            <p style="margin:0 0 16px">A patient has logged a <strong>${safeSeverity}</strong> symptom that requires immediate attention.</p>
            <table style="width:100%;border-collapse:collapse">
              <tr><td style="padding:8px 12px;background:#fafafa;font-weight:600;width:140px">Patient</td><td style="padding:8px 12px">${safeName}</td></tr>
              <tr><td style="padding:8px 12px;background:#fafafa;font-weight:600">Email</td><td style="padding:8px 12px">${safeEmail}</td></tr>
              <tr><td style="padding:8px 12px;background:#fafafa;font-weight:600">Severity</td><td style="padding:8px 12px;color:#c62828"><strong>${safeSeverity.toUpperCase()}</strong></td></tr>
              <tr><td style="padding:8px 12px;background:#fafafa;font-weight:600">Symptoms</td><td style="padding:8px 12px">${safeSymptoms}</td></tr>
              <tr><td style="padding:8px 12px;background:#fafafa;font-weight:600">Time</td><td style="padding:8px 12px">${new Date().toLocaleString()}</td></tr>
            </table>
            <p style="margin:20px 0 0;color:#555;font-size:0.9rem">Please log in to RecoverAI and contact the patient immediately.</p>
          </div>
          <div style="background:#f5f5f5;padding:12px 24px;font-size:0.78rem;color:#888">This is an automated alert from RecoverAI. Do not reply to this email.</div>
        </div>`,
    });
    console.log(`[EMAIL] Emergency alert sent to: ${toList}`);
  } catch (e) {
    console.error("[EMAIL] Failed to send alert:", e.message);
  }
}

const app = express();
app.use(express.json({ limit: '10kb' }));

// CORS — only allow same origin
app.use(cors({
  origin: process.env.ALLOWED_ORIGIN || `http://localhost:${process.env.PORT || 3000}`,
  methods: ['GET', 'POST', 'PUT', 'DELETE'],
  allowedHeaders: ['Content-Type', 'Authorization'],
}));

// CSRF protection — all state-changing API routes require Authorization header (JWT)
// Since we use JWT in Authorization header (not cookies), CSRF is mitigated by design.
// Extra: reject requests that look like browser-form CSRF (no Authorization header on mutation routes)
app.use('/api', (req, res, next) => {
  if (['POST','PUT','DELETE'].includes(req.method)) {
    const ct = req.headers['content-type'] || '';
    if (!ct.includes('application/json')) {
      return res.status(415).json({ error: 'Content-Type must be application/json' });
    }
  }
  next();
});

// Rate limiting
const authLimiter = rateLimit({ windowMs: 15 * 60 * 1000, max: 20, message: { error: 'Too many attempts, try again later.' } });
const apiLimiter = rateLimit({ windowMs: 60 * 1000, max: 100, message: { error: 'Too many requests.' } });
app.use('/api/auth', authLimiter);
app.use('/api', apiLimiter);

app.use(express.static(path.join(__dirname, "public")));

// ===============================
// CONFIG
// ===============================
const CONFIG = {
  port: process.env.PORT || 3000,
  grokApiKey: process.env.GROK_API_KEY,
  grokApiUrl: "https://api.groq.com/openai/v1/chat/completions",
  model: "llama-3.1-8b-instant",
  maxTokens: 300,
  jwtSecret: process.env.JWT_SECRET || "recoverai_secret",
};

// ===============================
// POSTGRESQL
// ===============================
const pool = new Pool({
  host: process.env.DB_HOST || "localhost",
  port: process.env.DB_PORT || 5432,
  database: process.env.DB_NAME || "recoverai",
  user: process.env.DB_USER || "postgres",
  password: process.env.DB_PASSWORD || "",
});

// Initialize tables
async function initDB() {
  try { await pool.query(`CREATE EXTENSION IF NOT EXISTS "uuid-ossp"`); } catch(e) { console.warn('[DB] uuid-ossp extension skipped:', e.message); }
  await pool.query(`
    CREATE TABLE IF NOT EXISTS users (
      id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
      first_name VARCHAR(100) NOT NULL,
      last_name VARCHAR(100) NOT NULL DEFAULT '',
      email VARCHAR(255) UNIQUE NOT NULL,
      password_hash VARCHAR(255) NOT NULL,
      role VARCHAR(20) NOT NULL CHECK (role IN ('patient','hospital_staff')),
      phone VARCHAR(20),
      is_active BOOLEAN DEFAULT TRUE,
      created_at TIMESTAMPTZ DEFAULT NOW(),
      updated_at TIMESTAMPTZ DEFAULT NOW()
    )
  `);
  await pool.query(`
    CREATE TABLE IF NOT EXISTS symptom_logs (
      id SERIAL PRIMARY KEY,
      patient_id UUID REFERENCES users(id) ON DELETE CASCADE,
      symptoms TEXT NOT NULL,
      severity VARCHAR(20),
      flagged BOOLEAN DEFAULT FALSE,
      created_at TIMESTAMPTZ DEFAULT NOW()
    )
  `);
  await pool.query(`
    CREATE TABLE IF NOT EXISTS chat_logs (
      id SERIAL PRIMARY KEY,
      patient_id UUID REFERENCES users(id) ON DELETE CASCADE,
      role VARCHAR(10) NOT NULL,
      message TEXT NOT NULL,
      created_at TIMESTAMPTZ DEFAULT NOW()
    )
  `);
  await pool.query(`
    CREATE TABLE IF NOT EXISTS medications (
      id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
      patient_id UUID REFERENCES users(id) ON DELETE CASCADE,
      medication_name VARCHAR(300) NOT NULL,
      dosage VARCHAR(100),
      frequency VARCHAR(100),
      is_active BOOLEAN DEFAULT TRUE,
      created_at TIMESTAMPTZ DEFAULT NOW()
    )
  `);
  await pool.query(`
    CREATE TABLE IF NOT EXISTS recovery_assessments (
      id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
      patient_id UUID REFERENCES users(id) ON DELETE CASCADE,
      score INTEGER NOT NULL,
      risk_level VARCHAR(20) NOT NULL,
      answers JSONB NOT NULL,
      surgery_type VARCHAR(200),
      created_at TIMESTAMPTZ DEFAULT NOW()
    )
  `);
  await pool.query(`
    CREATE TABLE IF NOT EXISTS discharge_plans (
      id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
      patient_id UUID REFERENCES users(id) ON DELETE CASCADE,
      plan_text TEXT NOT NULL,
      created_at TIMESTAMPTZ DEFAULT NOW()
    )
  `);
  await pool.query(`
    CREATE TABLE IF NOT EXISTS medication_logs (
      id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
      patient_id UUID REFERENCES users(id) ON DELETE CASCADE,
      medication_id UUID REFERENCES medications(id) ON DELETE CASCADE,
      taken BOOLEAN NOT NULL,
      logged_at TIMESTAMPTZ DEFAULT NOW()
    )
  `);
  await pool.query(`
    CREATE TABLE IF NOT EXISTS messages (
      id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
      sender_id UUID REFERENCES users(id) ON DELETE CASCADE,
      receiver_id UUID REFERENCES users(id) ON DELETE CASCADE,
      message TEXT NOT NULL,
      is_read BOOLEAN DEFAULT FALSE,
      created_at TIMESTAMPTZ DEFAULT NOW()
    )
  `);
  await pool.query(`
    CREATE TABLE IF NOT EXISTS patient_profiles (
      id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
      user_id UUID REFERENCES users(id) ON DELETE CASCADE UNIQUE,
      primary_diagnosis VARCHAR(500),
      surgery_type VARCHAR(500),
      discharge_date DATE,
      recovery_status VARCHAR(50) DEFAULT 'active',
      readmission_risk VARCHAR(20) DEFAULT 'low'
    )
  `);
  console.log("[DB] Tables ready");
}

initDB().catch((e) => console.error("[DB init error]", e.message));

// ===============================
// SYSTEM PROMPT
// ===============================
const SYSTEM_PROMPT = `
You are a compassionate Post-Discharge Recovery Companion chatbot designed to help patients after hospital discharge.

You ONLY assist with:
- Post-surgery and post-hospitalization recovery guidance
- Medication reminders and questions
- Symptom monitoring and when to seek emergency help
- Wound care instructions
- Hospital discharge instructions and follow-up care
- Nutrition and hydration during recovery
- Activity restrictions and safe exercises during recovery
- Emotional support during the recovery journey

If a question is NOT related to any of the above topics, respond strictly with:
"I'm here to support your post-discharge recovery. Please ask me about your symptoms, medications, wound care, or follow-up instructions."

Guidelines:
- Be empathetic, clear, and patient-friendly
- Use simple, non-technical language
- Keep responses concise (3–5 sentences max)
- Always recommend contacting a doctor for serious symptoms like chest pain, difficulty breathing, or signs of infection
- Never diagnose conditions or prescribe medications
`.trim();

// ===============================
// SANITIZE HELPER — strips HTML/scripts from user input (fixes XSS CWE-79)
// ===============================
function sanitize(str) {
  if (!str) return str;
  return validator.escape(String(str).trim());
}

// Safe axios POST to Groq only — prevents SSRF (CWE-918)
async function groqPost(body, timeout = 20000) {
  return axios.post(
    'https://api.groq.com/openai/v1/chat/completions', // hardcoded, never user-supplied
    body,
    {
      headers: { Authorization: `Bearer ${CONFIG.grokApiKey}`, 'Content-Type': 'application/json' },
      timeout,
      maxRedirects: 0, // prevent redirect-based SSRF
    }
  );
}

// ===============================
// MIDDLEWARE: Auth
// ===============================
function authMiddleware(role) {
  return (req, res, next) => {
    const token = req.headers.authorization?.split(" ")[1];
    if (!token) return res.status(401).json({ error: "No token provided" });
    try {
      const decoded = jwt.verify(token, CONFIG.jwtSecret);
      if (role && decoded.role !== role) {
        return res.status(403).json({ error: "Access denied" });
      }
      req.user = decoded;
      next();
    } catch {
      res.status(401).json({ error: "Invalid token" });
    }
  };
}

// any authenticated user (patient or hospital_staff)
const authAny = authMiddleware();

// ===============================
// AUTH ROUTES
// ===============================

// Register
app.post("/api/auth/register", async (req, res) => {
  const { name, email, password, role } = req.body;
  if (!name || !email || !password || !role) {
    return res.status(400).json({ error: "All fields are required" });
  }
  const dbRole = role === "hospital" ? "hospital_staff" : role;
  if (!["patient", "hospital_staff"].includes(dbRole)) {
    return res.status(400).json({ error: "Role must be patient or hospital" });
  }
  const parts = name.trim().split(" ");
  const firstName = parts[0];
  const lastName = parts.slice(1).join(" ") || "";
  try {
    const hash = await bcrypt.hash(password, 10);
    const result = await pool.query(
      "INSERT INTO users (first_name, last_name, email, password_hash, role) VALUES ($1,$2,LOWER($3),$4,$5) RETURNING id, first_name, last_name, email, role",
      [firstName, lastName, email.trim(), hash, dbRole]
    );
    const user = result.rows[0];
    if (dbRole === "patient") {
      await pool.query("INSERT INTO patient_profiles (user_id) VALUES ($1)", [user.id]);
    }
    const fullName = user.first_name + (user.last_name ? " " + user.last_name : "");
    const token = jwt.sign({ id: user.id, name: fullName, email: user.email, role: user.role }, CONFIG.jwtSecret, { expiresIn: "7d" });
    res.json({ token, user: { id: user.id, name: fullName, email: user.email, role: user.role } });
  } catch (e) {
    if (e.code === "23505") return res.status(409).json({ error: "Email already registered" });
    console.error("Register error:", e.message);
    res.status(500).json({ error: "Registration failed" });
  }
});

// Login
app.post("/api/auth/login", async (req, res) => {
  const { email, password, role } = req.body;
  if (!email || !password || !role) {
    return res.status(400).json({ error: "All fields are required" });
  }
  const dbRole = role === "hospital" ? "hospital_staff" : role;
  try {
    const result = await pool.query("SELECT * FROM users WHERE LOWER(email)=LOWER($1) AND role=$2", [email.trim(), dbRole]);
    const user = result.rows[0];
    if (!user) return res.status(401).json({ error: "Invalid credentials" });
    const valid = await bcrypt.compare(password, user.password_hash);
    if (!valid) return res.status(401).json({ error: "Invalid credentials" });
    const lastName = (!user.last_name || user.last_name === '-') ? '' : ' ' + user.last_name;
    const name = user.first_name + lastName;
    const token = jwt.sign({ id: user.id, name, email: user.email, role: user.role }, CONFIG.jwtSecret, { expiresIn: "7d" });
    res.json({ token, user: { id: user.id, name, email: user.email, role: user.role } });
  } catch (e) {
    console.error("Login error:", e.message);
    res.status(500).json({ error: "Login failed" });
  }
});

// ===============================
// CHAT ROUTE (Patient)
// ===============================
app.post("/api/chat", authMiddleware("patient"), async (req, res) => {
  const userMessage = req.body?.message?.trim();
  if (!userMessage) return res.status(400).json({ error: "Message is required" });

  try {
    // Save user message
    await pool.query("INSERT INTO chat_logs (patient_id, role, message) VALUES ($1,'user',$2)", [req.user.id, userMessage]);

    const response = await groqPost({
      model: CONFIG.model,
      max_tokens: CONFIG.maxTokens,
      messages: [
        { role: "system", content: SYSTEM_PROMPT },
        { role: "user", content: userMessage },
      ],
    }, 15000);

    const reply = response.data?.choices?.[0]?.message?.content;
    if (!reply) return res.status(502).json({ reply: "No response from AI service." });

    // Save bot reply
    await pool.query("INSERT INTO chat_logs (patient_id, role, message) VALUES ($1,'bot',$2)", [req.user.id, reply]);

    res.json({ reply });
  } catch (error) {
    const status = error.response?.status;
    if (status === 401) return res.status(502).json({ reply: "Authentication failed with AI service." });
    if (status === 429) return res.status(429).json({ reply: "Too many requests. Please wait and try again." });
    res.status(500).json({ reply: "Assistant temporarily unavailable." });
  }
});

// ===============================
// PATIENT ROUTES
// ===============================

// Log symptoms
app.post("/api/patient/symptoms", authMiddleware("patient"), async (req, res) => {
  const { symptoms, severity } = req.body;
  if (!symptoms) return res.status(400).json({ error: "Symptoms required" });
  const redFlags = ["chest pain", "difficulty breathing", "high fever", "severe pain", "infection", "bleeding", "unconscious"];
  const flagged = severity === "severe" || redFlags.some((f) => symptoms.toLowerCase().includes(f));
  const result = await pool.query(
    "INSERT INTO symptom_logs (patient_id, symptoms, severity, flagged) VALUES ($1,$2,$3,$4) RETURNING *",
    [req.user.id, symptoms, severity || "mild", flagged]
  );
  // Send emergency email if flagged
  if (flagged) {
    const userRes = await pool.query("SELECT first_name || ' ' || last_name AS name, email FROM users WHERE id=$1", [req.user.id]);
    const p = userRes.rows[0];
    sendEmergencyAlert(p.name, p.email, symptoms, severity || "severe");
  }
  res.json({ log: result.rows[0], flagged });
});

// Get own symptom history
app.get("/api/patient/symptoms", authMiddleware("patient"), async (req, res) => {
  const result = await pool.query(
    "SELECT * FROM symptom_logs WHERE patient_id=$1 ORDER BY created_at DESC LIMIT 20",
    [req.user.id]
  );
  res.json({ logs: result.rows });
});

// Get own medications
app.get("/api/patient/medications", authMiddleware("patient"), async (req, res) => {
  const result = await pool.query("SELECT * FROM medications WHERE patient_id=$1 AND is_active=TRUE ORDER BY created_at DESC", [req.user.id]);
  res.json({ medications: result.rows });
});

app.post("/api/patient/medications", authMiddleware("patient"), async (req, res) => {
  const { name, dosage, schedule } = req.body;
  if (!name) return res.status(400).json({ error: "Medication name required" });
  const result = await pool.query(
    "INSERT INTO medications (patient_id, medication_name, dosage, frequency) VALUES ($1,$2,$3,$4) RETURNING *",
    [req.user.id, name, dosage || "", schedule || ""]
  );
  res.json({ medication: result.rows[0] });
});

// Get chat history
app.get("/api/patient/chat-history", authMiddleware("patient"), async (req, res) => {
  const result = await pool.query(
    "SELECT role, message, created_at FROM chat_logs WHERE patient_id=$1 ORDER BY created_at ASC LIMIT 50",
    [req.user.id]
  );
  res.json({ history: result.rows });
});

// ===============================
// HOSPITAL DASHBOARD ROUTES
// ===============================

// All patients
app.get("/api/hospital/patients", authMiddleware("hospital_staff"), async (req, res) => {
  const { status } = req.query;
  let query = `
    SELECT u.id, u.first_name || ' ' || u.last_name AS name, u.email, u.created_at,
      pp.primary_diagnosis, pp.surgery_type, pp.discharge_date, pp.recovery_status, pp.readmission_risk
    FROM users u
    LEFT JOIN patient_profiles pp ON pp.user_id = u.id
    WHERE u.role='patient'`;
  const params = [];
  if (status && status !== 'all') {
    params.push(status);
    query += ` AND pp.recovery_status = $1`;
  }
  query += ` ORDER BY u.created_at DESC`;
  const result = await pool.query(query, params);
  res.json({ patients: result.rows });
});

// Flagged alerts
app.get("/api/hospital/alerts", authMiddleware("hospital_staff"), async (req, res) => {
  const result = await pool.query(`
    SELECT sl.*, u.first_name || ' ' || u.last_name AS patient_name, u.email AS patient_email
    FROM symptom_logs sl
    JOIN users u ON u.id = sl.patient_id::uuid
    WHERE sl.flagged = TRUE
    ORDER BY sl.created_at DESC
    LIMIT 50
  `);
  res.json({ alerts: result.rows });
});

// Patient detail (symptoms + medications)
app.get("/api/hospital/patient/:id", authMiddleware("hospital_staff"), async (req, res) => {
  const { id } = req.params;
  const [userRes, symptomsRes, medsRes] = await Promise.all([
    pool.query(`
      SELECT u.id, u.first_name || ' ' || u.last_name AS name, u.email, u.created_at,
        pp.primary_diagnosis, pp.surgery_type, pp.discharge_date, pp.recovery_status, pp.readmission_risk
      FROM users u
      LEFT JOIN patient_profiles pp ON pp.user_id = u.id
      WHERE u.id=$1 AND u.role='patient'
    `, [id]),
    pool.query("SELECT * FROM symptom_logs WHERE patient_id=$1 ORDER BY created_at DESC LIMIT 20", [id]),
    pool.query("SELECT * FROM medications WHERE patient_id=$1", [id]),
  ]);
  if (!userRes.rows[0]) return res.status(404).json({ error: "Patient not found" });
  res.json({ patient: userRes.rows[0], symptoms: symptomsRes.rows, medications: medsRes.rows });
});

// Delete patient
app.delete('/api/hospital/patient/:id', authMiddleware('hospital_staff'), async (req, res) => {
  const { id } = req.params;
  try {
    await pool.query('DELETE FROM users WHERE id=$1 AND role=$2', [id, 'patient']);
    res.json({ message: 'Patient deleted' });
  } catch (e) {
    res.status(500).json({ error: 'Failed to delete patient' });
  }
});

// Edit patient
app.put('/api/hospital/patient/:id', authMiddleware('hospital_staff'), async (req, res) => {
  const { id } = req.params;
  const { name, email, diagnosis, surgeryType, dischargeDate, recoveryStatus } = req.body;
  try {
    if (name || email) {
      const parts = (name || '').trim().split(' ');
      const firstName = parts[0] || '';
      const lastName = parts.slice(1).join(' ') || '';
      await pool.query(
        `UPDATE users SET
          first_name = CASE WHEN $1 != '' THEN $1 ELSE first_name END,
          last_name = CASE WHEN $2 != '' THEN $2 ELSE last_name END,
          email = CASE WHEN $3 != '' THEN $3 ELSE email END,
          updated_at = NOW()
        WHERE id=$4`,
        [firstName, lastName, email || '', id]
      );
    }
    // Check if profile exists
    const existing = await pool.query('SELECT id FROM patient_profiles WHERE user_id=$1', [id]);
    if (existing.rows.length > 0) {
      await pool.query(
        `UPDATE patient_profiles SET
          primary_diagnosis = CASE WHEN $1 != '' THEN $1 ELSE primary_diagnosis END,
          surgery_type = CASE WHEN $2 != '' THEN $2 ELSE surgery_type END,
          discharge_date = CASE WHEN $3 != '' THEN $3::date ELSE discharge_date END,
          recovery_status = CASE WHEN $4 != '' THEN $4 ELSE recovery_status END,
          updated_at = NOW()
        WHERE user_id=$5`,
        [diagnosis || '', surgeryType || '', dischargeDate || '', recoveryStatus || '', id]
      );
    } else {
      await pool.query(
        `INSERT INTO patient_profiles (user_id, primary_diagnosis, surgery_type, discharge_date, recovery_status)
         VALUES ($1, NULLIF($2,''), NULLIF($3,''), NULLIF($4,'')::date, NULLIF($5,''))`,
        [id, diagnosis || '', surgeryType || '', dischargeDate || '', recoveryStatus || '']
      );
    }
    res.json({ message: 'Patient updated' });
  } catch (e) {
    console.error('Edit patient error:', e.message);
    res.status(500).json({ error: 'Failed to update patient: ' + e.message });
  }
});

// Symptom trend stats (for chart)
app.get("/api/hospital/stats", authMiddleware("hospital_staff"), async (req, res) => {
  const result = await pool.query(`
    SELECT DATE(created_at) AS date, COUNT(*) AS total, SUM(CASE WHEN flagged THEN 1 ELSE 0 END) AS flagged
    FROM symptom_logs
    GROUP BY DATE(created_at)
    ORDER BY date DESC
    LIMIT 14
  `);
  res.json({ stats: result.rows.reverse() });
});

// ===============================
// RECOVERY ASSESSMENT ROUTES
// ===============================

app.post('/api/patient/quiz/generate', authMiddleware('patient'), async (req, res) => {
  const { surgeryType, diagnosis } = req.body;
  if (!surgeryType) return res.status(400).json({ error: 'Surgery type required' });

  const prompt = `You are a medical recovery assessment AI. Generate exactly 8 recovery assessment questions for a patient who had: ${surgeryType}${diagnosis ? ` for ${diagnosis}` : ''}.

Rules:
- Questions must be specific to THIS surgery/condition
- Mix of Yes/No questions
- Cover: pain, wound, mobility, medication, diet, sleep, mood, specific surgery complications
- Be simple and patient-friendly

Respond ONLY with valid JSON array, no extra text:
[
  {"id": 1, "question": "...", "redFlag": true/false, "positiveAnswer": "yes"/"no"},
  ...
]`;

  try {
    const response = await groqPost({ model: CONFIG.model, max_tokens: 800, messages: [{ role: 'user', content: prompt }] });
    const raw = response.data?.choices?.[0]?.message?.content || '';
    const jsonMatch = raw.match(/\[\s*\{[\s\S]*\}\s*\]/);
    if (!jsonMatch) return res.status(502).json({ error: 'Could not parse questions' });
    const questions = JSON.parse(jsonMatch[0]);
    res.json({ questions, surgeryType, diagnosis });
  } catch (e) {
    console.error('Quiz generate error:', e.message);
    res.status(500).json({ error: 'Failed to generate questions' });
  }
});

app.post('/api/patient/quiz/evaluate', authMiddleware('patient'), async (req, res) => {
  const { surgeryType, diagnosis, questions, answers } = req.body;
  if (!questions || !answers) return res.status(400).json({ error: 'Questions and answers required' });

  const qa = questions.map((q, i) => `Q${i+1}: ${q.question}\nAnswer: ${answers[i] || 'No answer'}`).join('\n\n');

  const prompt = `You are a medical recovery assessment AI. A patient who had ${surgeryType}${diagnosis ? ` for ${diagnosis}` : ''} answered these recovery questions:

${qa}

Analyze their answers and provide:
1. A recovery score from 0-100
2. Risk level: low (71-100), medium (41-70), or high (0-40)
3. 3-4 specific observations about their recovery
4. 2-3 actionable recommendations
5. Whether they need immediate medical attention (true/false)

Respond ONLY with valid JSON, no extra text:
{
  "score": 85,
  "risk_level": "low",
  "observations": ["...", "..."],
  "recommendations": ["...", "..."],
  "urgent": false,
  "summary": "One sentence overall assessment"
}`;

  try {
    const response = await groqPost({ model: CONFIG.model, max_tokens: 600, messages: [{ role: 'user', content: prompt }] });
    const raw = response.data?.choices?.[0]?.message?.content || '';
    const jsonMatch = raw.match(/\{[\s\S]*\}/);
    if (!jsonMatch) return res.status(502).json({ error: 'Could not parse evaluation' });
    const evaluation = JSON.parse(jsonMatch[0]);

    // Save to DB
    await pool.query(
      'INSERT INTO recovery_assessments (patient_id, score, risk_level, answers, surgery_type) VALUES ($1,$2,$3,$4,$5)',
      [req.user.id, evaluation.score, evaluation.risk_level, JSON.stringify(answers), surgeryType]
    );

    // Auto-flag if urgent or high risk
    if (evaluation.urgent || evaluation.risk_level === 'high') {
      await pool.query(
        "INSERT INTO symptom_logs (patient_id, symptoms, severity, flagged) VALUES ($1,$2,'severe',TRUE)",
        [req.user.id, `AI Assessment flagged: Score ${evaluation.score}% — ${evaluation.summary}`]
      );
      const userRes = await pool.query("SELECT first_name || ' ' || last_name AS name, email FROM users WHERE id=$1", [req.user.id]);
      const p = userRes.rows[0];
      sendEmergencyAlert(p.name, p.email, `AI Assessment: Score ${evaluation.score}% — ${evaluation.summary}`, 'high risk');
    }

    res.json({ evaluation });
  } catch (e) {
    console.error('Quiz evaluate error:', e.message);
    res.status(500).json({ error: 'Failed to evaluate answers' });
  }
});

app.get('/api/patient/assessments', authMiddleware('patient'), async (req, res) => {
  const result = await pool.query(
    'SELECT id, score, risk_level, surgery_type, created_at FROM recovery_assessments WHERE patient_id=$1 ORDER BY created_at DESC LIMIT 10',
    [req.user.id]
  );
  res.json({ assessments: result.rows });
});

// ===============================
// DISCHARGE PLAN ROUTES
// ===============================

app.post('/api/patient/discharge-plan', authMiddleware('patient'), async (req, res) => {
  const { diagnosis, surgeryType, medications, concerns } = req.body;

  const prompt = `Create a short, clear post-discharge recovery plan. No lengthy paragraphs. Use bullet points only.

Patient: Diagnosis: ${diagnosis || 'Not specified'}, Surgery: ${surgeryType || 'Not specified'}, Medications: ${medications || 'Not specified'}, Concerns: ${concerns || 'None'}

Format exactly as:
Section 1: Medications
- [bullet]

Section 2: Diet
- [bullet]

Section 3: Activity & Rest
- [bullet]

Section 4: Wound Care
- [bullet]

Section 5: Warning Signs
- [bullet]

Section 6: Follow-up
- [bullet]

Max 4 bullets per section. Be direct and simple. No markdown bold except section titles.`;

  try {
    const response = await groqPost({ model: CONFIG.model, max_tokens: 600, messages: [{ role: 'user', content: prompt }] });
    const plan = response.data?.choices?.[0]?.message?.content;
    if (!plan) return res.status(502).json({ error: 'Could not generate plan' });

    await pool.query(
      'INSERT INTO discharge_plans (patient_id, plan_text) VALUES ($1,$2)',
      [req.user.id, plan]
    );
    res.json({ plan });
  } catch (e) {
    res.status(500).json({ error: 'Failed to generate discharge plan' });
  }
});

app.get('/api/patient/discharge-plan', authMiddleware('patient'), async (req, res) => {
  const result = await pool.query(
    'SELECT * FROM discharge_plans WHERE patient_id=$1 ORDER BY created_at DESC LIMIT 1',
    [req.user.id]
  );
  res.json({ plan: result.rows[0] || null });
});

// ===============================
// MEDICATION ADHERENCE ROUTES
// ===============================

app.post('/api/patient/medication-log', authMiddleware('patient'), async (req, res) => {
  const { medication_id, taken } = req.body;
  if (!medication_id) return res.status(400).json({ error: 'medication_id required' });
  const result = await pool.query(
    'INSERT INTO medication_logs (patient_id, medication_id, taken) VALUES ($1,$2,$3) RETURNING *',
    [req.user.id, medication_id, taken !== false]
  );
  res.json({ log: result.rows[0] });
});

app.get('/api/patient/medication-adherence', authMiddleware('patient'), async (req, res) => {
  const result = await pool.query(`
    SELECT m.medication_name, m.dosage, m.frequency,
      COUNT(ml.id) AS total_logs,
      SUM(CASE WHEN ml.taken THEN 1 ELSE 0 END) AS taken_count
    FROM medications m
    LEFT JOIN medication_logs ml ON ml.medication_id = m.id
    WHERE m.patient_id=$1 AND m.is_active=TRUE
    GROUP BY m.id, m.medication_name, m.dosage, m.frequency
  `, [req.user.id]);
  res.json({ adherence: result.rows });
});

// ===============================
// PATIENT PROFILE UPDATE
// ===============================

app.put('/api/patient/profile', authMiddleware('patient'), async (req, res) => {
  const { diagnosis, surgeryType, dischargeDate } = req.body;
  await pool.query(`
    INSERT INTO patient_profiles (user_id, primary_diagnosis, surgery_type, discharge_date)
    VALUES ($1,$2,$3,$4)
    ON CONFLICT (user_id) DO UPDATE SET
      primary_diagnosis = COALESCE($2, patient_profiles.primary_diagnosis),
      surgery_type = COALESCE($3, patient_profiles.surgery_type),
      discharge_date = COALESCE($4, patient_profiles.discharge_date)
  `, [req.user.id, diagnosis || null, surgeryType || null, dischargeDate || null]);
  res.json({ message: 'Profile updated' });
});

app.get('/api/patient/profile', authMiddleware('patient'), async (req, res) => {
  const result = await pool.query('SELECT * FROM patient_profiles WHERE user_id=$1', [req.user.id]);
  res.json({ profile: result.rows[0] || null });
});

// Hospital: assessment overview
app.get('/api/hospital/assessments', authMiddleware('hospital_staff'), async (req, res) => {
  const result = await pool.query(`
    SELECT ra.score, ra.risk_level, ra.created_at,
      u.first_name || ' ' || u.last_name AS patient_name, u.email
    FROM recovery_assessments ra
    JOIN users u ON u.id = ra.patient_id
    ORDER BY ra.created_at DESC LIMIT 50
  `);
  res.json({ assessments: result.rows });
});

// ===============================
// MESSAGING ROUTES
// ===============================

// Send a message (any authenticated user)
app.post('/api/messages/send', authAny, async (req, res) => {
  const { receiver_id, message } = req.body;
  if (!receiver_id || !message?.trim()) return res.status(400).json({ error: 'receiver_id and message required' });
  // Validate receiver exists
  const recv = await pool.query('SELECT id FROM users WHERE id=$1', [receiver_id]);
  if (!recv.rows.length) return res.status(404).json({ error: 'Recipient not found' });
  const result = await pool.query(
    'INSERT INTO messages (sender_id, receiver_id, message) VALUES ($1,$2,$3) RETURNING *',
    [req.user.id, receiver_id, message.trim()]
  );
  res.json({ msg: result.rows[0] });
});

// Get full conversation thread between current user and another user
app.get('/api/messages/thread/:other_id', authAny, async (req, res) => {
  const { other_id } = req.params;
  await pool.query(
    'UPDATE messages SET is_read=TRUE WHERE sender_id=$1 AND receiver_id=$2',
    [other_id, req.user.id]
  );
  const result = await pool.query(`
    SELECT m.id, m.message, m.is_read, m.created_at,
      m.sender_id, s.first_name || ' ' || s.last_name AS sender_name, s.role AS sender_role
    FROM messages m
    JOIN users s ON s.id = m.sender_id
    WHERE (m.sender_id=$1 AND m.receiver_id=$2)
       OR (m.sender_id=$2 AND m.receiver_id=$1)
    ORDER BY m.created_at ASC
    LIMIT 200
  `, [req.user.id, other_id]);
  res.json({ messages: result.rows });
});

// Get unread count for current user (used by both roles for badge)
app.get('/api/messages/unread', authAny, async (req, res) => {
  const result = await pool.query(
    'SELECT COUNT(*) AS count FROM messages WHERE receiver_id=$1 AND is_read=FALSE',
    [req.user.id]
  );
  res.json({ count: parseInt(result.rows[0].count) });
});

// Hospital: list of patients who have messaged, with last message + unread count
app.get('/api/hospital/message-inbox', authMiddleware('hospital_staff'), async (req, res) => {
  const result = await pool.query(`
    SELECT
      u.id, u.first_name || ' ' || u.last_name AS name, u.email,
      pp.primary_diagnosis, pp.recovery_status,
      (
        SELECT m2.message FROM messages m2
        WHERE (m2.sender_id=u.id AND m2.receiver_id=$1)
           OR (m2.sender_id=$1 AND m2.receiver_id=u.id)
        ORDER BY m2.created_at DESC LIMIT 1
      ) AS last_message,
      (
        SELECT m3.created_at FROM messages m3
        WHERE (m3.sender_id=u.id AND m3.receiver_id=$1)
           OR (m3.sender_id=$1 AND m3.receiver_id=u.id)
        ORDER BY m3.created_at DESC LIMIT 1
      ) AS last_at,
      (
        SELECT COUNT(*) FROM messages m4
        WHERE m4.sender_id=u.id AND m4.receiver_id=$1 AND m4.is_read=FALSE
      ) AS unread
    FROM users u
    LEFT JOIN patient_profiles pp ON pp.user_id = u.id
    WHERE u.role='patient'
      AND EXISTS (
        SELECT 1 FROM messages mx
        WHERE (mx.sender_id=u.id AND mx.receiver_id=$1)
           OR (mx.sender_id=$1 AND mx.receiver_id=u.id)
      )
    ORDER BY last_at DESC NULLS LAST
  `, [req.user.id]);
  res.json({ patients: result.rows });
});

// Patient: get all available hospital staff to message
app.get('/api/patient/doctors', authMiddleware('patient'), async (req, res) => {
  const result = await pool.query(
    `SELECT u.id, u.first_name || ' ' || u.last_name AS name, u.email,
      (
        SELECT COUNT(*) FROM messages m
        WHERE m.sender_id=u.id AND m.receiver_id=$1 AND m.is_read=FALSE
      ) AS unread
     FROM users u WHERE u.role='hospital_staff' ORDER BY u.created_at ASC`,
    [req.user.id]
  );
  res.json({ doctors: result.rows });
});

// ===============================
// HEALTH CHECK
// ===============================
app.get("/health", (req, res) => res.json({ status: "ok", timestamp: new Date().toISOString() }));

// ===============================
// START
// ===============================
const server = app.listen(CONFIG.port, () => {
  console.log(`[OK] RecoverAI running at http://localhost:${CONFIG.port}`);
});

server.on("error", (e) => {
  if (e.code === "EADDRINUSE") {
    console.error(`[ERROR] Port ${CONFIG.port} is already in use. Kill the process and restart.`);
    process.exit(1);
  }
});
