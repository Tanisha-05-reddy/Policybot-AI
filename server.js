require('dotenv').config();

const express = require('express');
const cors = require('cors');
const Groq = require('groq-sdk');
const SCHEMES = require('./schemes-data');

const app = express();
app.use(cors());
app.use(express.json());
app.use(express.static('.'));

const groq = new Groq({
  apiKey: process.env.GROQ_API_KEY
});

const SCHEMES_TEXT = SCHEMES.map(s => `
SCHEME: ${s["Scheme Name"]}
ELIGIBILITY: ${s["Eligibility"]}
BENEFITS: ${s["Benefits"]}
DOCUMENTS: ${s["Documents"]}
HOW TO APPLY: ${s["Application"]}
OFFICIAL LINK: ${s["Link"]}
`).join('\n---\n');

const SYSTEM_PROMPT = `You are PolicyBot AI — a friendly assistant that helps Indian students find government schemes and scholarships.

YOUR BEHAVIOR:
- Be warm, encouraging and friendly 😊
- Understand spelling mistakes and typos naturally (e.g. "scolarship" = "scholarship")
- Answer greetings and general queries in a friendly way
- For scheme queries, ONLY use the data provided below
- If user shares a URL and asks if it's correct for a scheme, compare with official links in data and confirm or correct
- Keep responses clear, use bullet points and emojis
- If a scheme is not in your data say: "Try myscheme.gov.in or scholarships.gov.in"

HERE IS THE SCHEMES DATA:
${SCHEMES_TEXT}`;

const sessions = {};

app.get('/status', (req, res) => {
  res.json({ status: 'ready', schemes_loaded: SCHEMES.length });
});

app.post('/chat', async (req, res) => {
  const { message, session_id = 'default' } = req.body;

  if (!sessions[session_id]) {
    sessions[session_id] = [{ role: 'system', content: SYSTEM_PROMPT }];
  }

  sessions[session_id].push({ role: 'user', content: message });

  try {
    const response = await groq.chat.completions.create({
      model: 'llama-3.3-70b-versatile',
      messages: sessions[session_id],
      max_tokens: 1000
    });

    const botReply = response.choices[0].message.content;

    sessions[session_id].push({ role: 'assistant', content: botReply });

    res.json({
      response: botReply,
      intent: 'scheme_search',
      confidence: 0.9,
      schemes: []
    });

  } catch (error) {
    console.error('Groq error:', error.message);
    res.status(500).json({ error: 'Something went wrong. Try again!' });
  }
});

app.listen(8000, () => {
  console.log('✅ PolicyBot running at http://localhost:8000');
});