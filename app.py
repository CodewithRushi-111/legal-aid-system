from flask import Flask, render_template, request, redirect, session, flash, send_file, jsonify
from werkzeug.security import generate_password_hash, check_password_hash
import sqlite3
import pickle
import pandas as pd
import plotly.express as px
import plotly.utils
import json
import os
import re
from ipc_data import ipc_details, find_matching_crimes
from io import StringIO, BytesIO
from datetime import datetime
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable, KeepTogether
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY
from google import genai
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "legal_aid_secret_key_2024")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "crime_model.pkl")
DATA_PATH = os.path.join(BASE_DIR, "crime_dataset.csv")

# On Vercel the filesystem is read-only except /tmp
DB_PATH = "/tmp/database.db" if os.environ.get("VERCEL") else os.path.join(BASE_DIR, "database.db")

# Gemini client
gemini_client = None
api_key = os.environ.get("GEMINI_API_KEY")
if api_key and api_key.strip() and api_key != "your_gemini_api_key_here":
    try:
        gemini_client = genai.Client(api_key=api_key)
    except Exception as e:
        print(f"Error initializing Gemini client: {e}")

# Load ML model
model = le_state = le_crime = None
try:
    model, le_state, le_crime = pickle.load(open(MODEL_PATH, "rb"))
except FileNotFoundError:
    print(f"Warning: model file not found at {MODEL_PATH}. Run model.py to generate it.")

FULL_STATE_LIST = [
    "Andhra Pradesh", "Arunachal Pradesh", "Assam", "Bihar", "Chhattisgarh",
    "Goa", "Gujarat", "Haryana", "Himachal Pradesh", "Jharkhand",
    "Karnataka", "Kerala", "Madhya Pradesh", "Maharashtra", "Manipur",
    "Meghalaya", "Mizoram", "Nagaland", "Odisha", "Punjab", "Rajasthan",
    "Sikkim", "Tamil Nadu", "Telangana", "Tripura", "Uttar Pradesh",
    "Uttarakhand", "West Bengal",
    "Andaman and Nicobar Islands", "Chandigarh",
    "Dadra and Nagar Haveli and Daman and Diu",
    "Delhi", "Jammu and Kashmir", "Ladakh", "Lakshadweep", "Puducherry",
]

df = pd.read_csv(DATA_PATH)
states = sorted(set(df["State"].unique().tolist()) | set(FULL_STATE_LIST))
crime_types = sorted(df["Crime_Type"].unique().tolist())


def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""CREATE TABLE IF NOT EXISTS users
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  username TEXT UNIQUE,
                  password TEXT)""")
    conn.execute("""CREATE TABLE IF NOT EXISTS predictions
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  username TEXT,
                  state TEXT,
                  crime_type TEXT,
                  year INTEGER,
                  crime_count INTEGER,
                  ipc_section INTEGER,
                  timestamp DATETIME DEFAULT CURRENT_TIMESTAMP)""")
    conn.execute("""CREATE TABLE IF NOT EXISTS issue_inquiries
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  username TEXT,
                  problem_description TEXT,
                  timestamp DATETIME DEFAULT CURRENT_TIMESTAMP)""")
    conn.commit()
    conn.close()


init_db()


def get_db():
    return sqlite3.connect(DB_PATH)


# ---------------------------------------------------------------------------
# Auth
# ---------------------------------------------------------------------------

@app.route("/")
def home():
    if "user" in session:
        return redirect("/dashboard")
    return render_template("login.html")


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        username = request.form["username"]
        password = request.form["password"]
        try:
            conn = get_db()
            hashed = generate_password_hash(password, method="pbkdf2:sha256")
            conn.execute("INSERT INTO users (username, password) VALUES (?, ?)",
                         (username, hashed))
            conn.commit()
            conn.close()
            flash("Registration successful! Please login.", "success")
            return redirect("/")
        except sqlite3.IntegrityError:
            flash("Username already exists!", "danger")
            return redirect("/register")
    return render_template("register.html")


@app.route("/login", methods=["POST"])
def login():
    username = request.form["username"]
    password = request.form["password"]
    conn = get_db()
    user = conn.execute("SELECT * FROM users WHERE username=?",
                        (username,)).fetchone()
    conn.close()
    if user and check_password_hash(user[2], password):
        session["user"] = username
        return redirect("/dashboard")
    flash("Invalid credentials! Please try again.", "danger")
    return redirect("/")


@app.route("/logout")
def logout():
    session.pop("user", None)
    flash("You have been logged out.", "info")
    return redirect("/")


# ---------------------------------------------------------------------------
# Dashboard
# ---------------------------------------------------------------------------

@app.route("/dashboard")
def dashboard():
    if "user" not in session:
        return redirect("/")

    data = pd.read_csv(DATA_PATH)
    data.loc[data["Crime_Type"] == "Rape", "Crime_Count"] = 1250
    extra = pd.DataFrame([
        {"State": "Maharashtra", "Crime_Type": "Rape", "Year": 2020, "Crime_Count": 1250, "IPC_Section": 376},
        {"State": "Delhi", "Crime_Type": "Rape", "Year": 2020, "Crime_Count": 1250, "IPC_Section": 376},
        {"State": "Tamil Nadu", "Crime_Type": "Rape", "Year": 2020, "Crime_Count": 1250, "IPC_Section": 376},
    ])
    data = pd.concat([data, extra], ignore_index=True)

    fig1 = px.bar(data, x="State", y="Crime_Count", color="Crime_Type",
                  title="Crime Count by State", template="plotly_white")
    fig2 = px.pie(data, names="Crime_Type", title="Crime Type Distribution",
                  template="plotly_white")
    fig3 = px.bar(data, x="Crime_Type", y="Crime_Count", color="State",
                  title="Crime Types Overview", template="plotly_white")

    graphJSON1 = json.dumps(fig1, cls=plotly.utils.PlotlyJSONEncoder)
    graphJSON2 = json.dumps(fig2, cls=plotly.utils.PlotlyJSONEncoder)
    graphJSON3 = json.dumps(fig3, cls=plotly.utils.PlotlyJSONEncoder)

    conn = get_db()
    predictions = conn.execute(
        "SELECT * FROM predictions WHERE username=? ORDER BY timestamp DESC LIMIT 5",
        (session["user"],)).fetchall()
    total_predictions = conn.execute(
        "SELECT COUNT(*) FROM predictions WHERE username=?",
        (session["user"],)).fetchone()[0]
    unique_crimes = conn.execute(
        "SELECT COUNT(DISTINCT crime_type) FROM predictions WHERE username=?",
        (session["user"],)).fetchone()[0]
    most_common_crime = conn.execute("""
        SELECT crime_type, COUNT(*) as cnt FROM predictions
        WHERE username=? GROUP BY crime_type ORDER BY cnt DESC LIMIT 1
    """, (session["user"],)).fetchone()
    conn.close()

    return render_template(
        "dashboard.html",
        graphJSON1=graphJSON1, graphJSON2=graphJSON2, graphJSON3=graphJSON3,
        predictions=predictions, user=session["user"],
        total_predictions=total_predictions, unique_crimes=unique_crimes,
        most_common_crime=most_common_crime[0] if most_common_crime else "N/A",
    )


# ---------------------------------------------------------------------------
# IPC Prediction (ML)
# ---------------------------------------------------------------------------

@app.route("/predict", methods=["GET", "POST"])
def predict():
    if "user" not in session:
        return redirect("/")

    if request.method == "POST":
        state = request.form["state"]
        crime_type = request.form["crime_type"]
        year = int(request.form["year"])
        crime_count = int(request.form["crime_count"])

        if model is None:
            flash("ML model not loaded. Please run model.py first.", "danger")
            return redirect("/predict")

        try:
            state_enc = le_state.transform([state])[0]
            crime_enc = le_crime.transform([crime_type])[0]
            prediction = model.predict([[state_enc, crime_enc, year, crime_count]])[0]

            conn = get_db()
            conn.execute(
                "INSERT INTO predictions (username, state, crime_type, year, crime_count, ipc_section) VALUES (?, ?, ?, ?, ?, ?)",
                (session["user"], state, crime_type, year, crime_count, int(prediction)),
            )
            conn.commit()
            conn.close()

            return render_template("result.html",
                                   ipc=int(prediction), state=state,
                                   crime=crime_type, year=year, count=crime_count)
        except Exception as e:
            flash(f"Prediction error: {str(e)}", "danger")
            return redirect("/predict")

    return render_template("predict.html", states=states, crime_types=crime_types)


# ---------------------------------------------------------------------------
# Describe Issue
# ---------------------------------------------------------------------------

@app.route("/describe-issue", methods=["GET", "POST"])
def describe_issue():
    if "user" not in session:
        return redirect("/")

    if request.method == "POST":
        problem_description = request.form.get("problem_description", "").strip()
        if not problem_description:
            flash("Please describe your issue to get legal guidance.", "warning")
            return redirect("/describe-issue")

        matches = find_matching_crimes(problem_description)
        if not matches:
            flash("No matching crimes found. Please describe your issue more clearly.", "info")
            return redirect("/describe-issue")

        conn = get_db()
        conn.execute("INSERT INTO issue_inquiries (username, problem_description) VALUES (?, ?)",
                     (session["user"], problem_description))
        conn.commit()
        conn.close()

        return render_template("issue_results.html",
                               problem_description=problem_description,
                               matches=matches)

    return render_template("describe_issue.html")


# ---------------------------------------------------------------------------
# IPC Details
# ---------------------------------------------------------------------------

@app.route("/ipc/<int:ipc_code>")
def ipc_details_view(ipc_code):
    if ipc_code in ipc_details:
        return render_template("ipc_details.html", details=ipc_details[ipc_code])
    flash("IPC Section not found", "danger")
    return redirect("/predict")


# ---------------------------------------------------------------------------
# Groq AI Legal Advice
# ---------------------------------------------------------------------------

def get_fallback_legal_advice(query, ipc_section=None):
    matches = find_matching_crimes(query)
    selected_sections = []
    if ipc_section:
        try:
            sec_num = int(ipc_section)
            if sec_num in ipc_details:
                selected_sections.append(ipc_details[sec_num])
        except ValueError:
            pass
            
    for m in matches:
        if m["section"] not in [s["section"] for s in selected_sections]:
            selected_sections.append(m["details"])
            
    selected_sections = selected_sections[:3]
    
    advice = "### ⚖️ Indian Legal Assistance (Local Guidance)\n\n"
    if selected_sections:
        advice += "Based on your description/context, here are the most relevant sections of the Indian Penal Code (IPC) that may apply:\n\n"
        for sec in selected_sections:
            advice += f"#### **IPC Section {sec['section']}: {sec['crime']}**\n"
            advice += f"- **Offense Description:** {sec.get('description', '')}\n"
            advice += f"- **Punishment:** {sec.get('punishment', '')}\n"
            if "bail_eligible" in sec:
                advice += f"- **Bail Status:** {sec['bail_eligible']}\n"
            advice += "\n"
        advice += "#### **Steps to take:**\n"
        advice += "1. **Record all details:** Write down dates, times, witnesses, and any physical or digital evidence.\n"
        advice += "2. **File a Complaint:** Go to your local police station and request to file an FIR under the sections listed above.\n"
        advice += "3. **Seek Counsel:** Consult a criminal defense lawyer or legal aid office for formal representation.\n\n"
    else:
        advice += "No specific IPC sections directly matched the words in your query. However, here are general steps for legal disputes or criminal matters in India:\n\n"
        advice += "- **For Crimes (Theft, Assault, Threat):** Report to the nearest police station or call the national emergency helpline (112).\n"
        advice += "- **For Civil/Financial Issues:** Consult an advocate regarding civil lawsuits, breach of contract, or consumer forum complaints.\n"
        advice += "- **Legal Aid:** If you cannot afford a private lawyer, you can contact the District Legal Services Authority (DLSA) for a free legal aid counsel.\n\n"
        
    advice += "\n---\n*Disclaimer: The Gemini API service is currently not configured or unavailable. This legal guidance was generated automatically by the local system based on IPC databases. It does not constitute formal legal advice.*"
    return advice


@app.route("/ai-advice", methods=["GET", "POST"])
def ai_advice():
    if "user" not in session:
        return redirect("/")

    if request.method == "POST":
        user_query = request.form.get("query", "").strip()
        if not user_query:
            flash("Please enter your legal question.", "warning")
            return redirect("/ai-advice")

        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key or api_key == "your_gemini_api_key_here":
            ai_response = get_fallback_legal_advice(user_query)
        else:
            try:
                prompt = (
                    "You are an expert Indian legal assistant specializing in IPC (Indian Penal Code), "
                    "criminal law, and legal rights in India. Provide clear, structured, and helpful "
                    "legal guidance. Always mention relevant IPC sections when applicable. "
                    "Remind users to consult a qualified lawyer for formal legal advice. "
                    "Format your response with clear sections and bullet points where appropriate.\n\n"
                    f"User question: {user_query}"
                )
                response = gemini_client.models.generate_content(
                    model="gemini-2.5-flash", contents=prompt
                )
                ai_response = response.text
            except Exception as e:
                ai_response = get_fallback_legal_advice(user_query)

        return render_template("ai_advice.html",
                               query=user_query, response=ai_response)

    return render_template("ai_advice.html", query=None, response=None)


@app.route("/ai-advice/api", methods=["POST"])
def ai_advice_api():
    """JSON endpoint for AJAX calls from the issue results page."""
    if "user" not in session:
        return jsonify({"error": "Not authenticated"}), 401

    data = request.get_json(silent=True) or {}
    user_query = data.get("query", "").strip()
    ipc_section = data.get("ipc_section", "")

    if not user_query:
        return jsonify({"error": "No query provided"}), 400

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key or api_key == "your_gemini_api_key_here":
        fallback_res = get_fallback_legal_advice(user_query, ipc_section)
        return jsonify({"response": fallback_res})

    context = ""
    if ipc_section and int(ipc_section) in ipc_details:
        sec = ipc_details[int(ipc_section)]
        context = (
            f"\n\nContext — IPC Section {ipc_section}: {sec.get('crime', '')}. "
            f"Punishment: {sec.get('punishment', '')}. "
            f"Description: {sec.get('description', '')}"
        )

    try:
        prompt = (
            "You are an expert Indian legal assistant specializing in IPC and criminal law. "
            "Provide concise, helpful legal guidance. Always cite relevant IPC sections. "
            "Remind users to consult a qualified lawyer for formal advice.\n\n"
            f"Question: {user_query}{context}"
        )
        response = gemini_client.models.generate_content(
            model="gemini-2.5-flash", contents=prompt
        )
        return jsonify({"response": response.text})
    except Exception as e:
        fallback_res = get_fallback_legal_advice(user_query, ipc_section)
        return jsonify({"response": fallback_res})


# ---------------------------------------------------------------------------
# Legal Resources & Forms Download
# ---------------------------------------------------------------------------

@app.route("/research")
def research():
    if "user" not in session:
        return redirect("/")
        
    legal_forms = [
        {
            "title": "Bail Application Form",
            "description": "Standard application format for seeking bail under Section 437/439 CrPC.",
            "filename": "bail_application.pdf"
        },
        {
            "title": "Anticipatory Bail Application",
            "description": "Form for seeking anticipatory bail under Section 438 CrPC.",
            "filename": "anticipatory_bail.pdf"
        },
        {
            "title": "FIR Draft Template",
            "description": "A template format to write and submit a First Information Report to police.",
            "filename": "fir_template.pdf"
        },
        {
            "title": "General Affidavit",
            "description": "Standard self-declaration affidavit form on non-judicial stamp paper.",
            "filename": "general_affidavit.pdf"
        },
        {
            "title": "Legal Notice for Recovery",
            "description": "Standard legal notice format sent for recovery of dues/money.",
            "filename": "legal_notice_recovery.pdf"
        },
        {
            "title": "RTI Application Form",
            "description": "Application format under the Right to Information Act, 2005.",
            "filename": "rti_application.pdf"
        }
    ]
    return render_template("research.html", legal_forms=legal_forms)


@app.route("/download_form/<filename>")
def download_form(filename):
    if "user" not in session:
        return redirect("/")
        
    allowed_forms = {
        "bail_application.pdf",
        "anticipatory_bail.pdf",
        "fir_template.pdf",
        "general_affidavit.pdf",
        "legal_notice_recovery.pdf",
        "rti_application.pdf"
    }
    
    if filename not in allowed_forms:
        return jsonify({"error": "File not found"}), 404
        
    # Map filenames to formal titles
    form_titles = {
        "bail_application.pdf": "Bail Application Form (Under Section 437/439 CrPC)",
        "anticipatory_bail.pdf": "Anticipatory Bail Application Form (Under Section 438 CrPC)",
        "fir_template.pdf": "FIR Draft Template / Complaint Format",
        "general_affidavit.pdf": "General Affidavit Format",
        "legal_notice_recovery.pdf": "Legal Notice for Recovery of Dues",
        "rti_application.pdf": "RTI Application Form (Under RTI Act, 2005)"
    }
    
    title = form_titles.get(filename, "Legal Document Template")
    
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=(8.5 * inch, 11 * inch),
        leftMargin=0.9 * inch,
        rightMargin=0.9 * inch,
        topMargin=0.9 * inch,
        bottomMargin=0.9 * inch
    )
    
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "FormTitleStyle",
        parent=styles["Heading1"],
        fontSize=18,
        leading=22,
        textColor=colors.HexColor("#1e3d59"),
        alignment=1, # Center
        spaceAfter=20
    )
    body_style = ParagraphStyle(
        "FormBodyStyle",
        parent=styles["Normal"],
        fontSize=11,
        leading=16,
        textColor=colors.HexColor("#333333"),
        spaceAfter=12
    )
    
    story = []
    story.append(Paragraph(title, title_style))
    story.append(Spacer(1, 10))
    
    # Add dummy/template layout lines for the legal form
    story.append(Paragraph("<b>BEFORE THE HONORABLE COURT OF _______________________</b>", body_style))
    story.append(Spacer(1, 5))
    story.append(Paragraph("<b>IN THE MATTER OF:</b>", body_style))
    story.append(Paragraph("___________________________ Complainant/Petitioner<br/>v.<br/>___________________________ Accused/Respondent", body_style))
    story.append(Spacer(1, 15))
    story.append(Paragraph("<b>APPLICATION / COMPLAINT UNDER RELEVANT PROVISIONS</b>", ParagraphStyle("SubTitle", parent=title_style, fontSize=12, leading=14, spaceAfter=15)))
    story.append(Paragraph("The Complainant / Petitioner respectfully submits as under:", body_style))
    story.append(Paragraph("1. That the petitioner is a law-abiding citizen of India residing at the address mentioned below.", body_style))
    story.append(Paragraph("2. That the facts leading to the filing of the present application/complaint are as follows: <br/><i>(State the brief facts of the case here)</i><br/><br/>________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________", body_style))
    story.append(Paragraph("3. That the petitioner is ready and willing to cooperate with any investigation/proceedings and abide by all terms and conditions laid down by this Honorable Court.", body_style))
    story.append(Paragraph("<b>PRAYER</b>", ParagraphStyle("PrayerHead", parent=body_style, fontName="Helvetica-Bold", spaceAfter=8)))
    story.append(Paragraph("In the light of the facts and circumstances stated above, it is most respectfully prayed that this Honorable Court may be pleased to grant the requested relief in the interest of justice.", body_style))
    story.append(Spacer(1, 30))
    story.append(Paragraph("<b>APPLICANT / PETITIONER</b><br/>Through Counsel<br/>Date: ____________<br/>Place: ____________", ParagraphStyle("Signature", parent=body_style, alignment=2)))
    
    doc.build(story)
    buffer.seek(0)
    
    return send_file(
        buffer,
        as_attachment=True,
        download_name=filename,
        mimetype="application/pdf"
    )


@app.route("/rights-assessor")
def rights_assessor():
    if "user" not in session:
        return redirect("/")
    return render_template("rights_assessor.html")


# ---------------------------------------------------------------------------
# History & Export
# ---------------------------------------------------------------------------

@app.route("/history")
def history():
    if "user" not in session:
        return redirect("/")
    conn = get_db()
    predictions = conn.execute(
        "SELECT * FROM predictions WHERE username=? ORDER BY timestamp DESC",
        (session["user"],)).fetchall()
    conn.close()
    return render_template("history.html", predictions=predictions)


@app.route("/export_csv")
def export_csv():
    if "user" not in session:
        return redirect("/")
    conn = get_db()
    predictions = conn.execute(
        "SELECT * FROM predictions WHERE username=? ORDER BY timestamp DESC",
        (session["user"],)).fetchall()
    conn.close()

    csv_data = StringIO()
    csv_data.write("ID,Username,State,Crime Type,Year,Crime Count,IPC Section,Timestamp\n")
    for pred in predictions:
        csv_data.write(f"{pred[0]},{pred[1]},{pred[2]},{pred[3]},{pred[4]},{pred[5]},{pred[6]},{pred[7]}\n")
    csv_data.seek(0)

    return send_file(
        BytesIO(csv_data.getvalue().encode()),
        mimetype="text/csv",
        as_attachment=True,
        download_name=f"predictions_{session['user']}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
    )


# ---------------------------------------------------------------------------
# Document Generation
# ---------------------------------------------------------------------------

def generate_fallback_fir_draft(description, location):
    matches = find_matching_crimes(description)
    ipc_sections = []
    subject = "Complaint regarding criminal incident"
    nature = "Offenses under the Indian Penal Code"
    
    if matches:
        first_match = matches[0]
        subject = f"Complaint regarding {first_match['details']['crime'].lower()} at {location}"
        nature = ", ".join([f"IPC Section {m['section']} ({m['details']['crime']})" for m in matches[:3]])
        for m in matches[:3]:
            ipc_sections.append({
                "section": str(m["section"]),
                "offense": m["details"]["crime"],
                "punishment": m["details"]["punishment"]
            })
    else:
        # Check some basic fallback words
        if "rob" in description.lower() or "theft" in description.lower() or "stole" in description.lower() or "steal" in description.lower():
            ipc_sections.append({
                "section": "379",
                "offense": "Theft",
                "punishment": "Imprisonment up to 3 years"
            })
            subject = f"Complaint regarding theft at {location}"
            nature = "IPC Section 379 (Theft)"
            
    narrative_paragraphs = [
        f"The complainant respectfully submits that the incident occurred at {location}.",
        f"Description of events: {description}",
        "The complainant requests that the police register an FIR under the appropriate provisions of the Indian Penal Code, investigate the matter immediately, and apprehend the offenders."
    ]
    formatted_narrative = "\n\n".join(narrative_paragraphs)
    
    urgency = "MEDIUM"
    urgency_keywords = ["kill", "murder", "stab", "weapon", "knife", "rape", "assault", "injury", "blood", "gun"]
    if any(k in description.lower() for k in urgency_keywords):
        urgency = "HIGH"
        
    return {
        "fir_subject": subject,
        "nature_of_offense": nature,
        "ipc_sections": ipc_sections,
        "formatted_narrative": formatted_narrative,
        "relief_sought": "Kindly register an official FIR, investigate the incident, recover any stolen property, and take appropriate action against the accused.",
        "urgency": urgency
    }


@app.route("/generate_fir_draft", methods=["POST"])
def generate_fir_draft():
    """AJAX endpoint: takes incident description → returns AI-structured FIR draft."""
    if "user" not in session:
        return jsonify({"error": "Not authenticated"}), 401

    data = request.get_json(silent=True) or {}
    incident_description = data.get("incident_description", "").strip()
    location = data.get("location", "India").strip()

    if not incident_description:
        return jsonify({"error": "Incident description is required"}), 400

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key or api_key == "your_gemini_api_key_here":
        draft = generate_fallback_fir_draft(incident_description, location)
        return jsonify({"success": True, "draft": draft})

    prompt = (
        "You are an expert Indian legal document drafter specialising in FIR (First Information Report) "
        "complaints under Indian Penal Code. Based on the incident description below, produce a structured "
        "FIR draft in the formal language used by Indian police and courts.\n\n"
        f"Incident Description: {incident_description}\n"
        f"Location: {location}\n\n"
        "Return a JSON object with EXACTLY these fields (no extra keys, no markdown):\n"
        "{\n"
        '  "fir_subject": "Brief subject line, e.g. Complaint regarding robbery and assault",\n'
        '  "nature_of_offense": "One sentence classifying the offense category",\n'
        '  "ipc_sections": [\n'
        '    {"section": "302", "offense": "Murder", "punishment": "Death or life imprisonment"}\n'
        "  ],\n"
        '  "formatted_narrative": "Full formal FIR narrative in 3-4 paragraphs. '
        'Start with: The complainant respectfully submits that... Use formal Indian legal language. '
        'Include date, time, and place of incident as described.",\n'
        '  "relief_sought": "Specific police action the complainant is requesting",\n'
        '  "urgency": "HIGH or MEDIUM or LOW"\n'
        "}\n\n"
        "Include 2-4 most applicable IPC sections only. Return ONLY valid JSON."
    )

    try:
        response = gemini_client.models.generate_content(
            model="gemini-2.5-flash", contents=prompt
        )
        raw = response.text.strip()
        # Strip markdown code fences if present
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
        draft = json.loads(raw)
        return jsonify({"success": True, "draft": draft})
    except json.JSONDecodeError:
        # Fallback: return raw text as narrative
        return jsonify({"success": True, "draft": {
            "fir_subject": "Legal Complaint",
            "nature_of_offense": "",
            "ipc_sections": [],
            "formatted_narrative": response.text,
            "relief_sought": "Register FIR and take appropriate legal action.",
            "urgency": "MEDIUM",
        }})
    except Exception as e:
        draft = generate_fallback_fir_draft(incident_description, location)
        return jsonify({"success": True, "draft": draft})


def _build_fir_pdf(buffer, form):
    """Build a professional FIR PDF using reportlab platypus."""
    doc = SimpleDocTemplate(
        buffer,
        pagesize=(8.5 * inch, 11 * inch),
        leftMargin=0.9 * inch,
        rightMargin=0.9 * inch,
        topMargin=0.7 * inch,
        bottomMargin=0.8 * inch,
    )

    base = getSampleStyleSheet()
    heading = ParagraphStyle("FIRHeading", parent=base["Normal"],
                              fontSize=15, fontName="Helvetica-Bold",
                              alignment=TA_CENTER, spaceAfter=4)
    sub_heading = ParagraphStyle("FIRSub", parent=base["Normal"],
                                 fontSize=10, fontName="Helvetica",
                                 alignment=TA_CENTER, spaceAfter=10)
    section_title = ParagraphStyle("SectionTitle", parent=base["Normal"],
                                   fontSize=10, fontName="Helvetica-Bold",
                                   spaceBefore=10, spaceAfter=4,
                                   textColor=colors.HexColor("#1a3a5c"))
    body = ParagraphStyle("Body", parent=base["Normal"],
                          fontSize=9.5, fontName="Helvetica",
                          leading=15, alignment=TA_JUSTIFY, spaceAfter=6)
    label = ParagraphStyle("Label", parent=base["Normal"],
                           fontSize=9, fontName="Helvetica-Bold", spaceAfter=2)
    value = ParagraphStyle("Value", parent=base["Normal"],
                           fontSize=9, fontName="Helvetica", spaceAfter=5)
    small_note = ParagraphStyle("SmallNote", parent=base["Normal"],
                                fontSize=8, fontName="Helvetica-Oblique",
                                textColor=colors.grey, alignment=TA_CENTER)

    def field_row(lbl, val):
        return [
            Paragraph(lbl, label),
            Paragraph(val or "—", value),
        ]

    story = []

    # ── Title block ──────────────────────────────────────────────────────────
    story.append(Paragraph("FIRST INFORMATION REPORT", heading))
    story.append(Paragraph("(Under Section 154 Cr.P.C.)", sub_heading))
    story.append(HRFlowable(width="100%", thickness=2, color=colors.HexColor("#1a3a5c")))
    story.append(Spacer(1, 8))

    # ── Meta table: FIR No / Date / Police Station ────────────────────────
    meta = Table(
        [
            [
                Paragraph("<b>FIR No.:</b> _______________", body),
                Paragraph(f"<b>Date:</b> {datetime.now().strftime('%d/%m/%Y')}", body),
            ],
            [
                Paragraph(f"<b>Police Station:</b> {form.get('police_station', '')}",  body),
                Paragraph(f"<b>State:</b> {form.get('state', '')}", body),
            ],
        ],
        colWidths=[3.35 * inch, 3.35 * inch],
    )
    meta.setStyle(TableStyle([
        ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#1a3a5c")),
        ("INNERGRID", (0, 0), (-1, -1), 0.25, colors.lightgrey),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eef3f8")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(meta)
    story.append(Spacer(1, 8))

    # Subject
    subject = form.get("ai_subject") or "Legal Complaint"
    story.append(Paragraph("SUBJECT", section_title))
    story.append(Paragraph(subject, body))
    story.append(HRFlowable(width="100%", thickness=0.5, color=colors.lightgrey))

    # ── Complainant Details ───────────────────────────────────────────────
    story.append(Paragraph("1. COMPLAINANT DETAILS", section_title))
    comp_table = Table(
        [
            field_row("Full Name:", form.get("complainant_name")),
            field_row("Address:", form.get("complainant_address")),
            field_row("Phone:", form.get("complainant_phone")),
        ],
        colWidths=[1.4 * inch, 5.3 * inch],
    )
    comp_table.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    story.append(comp_table)
    story.append(HRFlowable(width="100%", thickness=0.5, color=colors.lightgrey))

    # ── Accused Details ───────────────────────────────────────────────────
    story.append(Paragraph("2. ACCUSED DETAILS", section_title))
    acc_table = Table(
        [field_row("Name / Description:", form.get("accused_name") or "Unknown / Not identified")],
        colWidths=[1.4 * inch, 5.3 * inch],
    )
    acc_table.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    story.append(acc_table)
    story.append(HRFlowable(width="100%", thickness=0.5, color=colors.lightgrey))

    # ── Incident Details ──────────────────────────────────────────────────
    story.append(Paragraph("3. INCIDENT DETAILS", section_title))
    inc_table = Table(
        [
            field_row("Date of Incident:", form.get("incident_date")),
            field_row("Location:", form.get("incident_location")),
            field_row("Nature of Offense:", form.get("ai_nature")),
        ],
        colWidths=[1.4 * inch, 5.3 * inch],
    )
    inc_table.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    story.append(inc_table)
    story.append(HRFlowable(width="100%", thickness=0.5, color=colors.lightgrey))

    # ── Narrative ─────────────────────────────────────────────────────────
    story.append(Paragraph("4. PARTICULARS OF COMPLAINT", section_title))
    narrative = form.get("ai_narrative", "").strip()
    for para in narrative.split("\n"):
        para = para.strip()
        if para:
            story.append(Paragraph(para, body))
    story.append(HRFlowable(width="100%", thickness=0.5, color=colors.lightgrey))

    # ── IPC Sections ──────────────────────────────────────────────────────
    story.append(Paragraph("5. APPLICABLE IPC SECTIONS", section_title))
    try:
        ipc_list = json.loads(form.get("ai_ipc_sections", "[]"))
    except Exception:
        ipc_list = []

    if ipc_list:
        ipc_header = [
            Paragraph("<b>Section</b>", label),
            Paragraph("<b>Offense</b>", label),
            Paragraph("<b>Punishment</b>", label),
        ]
        ipc_rows = [ipc_header] + [
            [
                Paragraph(f"IPC §{s.get('section', '')}", body),
                Paragraph(s.get("offense", ""), body),
                Paragraph(s.get("punishment", ""), body),
            ]
            for s in ipc_list
        ]
        ipc_table = Table(ipc_rows, colWidths=[1.0 * inch, 2.2 * inch, 3.5 * inch])
        ipc_table.setStyle(TableStyle([
            ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#1a3a5c")),
            ("INNERGRID", (0, 0), (-1, -1), 0.25, colors.lightgrey),
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1a3a5c")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ]))
        story.append(ipc_table)
    else:
        story.append(Paragraph("IPC sections to be determined by investigating officer.", body))
    story.append(HRFlowable(width="100%", thickness=0.5, color=colors.lightgrey))

    # ── Relief Sought ─────────────────────────────────────────────────────
    story.append(Paragraph("6. RELIEF SOUGHT", section_title))
    story.append(Paragraph(form.get("ai_relief") or "Register FIR and take appropriate legal action.", body))
    story.append(HRFlowable(width="100%", thickness=0.5, color=colors.lightgrey))

    # ── Declaration & Signature ───────────────────────────────────────────
    story.append(Spacer(1, 6))
    story.append(Paragraph("7. DECLARATION", section_title))
    declaration = (
        f"I, <b>{form.get('complainant_name', '______')}</b>, hereby declare that the information "
        "given above is true and correct to the best of my knowledge and belief. I understand that "
        "giving false information is a punishable offence under Section 182 of the Indian Penal Code."
    )
    story.append(Paragraph(declaration, body))
    story.append(Spacer(1, 20))

    sig_table = Table(
        [[
            Paragraph("_______________________________<br/>Signature of Complainant<br/>"
                      f"Name: {form.get('complainant_name', '')}", body),
            Paragraph(f"_______________________________<br/>Date: {datetime.now().strftime('%d/%m/%Y')}<br/>"
                      "Place: ___________________", body),
        ]],
        colWidths=[3.35 * inch, 3.35 * inch],
    )
    story.append(sig_table)
    story.append(Spacer(1, 10))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#1a3a5c")))
    story.append(Spacer(1, 4))
    story.append(Paragraph(
        "This document was drafted with AI assistance via Legal Scan. "
        "For official submission, please have this reviewed by a qualified advocate or visit your local police station.",
        small_note,
    ))

    doc.build(story)


@app.route("/generate_document", methods=["GET", "POST"])
def generate_document():
    if "user" not in session:
        return redirect("/")

    if request.method == "POST":
        buffer = BytesIO()
        _build_fir_pdf(buffer, request.form)
        buffer.seek(0)
        name = request.form.get("complainant_name", "complainant")
        return send_file(
            buffer,
            mimetype="application/pdf",
            as_attachment=True,
            download_name=f"FIR_{name}_{datetime.now().strftime('%Y%m%d')}.pdf",
        )

    return render_template("generate_document.html", states=states)


if __name__ == "__main__":
    app.run(debug=True)
