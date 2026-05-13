from flask import Flask, render_template, request, redirect, session, send_file
import pickle
import numpy as np
import csv
import os

# PDF
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet

app = Flask(__name__)
app.secret_key = "secret123"

# Load ML model
model = pickle.load(open('model.pkl', 'rb'))

# ---------------- LOGIN PAGE ----------------
@app.route('/')
def login_page():
    return render_template('login.html')


# ---------------- LOGIN ----------------
@app.route('/login', methods=['POST'])
def login():
    session['user'] = request.form['username']
    return redirect('/home')


# ---------------- HOME ----------------
@app.route('/home')
def home():
    if 'user' not in session:
        return redirect('/')
    return render_template('home.html', user=session['user'])


# ---------------- FORM ----------------
@app.route('/form')
def form():
    if 'user' not in session:
        return redirect('/')
    return render_template('form.html', user=session['user'])


# ---------------- PREDICT ----------------
@app.route('/predict', methods=['POST'])
def predict():
    if 'user' not in session:
        return redirect('/')

    try:
        # 📥 Inputs
        nitrogen = float(request.form['N'])
        temp = float(request.form['temperature'])
        ph = float(request.form['ph'])
        rain = float(request.form['rainfall'])

        # 📊 Model Prediction
        input_data = np.array([[nitrogen, temp, ph, rain]])
        crop = model.predict(input_data)[0]

        # 💧 Irrigation Logic
        if rain > 200:
            irrigation = "No immediate irrigation needed"
        elif rain > 150:
            irrigation = "Irrigate in 2 days"
        else:
            irrigation = "Irrigate today"

        # 🌱 Fertilizer Logic
        if nitrogen < 50:
            fertilizer = "Add Nitrogen-rich fertilizer"
        elif nitrogen < 80:
            fertilizer = "Use balanced fertilizer"
        else:
            fertilizer = "Minimal fertilizer required"

        # 🦠 Disease Risk Logic
        if rain > 200:
            disease = "High risk"
        elif rain > 150:
            disease = "Moderate risk"
        else:
            disease = "Low risk"

        # 📦 Final Result
        result = {
            "User": session['user'],
            "Nitrogen": nitrogen,
            "Temperature": temp,
            "pH": ph,
            "Rainfall": rain,
            "Crop": crop.capitalize(),
            "Irrigation": irrigation,
            "Fertilizer": fertilizer,
            "Disease": disease
        }

        # 💾 Save to CSV
        file_exists = os.path.isfile("history.csv")
        with open("history.csv", "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=result.keys())
            if not file_exists:
                writer.writeheader()
            writer.writerow(result)

        # 💾 Save session
        session['last_result'] = result

        return render_template("form.html",
                               user=session['user'],
                               result=result,
                               form=request.form)

    except Exception as e:
        print(e)
        return render_template("form.html",
                               user=session['user'],
                               error="⚠️ Enter valid numeric values")


# ---------------- DOWNLOAD PDF ----------------
@app.route('/download_pdf')
def download_pdf():
    if 'last_result' not in session:
        return "⚠️ No report available. Please predict first."

    data = session['last_result']

    file_path = f"{data['User']}_report.pdf"

    doc = SimpleDocTemplate(file_path)
    styles = getSampleStyleSheet()

    content = []

    # Title
    content.append(Paragraph("<b>AI Smart Farming Report</b>", styles['Title']))
    content.append(Spacer(1, 20))

    # User
    content.append(Paragraph(f"<b>User:</b> {data['User']}", styles['Normal']))
    content.append(Spacer(1, 15))

    # Input Section
    content.append(Paragraph("<b>Input Details</b>", styles['Heading2']))
    content.append(Spacer(1, 10))
    content.append(Paragraph(f"Nitrogen: {data['Nitrogen']}", styles['Normal']))
    content.append(Paragraph(f"Temperature: {data['Temperature']}", styles['Normal']))
    content.append(Paragraph(f"pH: {data['pH']}", styles['Normal']))
    content.append(Paragraph(f"Rainfall: {data['Rainfall']}", styles['Normal']))

    content.append(Spacer(1, 15))

    # Output Section
    content.append(Paragraph("<b>Prediction Result</b>", styles['Heading2']))
    content.append(Spacer(1, 10))
    content.append(Paragraph(f"Crop: {data['Crop']}", styles['Normal']))
    content.append(Paragraph(f"Irrigation: {data['Irrigation']}", styles['Normal']))
    content.append(Paragraph(f"Fertilizer: {data['Fertilizer']}", styles['Normal']))
    content.append(Paragraph(f"Disease Risk: {data['Disease']}", styles['Normal']))

    doc.build(content)

    return send_file(file_path, as_attachment=True)


# ---------------- DOWNLOAD ALL ----------------
@app.route('/download_all')
def download_all():
    if not os.path.exists("history.csv"):
        return "⚠️ No reports available yet."
    return send_file("history.csv", as_attachment=True)


# ---------------- LOGOUT ----------------
@app.route('/logout')
def logout():
    session.clear()
    return redirect('/')


# ---------------- RUN ----------------
if __name__ == "__main__":
    app.run(debug=True)