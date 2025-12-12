from flask import Flask, render_template, request, jsonify
import os
import whisper
import json
from datetime import datetime
from audio_analysis import main_process

app = Flask(__name__)
UPLOAD_FOLDER = 'static/uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# --- 1. LOAD MODEL (Hanya sekali saat server start) ---
print("⏳ Loading Whisper Model...")
model = whisper.load_model("medium.en") # atau "small"
print("✅ Model Siap!")

# --- 2. HELPER FUNCTIONS ---
def convert_to_rubric_scale(score_100):
    if score_100 < 20: return 0
    elif score_100 < 40: return 1
    elif score_100 < 60: return 2
    elif score_100 < 80: return 3
    else: return 4

def get_reason_from_score(score_4_scale):
    reasons = {
        0: "Unanswered or completely irrelevant.",
        1: "Minimal or vague response.",
        2: "General response with limited details.",
        3: "Specific explanation showing basic understanding.",
        4: "Comprehensive, clear, and detailed response."
    }
    return reasons.get(score_4_scale, "No reason provided.")

# Database Soal (Sama seperti sebelumnya)
QUESTIONS_DB = {
    1: {"q": "Can you share any specific challenges you faced while working on certification and how you overcame them?", "key": "Provides a detailed description of specific challenges encountered during the certification. Offers clear explanations of how each challenge was overcome. Demonstrates strong understanding of technical aspects and problem-solving skills."},
    2: {"q": "Can you describe your experience with transfer learning in TensorFlow? How did it benefit your projects?", "key": "Offers a detailed description of personal experience using transfer learning in TensorFlow. Provides specific examples of projects and clearly explains the benefits gained. Demonstrates strong understanding of transfer learning concepts."},
    3: {"q": "Describe a complex TensorFlow model you have built and the steps you took to ensure its accuracy and efficiency", "key": "Provides specific details about the model's architecture, features, and purpose. Clearly explains steps taken to ensure accuracy and efficiency like preprocessing and regularization. Demonstrates strong understanding of TensorFlow."},
    4: {"q": "Explain how to implement dropout in a TensorFlow model and the effect it has on training.", "key": "Provides a detailed explanation of how to implement dropout including code examples like tf.keras.layers.Dropout. Clearly explains the effect of dropout such as preventing overfitting by deactivating neurons."},
    5: {"q": "Describe the process of building a convolutional neural network (CNN) using TensorFlow for image classification.", "key": "Provides a detailed step-by-step description of building a CNN. Covers key components including data loading, layers (conv, pool), compilation, and training. Demonstrates strong understanding of CNNs."}
}

# --- 3. ROUTES (HALAMAN WEB) ---

@app.route('/', methods=['GET'])
def index():
    # Tampilkan halaman input
    return render_template('index.html', questions=QUESTIONS_DB)

@app.route('/analyze', methods=['POST'])
def analyze():
    if 'file' not in request.files:
        return "No file uploaded", 400
    
    file = request.files['file']
    question_id = request.form.get('question_id')
    custom_q = request.form.get('custom_question')
    custom_k = request.form.get('custom_key')

    # Tentukan Soal & Kunci
    if question_id == "custom":
        q_text = custom_q
        k_text = custom_k
        q_id_json = 999
    else:
        q_data = QUESTIONS_DB.get(int(question_id))
        q_text = q_data['q']
        k_text = q_data['key']
        q_id_json = int(question_id)

    # Simpan File
    if file.filename == '': return "No selected file", 400
    file_path = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
    file.save(file_path)

    # --- JALANKAN PROSES AI ---
    try:
        # Panggil fungsi otak (audio_analysis.py)
        hasil = main_process(file_path, k_text, model)
        
        # Hapus file setelah diproses (Opsional)
        # os.remove(file_path) 

        # --- SUSUN JSON PAYLOAD (Sesuai Dokumen) ---
        final_score = hasil['final_score']
        rubric_score = convert_to_rubric_scale(final_score)
        
        payload = {
            "assessorProfile": {"id": 47, "name": "AI System", "photoUrl": "-"},
            "decision": "Auto-Graded",
            "reviewedAt": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "scoresOverview": {
                "project": 100, 
                "interview": final_score, 
                "total": (100 + final_score)/2
            },
            "reviewChecklistResult": {
                "interviews": {
                    "minScore": 0, "maxScore": 4,
                    "scores": [{
                        "id": q_id_json,
                        "score": rubric_score,
                        "reason": get_reason_from_score(rubric_score) + f" (WPM: {hasil['wpm']})"
                    }]
                }
            },
            "Overall notes": f"Transkrip: {hasil['full_text'][:100]}..."
        }

        # Kirim data ke halaman hasil
        return render_template('result.html', hasil=hasil, payload=json.dumps(payload, indent=4), q_text=q_text)

    except Exception as e:
        return f"Error processing: {str(e)}", 500

if __name__ == '__main__':
    app.run(debug=True)