import whisper
import os
# Pastikan ini tidak di dalam try-except yang menyembunyikan error
from nlp_engine import score_verbal
# --- IMPORT MODUL TEMAN (AZIZ) ---
try:
    from nlp_engine import score_verbal  # Asumsi nama fungsi Aziz 'score_verbal'
except ImportError:
    print("⚠️ Warning: Modul nlp_engine.py belum ada atau error.")
    def score_verbal(text, key): return 50  # Dummy function biar gak crash
# Kamu mungkin perlu library untuk load audio seperti librosa atau pydub

# Model harus dimuat di luar fungsi agar cepat (misal, di app.py)
# Global Model Placeholder (Asumsi ini di load di tempat lain)
# WHISPER_MODEL = whisper.load_model("base") 

def transcribe_audio(audio_file_path, model):
    """
    Fungsi untuk mentranskripsi audio menggunakan Whisper.
    """
    if not os.path.exists(audio_file_path):
        raise FileNotFoundError(f"File tidak ditemukan: {audio_file_path}")

    # Fungsi transkripsi Whisper yang sebenarnya
    result = model.transcribe(
        audio_file_path,
        language="id",
        verbose=True, # Tampilkan progress di terminal
        # Penting! Pastikan format output segment sudah sesuai kebutuhanmu
    )

    # Whisper versi terbaru sering menghasilkan output dalam format dict
    # yang mencakup 'text' (utuh) dan 'segments' (per kata/kalimat + timestamps).
    
    # Karena kita butuh segments untuk WPM, kita harus pastikan formatnya benar.
    # Jika model.transcribe tidak langsung memberi segments, kamu mungkin perlu memprosesnya.
    
    return {
        'text': result['text'],
        'segments': result['segments'] 
        # Pastikan format segments adalah list of dicts: 
        # [{'text':..., 'start':..., 'end':...}, ...]
    }





def calculate_wpm(whisper_segments):
    """Menghitung Words Per Minute (WPM) dan total durasi bicara."""
    
    total_words = 0
    start_time = float('inf')  # Waktu mulai bicara (awal)
    end_time = 0.0              # Waktu selesai bicara (akhir)

    for segment in whisper_segments:
        # Asumsi 'text' sudah berisi kata-kata per segment
        words_in_segment = len(segment['text'].split()) 
        total_words += words_in_segment
        
        # Cari waktu mulai yang paling awal dan waktu akhir yang paling akhir
        if segment['start'] < start_time:
            start_time = segment['start']
        if segment['end'] > end_time:
            end_time = segment['end']

    if total_words == 0:
        return 0, 0.0

    # Total durasi bicara (dalam detik)
    speaking_duration = end_time - start_time
    
    # Menghitung WPM
    if speaking_duration > 0:
        wpm = (total_words / speaking_duration) * 60
        return round(wpm, 2), round(speaking_duration, 2)
    else:
        return 0, 0.0

# Contoh penggunaan (Nanti diintegrasikan dengan output Whisper yang sebenarnya)
# Segments ini meniru output yang didapatkan dari Whisper
dummy_segments = [
    {'text': 'Ini adalah', 'start': 0.5, 'end': 1.5},
    {'text': 'contoh kalimat', 'start': 2.0, 'end': 3.5}
]

# wpm, durasi = calculate_wpm(dummy_segments)
# print(f"WPM: {wpm}, Durasi Bicara: {durasi} detik")

def calculate_pauses(whisper_segments, threshold=0.5):
    """Menghitung total durasi jeda yang melebihi ambang batas."""
    
    total_pause_duration = 0.0
    
    # Kita hanya perlu membandingkan segment N dengan segment N-1
    for i in range(1, len(whisper_segments)):
        prev_end_time = whisper_segments[i-1]['end']
        current_start_time = whisper_segments[i]['start']
        
        # Menghitung selisih waktu
        pause_duration = current_start_time - prev_end_time
        
        if pause_duration > threshold:
            total_pause_duration += pause_duration
            
    # Asumsi: Jeda di awal dan akhir tidak dihitung
    return round(total_pause_duration, 2)

# Contoh penggunaan
# total_jeda = calculate_pauses(dummy_segments)
# print(f"Total Jeda (>0.5s): {total_jeda} detik")

# audio_analysis.py

# ... (fungsi calculate_wpm dan calculate_pauses di sini) ...

# --- Bagian Integrasi (sementara diletakkan di sini) ---

# Pastikan import nlp_engine sudah mencakup analyze_sentiment
from nlp_engine import score_verbal, analyze_sentiment 

def main_process(audio_file_path, key_answer, model_whisper):
    
    # --- 1. TRANSKRIPSI ---
    print("STATUS: 1/5 - Transkripsi...")
    # ... (Gunakan kode transkripsi yang sudah ada/terakhir kamu pakai) ...
    # Agar ringkas, saya asumsikan transcribe_audio sudah kamu buat sebelumnya
    transcript_result = transcribe_audio(audio_file_path, model_whisper)
    full_text = transcript_result['text']
    segments = transcript_result['segments']

    # --- 2. NON-VERBAL (WPM) ---
    print("STATUS: 2/5 - Hitung WPM...")
    try:
        wpm, _ = calculate_wpm(segments)
        if 100 <= wpm <= 160: non_verbal_score = 100
        elif wpm > 160: non_verbal_score = 80
        else: non_verbal_score = 60
    except:
        wpm = 0
        non_verbal_score = 50

    # --- 3. VERBAL (RELEVANSI) ---
    print("STATUS: 3/5 - Hitung Relevansi...")
    verbal_score = score_verbal(full_text, key_answer)

    # --- 4. SENTIMEN (BARU!) ---
    print("STATUS: 4/5 - Cek Sentimen...")
    sentiment_label, sentiment_desc = analyze_sentiment(full_text)

    # --- 5. GENERATE SARAN (BARU!) ---
    suggestions = []
    
    # Saran berdasarkan WPM
    if wpm < 100:
        suggestions.append("⚠️ **Tempo Bicara:** Terlalu lambat. Cobalah bicara lebih lancar dan kurangi jeda berpikir.")
    elif wpm > 160:
        suggestions.append("⚠️ **Tempo Bicara:** Terlalu cepat. Pelankan sedikit agar artikulasi lebih jelas.")
    else:
        suggestions.append("✅ **Tempo Bicara:** Kecepatan bicara sudah sangat baik.")

    # Saran berdasarkan Relevansi
    if verbal_score < 60:
        suggestions.append("⚠️ **Konten:** Jawaban kurang relevan. Pastikan menggunakan istilah teknis yang sesuai dengan pertanyaan (misal: CNN, Layer, Optimizer).")
    elif verbal_score < 85:
        suggestions.append("ℹ️ **Konten:** Jawaban sudah nyambung, tapi bisa lebih detail lagi menjelaskan langkah-langkahnya.")
    else:
        suggestions.append("✅ **Konten:** Jawaban sangat komprehensif dan relevan.")

    # Saran berdasarkan Sentimen
    if sentiment_label == "Negatif":
        suggestions.append("⚠️ **Sikap:** Terdeteksi ragu-ragu atau negatif. Gunakan kalimat yang lebih optimis dan percaya diri.")

    # Hitung Skor Akhir
    final_score = (verbal_score * 0.6) + (non_verbal_score * 0.4)

    return {
        "full_text": full_text,
        "wpm": wpm,
        "verbal_score": verbal_score,
        "non_verbal_score": non_verbal_score,
        "final_score": round(final_score, 2),
        "sentiment_label": sentiment_label, # Baru
        "sentiment_desc": sentiment_desc,   # Baru
        "suggestions": suggestions          # Baru
    }
    

# *NOTE: Kamu harus membuat atau mengimport fungsi 'transcribe_audio' agar kode ini berjalan.*