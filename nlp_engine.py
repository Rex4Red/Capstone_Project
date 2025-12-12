from sentence_transformers import SentenceTransformer, util
import numpy as np

print("⏳ Memuat Model NLP...")
model_nlp = SentenceTransformer('all-MiniLM-L6-v2')
print("✅ Model NLP Siap!")

def score_verbal(candidate_text, key_answer):
    if not candidate_text or not key_answer:
        return 0
    
    # ---------------------------------------------------------
    # 1. SEMANTIC SCORE (Kecocokan Makna)
    # ---------------------------------------------------------
    embedding_1 = model_nlp.encode(candidate_text, convert_to_tensor=True)
    embedding_2 = model_nlp.encode(key_answer, convert_to_tensor=True)
    
    similarity = util.pytorch_cos_sim(embedding_1, embedding_2)
    semantic_score = similarity.item() * 100
    semantic_score = max(0, semantic_score) # Jangan biarkan negatif
    
    # ---------------------------------------------------------
    # 2. ANALISIS TIPE INPUT (Keyword List vs Kalimat)
    # ---------------------------------------------------------
    # Pecah berdasarkan koma
    raw_keywords = [k.strip().lower() for k in key_answer.split(',')]
    
    # Cek rata-rata panjang kata per-potongan
    # Jika rata-rata panjangnya > 3 kata, berarti itu kemungkinan KALIMAT, bukan keyword tunggal.
    avg_word_count = np.mean([len(k.split()) for k in raw_keywords])
    
    is_sentence_mode = avg_word_count > 3
    
    # ---------------------------------------------------------
    # 3. PERHITUNGAN SKOR AKHIR
    # ---------------------------------------------------------
    if is_sentence_mode:
        # MODE KALIMAT: Percaya penuh pada Semantic Score
        # Karena mencocokkan kata per kata pada kalimat panjang itu sulit & tidak adil.
        print(f"Info: Mode Kalimat Terdeteksi. Semantic Score: {semantic_score}")
        final_score = semantic_score
        
    else:
        # MODE KEYWORD LIST: Gunakan Bobot Campuran
        matches = 0
        text_lower = candidate_text.lower()
        for key in raw_keywords:
            if key in text_lower:
                matches += 1
        
        if len(raw_keywords) > 0:
            keyword_score = (matches / len(raw_keywords)) * 100
        else:
            keyword_score = 0
            
        print(f"Info: Mode Keyword. Kw: {keyword_score}, Sem: {semantic_score}")
        # Bobot: 60% Semantic, 40% Keyword (Biar kalau keyword disebut semua, nilai tetap tinggi)
        final_score = (semantic_score * 0.6) + (keyword_score * 0.4)

    return max(0, min(100, round(final_score, 2)))

# nlp_engine.py (Tambahkan fungsi ini di paling bawah)

def convert_to_rubric_scale(score_100):
    """Mengubah skor 0-100 menjadi skala 0-4 sesuai rubrik."""
    if score_100 < 20: return 0
    elif score_100 < 40: return 1
    elif score_100 < 60: return 2
    elif score_100 < 80: return 3
    else: return 4

def get_reason_from_score(score_4_scale):
    """Memberikan alasan otomatis berdasarkan skor."""
    reasons = {
        0: "Unanswered or completely irrelevant.",
        1: "Minimal or vague response.",
        2: "General response with limited details.",
        3: "Specific explanation with basic understanding.",
        4: "Comprehensive, clear, and detailed response."
    }
    return reasons.get(score_4_scale, "No reason provided.")

from textblob import TextBlob # Import ini di paling atas file!

# ... (Kode fungsi score_verbal biarkan saja) ...

def analyze_sentiment(text):
    """
    Mendeteksi sentimen jawaban: Positif, Negatif, atau Netral.
    Menggunakan TextBlob (Polarity Score).
    """
    analysis = TextBlob(text)
    polarity = analysis.sentiment.polarity # Nilai -1.0 s/d 1.0
    
    if polarity > 0.1:
        return "Positif", "Percaya Diri"
    elif polarity < -0.1:
        return "Negatif", "Kurang Yakin/Pesimis"
    else:
        return "Netral", "Datar"