import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ==============================================================================
# KONFIGURASI HALAMAN STREAMLIT
# ==============================================================================
st.set_page_config(
    page_title="Deteksi Aritmia (CNN-LSTM From Scratch)",
    page_icon="🫀",
    layout="wide"
)

# ==============================================================================
# BAGIAN 1: FUNGSI AKTIVASI & TURUNANNYA (SESUAI MATERI 2 & SLP PAK FAUZAN)
# ==============================================================================
def binary_sigmoid(v, alpha=1.0):
    """
    Binary Sigmoid Function (Materi 2 Slide 12 & SLP):
    y = 1 / (1 + exp(-alpha * v))
    np.clip digunakan untuk mencegah overflow pada perhitungan eksponensial.
    """
    v_clipped = np.clip(alpha * v, -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-v_clipped))

def d_binary_sigmoid(y, alpha=1.0):
    """
    Turunan pertama Binary Sigmoid g(v) (SLP Slide 3 & MLP.pdf):
    g(v) = alpha * y * (1 - y)
    """
    return alpha * y * (1.0 - y)

def bipolar_sigmoid(v, alpha=1.0):
    """
    Hyperbolic Tangent / Bipolar Sigmoid Function (Materi 2 Slide 13):
    y = (1 - exp(-2 * alpha * v)) / (1 + exp(-2 * alpha * v))
    """
    v_clipped = np.clip(2.0 * alpha * v, -50.0, 50.0)
    exp_neg = np.exp(-v_clipped)
    return (1.0 - exp_neg) / (1.0 + exp_neg)

def d_bipolar_sigmoid(y, alpha=1.0):
    """
    Turunan pertama Bipolar Sigmoid g(v) (SLP Slide 3 & MLP.pdf):
    g(v) = alpha * (1 - y^2)
    """
    return alpha * (1.0 - y ** 2)

def relu(v):
    """
    Rectified Linear Unit / ReLU (Materi 2 Slide 14):
    y = max(0, v)
    """
    return np.maximum(0.0, v)

def d_relu(v):
    """Turunan ReLU: 1 jika v > 0, selain itu 0."""
    return (v > 0).astype(float)


# ==============================================================================
# BAGIAN 2: GENERATOR SINYAL ECG SINTETIS & DETEKSI R-PEAK (FROM SCRATCH)
# ==============================================================================
def generate_ecg_signal(bpm, duration=5.0, fs=100, noise_level=0.05):
    """
    Membuat sinyal ECG sintetis realistis (gelombang P-QRS-T) berdasarkan BPM.
    Berguna jika ingin langsung mencoba training dengan jumlah data banyak
    (mencegah overfitting sesuai arahan dosen) sebelum upload CSV asli.
    """
    n_samples = int(duration * fs)
    t = np.linspace(0, duration, n_samples)
    signal = np.zeros(n_samples)

    # Interval RR dalam detik = 60 / BPM
    rr_interval = 60.0 / bpm
    # Posisi awal puncak R dibuat sedikit acak agar variasi data realistis
    r_pos = np.random.uniform(0.15, min(0.5, rr_interval * 0.8))

    while r_pos < duration - 0.1:
        # Gelombang P (depolarisasi atrium)
        signal += 0.15 * np.exp(-((t - (r_pos - 0.14)) ** 2) / (2 * 0.025 ** 2))
        # Gelombang Q
        signal -= 0.15 * np.exp(-((t - (r_pos - 0.03)) ** 2) / (2 * 0.010 ** 2))
        # Gelombang R (puncak utama kompleks QRS)
        signal += 1.20 * np.exp(-((t - r_pos) ** 2) / (2 * 0.012 ** 2))
        # Gelombang S
        signal -= 0.25 * np.exp(-((t - (r_pos + 0.03)) ** 2) / (2 * 0.012 ** 2))
        # Gelombang T (repolarisasi ventrikel)
        signal += 0.30 * np.exp(-((t - (r_pos + 0.20)) ** 2) / (2 * 0.045 ** 2))

        # Tambah sedikit variabilitas alami (HRV) pada interval RR berikutnya
        jitter = np.random.normal(0, 0.02 * rr_interval)
        r_pos += max(0.25, rr_interval + jitter)

    # Tambah noise baseline & sensor
    signal += np.random.normal(0, noise_level, n_samples)
    return signal

def detect_r_peaks_manual(signal, fs=100):
    """
    Mendeteksi indeks puncak R (R-Peak) secara manual tanpa library scipy.
    Menghitung rata-rata interval RR dan estimasi Heart Rate (BPM).
    """
    sig_norm = (signal - np.mean(signal)) / (np.std(signal) + 1e-8)
    threshold = 1.5  # Ambang batas z-score untuk mendeteksi puncak R yang tajam
    min_dist = int(0.25 * fs)  # Periode refrakter minimum (0.25 detik = maks 240 BPM)

    peaks = []
    for i in range(1, len(sig_norm) - 1):
        # Cek apakah titik i adalah maksimum lokal dan di atas threshold
        if sig_norm[i] > threshold and sig_norm[i] > sig_norm[i - 1] and sig_norm[i] >= sig_norm[i + 1]:
            if len(peaks) == 0 or (i - peaks[-1]) >= min_dist:
                peaks.append(i)
            elif sig_norm[i] > sig_norm[peaks[-1]]:
                # Jika terlalu dekat, ambil puncak yang lebih tinggi
                peaks[-1] = i

    peaks = np.array(peaks, dtype=int)
    if len(peaks) >= 2:
        rr_intervals = np.diff(peaks) / float(fs)  # dalam detik
        mean_rr = float(np.mean(rr_intervals))
        est_bpm = 60.0 / mean_rr if mean_rr > 0 else 0.0
    else:
        rr_intervals = np.array([])
        mean_rr = 0.0
        est_bpm = 0.0

    return peaks, rr_intervals, mean_rr, est_bpm


# ==============================================================================
# BAGIAN 3: ARSITEKTUR 1D CNN - LSTM FROM SCRATCH (NUMPY MURNI)
# ==============================================================================
class CNNLSTMFromScratch:
    def __init__(self, seq_len=500, num_filters=4, kernel_size=7, conv_stride=2,
                 pool_size=10, lstm_hidden=8, num_classes=2, alpha=1.0, seed=42):
        """
        Inisialisasi arsitektur hybrid 1D CNN + LSTM + Output Layer (MLP).
        - 1D CNN: Ekstraksi bentuk gelombang & puncak QRS lokal.
        - Max Pooling: Mereduksi dimensi menjadi urutan waktu (time steps).
        - LSTM: Mengingat pola berulang / jarak temporal antar gelombang.
        - Output Layer: Klasifikasi 2 kelas ([1, 0] = Bradikardia, [0, 1] = Takikardia).
        """
        np.random.seed(seed)
        self.seq_len = seq_len
        self.num_filters = num_filters
        self.kernel_size = kernel_size
        self.conv_stride = conv_stride
        self.pool_size = pool_size
        self.H = lstm_hidden
        self.num_classes = num_classes
        self.alpha = alpha

        # --- 1. Inisialisasi Bobot & Bias 1D CNN (nilai random kecil, Materi 4 Slide 16) ---
        self.W_conv = np.random.uniform(-0.3, 0.3, (num_filters, kernel_size))
        self.th_conv = np.zeros(num_filters)

        # --- 2. Inisialisasi Bobot & Bias LSTM ---
        # Input ke setiap gerbang LSTM adalah gabungan [h_{t-1}, x_t] berukuran (H + num_filters)
        concat_dim = self.H + self.num_filters
        scale = 0.5 / np.sqrt(concat_dim)  # Heuristik inisialisasi bobot kecil

        # Forget gate (f), Input gate (i), Candidate cell (c), Output gate (o)
        self.Wf = np.random.uniform(-scale, scale, (self.H, concat_dim))
        self.bf = np.ones(self.H) * 0.5  # Bias forget gate positif agar awal mudah mengingat

        self.Wi = np.random.uniform(-scale, scale, (self.H, concat_dim))
        self.bi = np.zeros(self.H)

        self.Wc = np.random.uniform(-scale, scale, (self.H, concat_dim))
        self.bc = np.zeros(self.H)

        self.Wo = np.random.uniform(-scale, scale, (self.H, concat_dim))
        self.bo = np.zeros(self.H)

        # --- 3. Inisialisasi Bobot & Threshold Output Layer (seperti Layer 3 di MLP.pdf) ---
        self.W_out = np.random.uniform(-0.5, 0.5, (num_classes, self.H))
        self.th_out = np.zeros(num_classes)

        # Variabel penyimpan perubahan bobot sebelumnya untuk Momentum Updating (Materi 4 Slide 17)
        self._init_momentum_buffers()

    def _init_momentum_buffers(self):
        self.v_W_conv = np.zeros_like(self.W_conv)
        self.v_th_conv = np.zeros_like(self.th_conv)
        self.v_Wf = np.zeros_like(self.Wf); self.v_bf = np.zeros_like(self.bf)
        self.v_Wi = np.zeros_like(self.Wi); self.v_bi = np.zeros_like(self.bi)
        self.v_Wc = np.zeros_like(self.Wc); self.v_bc = np.zeros_like(self.bc)
        self.v_Wo = np.zeros_like(self.Wo); self.v_bo = np.zeros_like(self.bo)
        self.v_W_out = np.zeros_like(self.W_out)
        self.v_th_out = np.zeros_like(self.th_out)

    # --------------------------------------------------------------------------
    # FORWARD PASS (FEEDFORWARD)
    # --------------------------------------------------------------------------
    def forward(self, x_raw):
        """
        Menjalankan aliran maju (Feedforward) dari sinyal ECG mentah hingga prediksi output.
        Mengembalikan output y3 dan cache nilai antara untuk keperluan Backpropagation & Memo.
        """
        # Normalisasi Z-score sinyal input agar tidak saturasi di fungsi aktivasi
        x = (x_raw - np.mean(x_raw)) / (np.std(x_raw) + 1e-8)

        # === TAHAP 1: 1D CONVOLUTION (Ekstraksi Fitur Gelombang ECG) ===
        conv_len = (len(x) - self.kernel_size) // self.conv_stride + 1
        conv_pre = np.zeros((conv_len, self.num_filters))

        # Operasi konvolusi 1D manual (dot product kernel pada tiap jendela sinyal)
        for i in range(conv_len):
            start = i * self.conv_stride
            window = x[start:start + self.kernel_size]
            # v = sum(w * x) + th
            conv_pre[i] = self.W_conv @ window + self.th_conv

        conv_act = relu(conv_pre)  # Aktivasi ReLU

        # === TAHAP 2: 1D MAX POOLING (Downsampling ke Time Steps untuk LSTM) ===
        T = conv_len // self.pool_size
        pooled = np.zeros((T, self.num_filters))
        pool_argmax = np.zeros((T, self.num_filters), dtype=int)

        for t in range(T):
            start = t * self.pool_size
            end = start + self.pool_size
            seg = conv_act[start:end]  # shape: (pool_size, num_filters)
            idx_max = np.argmax(seg, axis=0)
            pool_argmax[t] = start + idx_max
            pooled[t] = seg[idx_max, np.arange(self.num_filters)]

        # === TAHAP 3: LSTM (Memori Temporal / Recurrent NN dengan delay z^-1) ===
        h_prev = np.zeros(self.H)
        c_prev = np.zeros(self.H)
        lstm_cache = []

        for t in range(T):
            xt = pooled[t]
            # Gabungkan hidden state masa lalu h_{t-1} dengan input sekarang x_t
            concat = np.concatenate([h_prev, xt])

            # 1. Forget Gate: menentukan informasi masa lalu mana yang dilupakan/diingat
            f_t = binary_sigmoid(self.Wf @ concat + self.bf, self.alpha)
            # 2. Input Gate: menentukan informasi baru mana yang disimpan
            i_t = binary_sigmoid(self.Wi @ concat + self.bi, self.alpha)
            # 3. Candidate Cell State: kandidat nilai memori baru (Bipolar Sigmoid / Tanh)
            c_tilde = bipolar_sigmoid(self.Wc @ concat + self.bc, self.alpha)
            # 4. Update Cell State (Memori Jangka Panjang)
            c_t = f_t * c_prev + i_t * c_tilde
            # 5. Output Gate: menentukan bagian memori yang dikeluarkan ke hidden state
            o_t = binary_sigmoid(self.Wo @ concat + self.bo, self.alpha)
            # 6. Update Hidden State (Memori Jangka Pendek)
            tanh_c = bipolar_sigmoid(c_t, self.alpha)
            h_t = o_t * tanh_c

            lstm_cache.append({
                "concat": concat, "c_prev": c_prev, "h_prev": h_prev,
                "f_t": f_t, "i_t": i_t, "c_tilde": c_tilde,
                "c_t": c_t, "o_t": o_t, "tanh_c": tanh_c, "h_t": h_t
            })
            h_prev, c_prev = h_t, c_t

        # === TAHAP 4: OUTPUT LAYER (Klasifikasi Akhir seperti Layer 3 MLP.pdf) ===
        h_last = h_prev
        v_out = self.W_out @ h_last + self.th_out
        y_out = binary_sigmoid(v_out, self.alpha)
        g_out = d_binary_sigmoid(y_out, self.alpha)

        cache = {
            "x_norm": x, "conv_pre": conv_pre, "conv_act": conv_act,
            "pooled": pooled, "pool_argmax": pool_argmax,
            "lstm_cache": lstm_cache, "h_last": h_last,
            "v_out": v_out, "y_out": y_out, "g_out": g_out
        }
        return y_out, cache

    # --------------------------------------------------------------------------
    # BACKWARD PASS (BACKPROPAGATION & BPTT) + UPDATE BOBOT
    # --------------------------------------------------------------------------
    def backward_and_update(self, d_target, cache, miu, momentum=0.0):
        """
        Menghitung Error MSE dan Delta Error mundur (Backpropagation) dari Output Layer
        -> LSTM (Backpropagation Through Time / BPTT) -> MaxPool -> 1D CNN.
        Menggunakan konvensi tanda positif sesuai PPT Pak Fauzan: w_baru = w_lama + miu * delta * x
        """
        y_out = cache["y_out"]
        g_out = cache["g_out"]
        h_last = cache["h_last"]

        # === 1. Hitung Error Sesaat (MSE sesuai Materi 4 Slide 9 & MLP.pdf) ===
        # E = 0.5 * sum((d - y)^2)
        er = d_target - y_out
        mse_sample = 0.5 * np.sum(er ** 2)

        # === 2. Delta Error Output Layer (delta = (d - y) * g(v)) ===
        delta_out = er * g_out
        dW_out = np.outer(delta_out, h_last)
        dth_out = delta_out

        # Gradien yang diteruskan mundur ke hidden state terakhir LSTM
        dh_next = self.W_out.T @ delta_out
        dc_next = np.zeros(self.H)

        # === 3. Backpropagation Through Time (BPTT) pada LSTM ===
        lstm_cache = cache["lstm_cache"]
        T = len(lstm_cache)

        dWf = np.zeros_like(self.Wf); dbf = np.zeros_like(self.bf)
        dWi = np.zeros_like(self.Wi); dbi = np.zeros_like(self.bi)
        dWc = np.zeros_like(self.Wc); dbc = np.zeros_like(self.bc)
        dWo = np.zeros_like(self.Wo); dbo = np.zeros_like(self.bo)

        d_pooled = np.zeros_like(cache["pooled"])

        # Loop mundur dari waktu t = T-1 sampai t = 0
        for t in reversed(range(T)):
            st_t = lstm_cache[t]
            concat = st_t["concat"]
            c_prev = st_t["c_prev"]
            f_t, i_t, c_tilde, o_t = st_t["f_t"], st_t["i_t"], st_t["c_tilde"], st_t["o_t"]
            tanh_c = st_t["tanh_c"]

            # Delta Output Gate
            do = dh_next * tanh_c
            delta_o = do * d_binary_sigmoid(o_t, self.alpha)

            # Delta Cell State (akumulasi dari h_t dan dari c_{t+1})
            dc_total = dc_next + dh_next * o_t * d_bipolar_sigmoid(tanh_c, self.alpha)

            # Delta Forget Gate, Input Gate, dan Candidate Cell
            delta_f = (dc_total * c_prev) * d_binary_sigmoid(f_t, self.alpha)
            delta_i = (dc_total * c_tilde) * d_binary_sigmoid(i_t, self.alpha)
            delta_c = (dc_total * i_t) * d_bipolar_sigmoid(c_tilde, self.alpha)

            # Akumulasi gradien bobot dan bias LSTM
            dWf += np.outer(delta_f, concat); dbf += delta_f
            dWi += np.outer(delta_i, concat); dbi += delta_i
            dWc += np.outer(delta_c, concat); dbc += delta_c
            dWo += np.outer(delta_o, concat); dbo += delta_o

            # Teruskan delta mundur ke concat = [h_{t-1}, x_t]
            d_concat = (self.Wf.T @ delta_f + self.Wi.T @ delta_i +
                        self.Wc.T @ delta_c + self.Wo.T @ delta_o)
            dh_next = d_concat[:self.H]
            d_pooled[t] = d_concat[self.H:]
            dc_next = dc_total * f_t

        # === 4. Backprop melalui Max Pooling 1D ===
        # Gradien hanya diteruskan ke indeks elemen maksimum saat forward
        d_conv_act = np.zeros_like(cache["conv_act"])
        pool_argmax = cache["pool_argmax"]
        for t in range(T):
            for f in range(self.num_filters):
                d_conv_act[pool_argmax[t, f], f] += d_pooled[t, f]

        # === 5. Backprop melalui ReLU & 1D Convolution ===
        d_conv_pre = d_conv_act * d_relu(cache["conv_pre"])
        dW_conv = np.zeros_like(self.W_conv)
        dth_conv = np.sum(d_conv_pre, axis=0)

        x_norm = cache["x_norm"]
        for i in range(len(d_conv_pre)):
            start = i * self.conv_stride
            window = x_norm[start:start + self.kernel_size]
            dW_conv += np.outer(d_conv_pre[i], window)

        # Clipping gradien agar training LSTM tetap stabil (mencegah exploding gradient)
        clip_val = 5.0
        grads = [dW_out, dth_out, dWf, dbf, dWi, dbi, dWc, dbc, dWo, dbo, dW_conv, dth_conv]
        grads = [np.clip(g, -clip_val, clip_val) for g in grads]
        dW_out, dth_out, dWf, dbf, dWi, dbi, dWc, dbc, dWo, dbo, dW_conv, dth_conv = grads

        # === 6. Update Bobot & Threshold dengan Momentum (Materi 4 Slide 17) ===
        # Delta_w(k+1) = miu * grad + momentum * Delta_w(k)
        # w(k+1) = w(k) + Delta_w(k+1)
        def apply_update(param, grad, vel):
            vel[:] = miu * grad + momentum * vel
            param += vel

        apply_update(self.W_out, dW_out, self.v_W_out)
        apply_update(self.th_out, dth_out, self.v_th_out)
        apply_update(self.Wf, dWf, self.v_Wf); apply_update(self.bf, dbf, self.v_bf)
        apply_update(self.Wi, dWi, self.v_Wi); apply_update(self.bi, dbi, self.v_bi)
        apply_update(self.Wc, dWc, self.v_Wc); apply_update(self.bc, dbc, self.v_bc)
        apply_update(self.Wo, dWo, self.v_Wo); apply_update(self.bo, dbo, self.v_bo)
        apply_update(self.W_conv, dW_conv, self.v_W_conv)
        apply_update(self.th_conv, dth_conv, self.v_th_conv)

        return mse_sample


# ==============================================================================
# BAGIAN 4: UTILITAS BACA CSV & ANALISIS MEMO DIAGNOSIS
# ==============================================================================
def load_csv_signals(uploaded_file, target_len=500):
    """
    Membaca file CSV dataset ECG.
    Mendukung format:
    - Banyak baris (tiap baris = 1 rekaman sinyal ECG, kolom = titik sampel waktu)
    - 1 kolom panjang (1 rekaman ECG utuh yang dipotong per segmen target_len)
    """
    df = pd.read_csv(uploaded_file, header=None)
    # Ambil hanya data numerik
    df_num = df.apply(pd.to_numeric, errors='coerce').dropna(how='all').dropna(axis=1, how='all')
    arr = df_num.values

    signals = []
    if arr.shape[1] == 1 or arr.shape[0] == 1:
        # Format 1D panjang -> potong menjadi segmen-segmen sepanjang target_len
        flat = arr.flatten()
        flat = flat[~np.isnan(flat)]
        n_seg = len(flat) // target_len
        for i in range(n_seg):
            signals.append(flat[i * target_len:(i + 1) * target_len])
        if n_seg == 0 and len(flat) > 20:
            # Interpolasi ke target_len jika lebih pendek
            x_old = np.linspace(0, 1, len(flat))
            x_new = np.linspace(0, 1, target_len)
            signals.append(np.interp(x_new, x_old, flat))
    else:
        # Format 2D (tiap baris = 1 sampel sinyal ECG)
        for row in arr:
            row_clean = row[~np.isnan(row)]
            if len(row_clean) == target_len:
                signals.append(row_clean)
            elif len(row_clean) > 20:
                x_old = np.linspace(0, 1, len(row_clean))
                x_new = np.linspace(0, 1, target_len)
                signals.append(np.interp(x_new, x_old, row_clean))
    return np.array(signals)

def build_diagnosis_memo(signal, model, fs=100):
    """
    Menghasilkan indeks-indeks pendukung diagnosis untuk panel Memo (sesuai ide kelompok):
    - Indeks segmen terdeteksi Takikardia / Bradikardia
    - Interval RR rata-rata
    - Estimasi Heart Rate (BPM)
    - Tingkat kepercayaan diri CNN-LSTM (%)
    - Tingkat temporal memori LSTM (Konsisten Tinggi / Stabil / Fluktuatif)
    """
    y_out, cache = model.forward(signal)
    pred_idx = int(np.argmax(y_out))  # 0 = Bradikardia, 1 = Takikardia
    pred_label = "TAKIKARDIA" if pred_idx == 1 else "BRADIKARDIA"

    # Tingkat kepercayaan diri (persentase)
    conf_pct = (y_out[pred_idx] / (np.sum(y_out) + 1e-8)) * 100.0

    # Deteksi R-Peak & RR interval
    peaks, rr_intervals, mean_rr, est_bpm = detect_r_peaks_manual(signal, fs=fs)

    # Identifikasi indeks sampel dengan aktivitas CNN tertinggi (segmen deteksi utama)
    conv_energy = np.mean(cache["conv_act"], axis=1)
    top_conv_idx = int(np.argmax(conv_energy))
    sample_idx_start = top_conv_idx * model.conv_stride
    sample_idx_end = min(len(signal) - 1, sample_idx_start + model.kernel_size * 5)

    # Analisis Temporal Memori LSTM dari Forget Gate & stabilitas Cell State
    f_gates = np.array([step["f_t"] for step in cache["lstm_cache"]])
    c_states = np.array([step["c_t"] for step in cache["lstm_cache"]])
    mean_forget = float(np.mean(f_gates))
    std_cell = float(np.mean(np.std(c_states, axis=0)))

    if mean_forget >= 0.65 and std_cell < 0.35:
        lstm_memory_status = "Konsisten Tinggi"
    elif mean_forget >= 0.45:
        lstm_memory_status = "Stabil"
    else:
        lstm_memory_status = "Fluktuatif / Berubah Cepat"

    return {
        "label": pred_label,
        "y_bradi": float(y_out[0]),
        "y_taki": float(y_out[1]),
        "confidence": float(conf_pct),
        "peaks": peaks,
        "mean_rr": mean_rr,
        "est_bpm": est_bpm,
        "idx_range": (sample_idx_start, sample_idx_end),
        "lstm_status": lstm_memory_status,
        "mean_forget": mean_forget,
        "conv_energy": conv_energy
    }


# ==============================================================================
# BAGIAN 5: ANTARMUKA PENGGUNA (UI / GUI STREAMLIT)
# ==============================================================================
st.title("🫀 Klasifikasi Aritmia ECG: Takikardia vs Bradikardia")
st.caption("Implementasi Hybrid 1D CNN - LSTM *From Scratch* (Python + NumPy) | Project ETS Dasar Sistem Cerdas")

# Inisialisasi Session State agar dataset dan model tidak hilang saat pindah tab
if "X_train" not in st.session_state:
    st.session_state.X_train = None
    st.session_state.y_train = None
    st.session_state.X_test = None
    st.session_state.y_test = None
if "model" not in st.session_state:
    st.session_state.model = None
if "mse_history" not in st.session_state:
    st.session_state.mse_history = []
    st.session_state.miu_history = []

# Sidebar untuk Pengaturan Parameter (mengadopsi gaya GUI di PPT Materi 4)
with st.sidebar:
    st.header("⚙️ Parameter Jaringan")
    fs = st.number_input("Frekuensi Sampling ECG (Hz)", min_value=50, max_value=500, value=100, step=10)
    seq_len = int(5 * fs)  # 5 detik per sampel sinyal

    st.subheader("Arsitektur CNN-LSTM")
    num_filters = st.slider("Jumlah Filter CNN", 2, 8, 4)
    kernel_size = st.slider("Ukuran Kernel CNN", 3, 15, 7, step=2)
    lstm_hidden = st.slider("Hidden Unit LSTM", 4, 16, 8)

    st.subheader("Parameter Training (Materi 2 & 4)")
    miu_0 = st.number_input("Learning Rate Awal (μ₀)", min_value=0.001, max_value=1.0, value=0.05, format="%.3f")
    use_adaptive_miu = st.checkbox("Aktifkan μ(k) Updating (Search-Then-Converge)", value=True)
    tau = st.number_input("Konstanta Tau (τ)", min_value=10.0, max_value=10000.0, value=100.0, step=10.0)
    alpha = st.number_input("Slope Factor Sigmoid (α)", min_value=0.1, max_value=5.0, value=1.0, step=0.1)
    momentum = st.slider("Momentum (α_mom)", 0.0, 0.9, 0.2, step=0.05)
    epsilon = st.number_input("Error Limit / Epsilon (ε)", min_value=0.0001, max_value=0.5, value=0.01, format="%.4f")
    max_epochs = st.slider("Maksimum Epoch", 10, 200, 40, step=5)

# Pembagian 3 Tab Utama: Input Dataset -> Training -> Testing & Memo
tab1, tab2, tab3 = st.tabs(["📂 1. Input Dataset", "🧠 2. Training Model", "🩺 3. Testing & Memo Diagnosis"])

# ------------------------------------------------------------------------------
# TAB 1: INPUT DATASET (UPLOAD CSV TERPISAH ATAU GENERATE DATA BESAR)
# ------------------------------------------------------------------------------
with tab1:
    st.subheader("Persiapan Database Takikardia & Bradikardia")
    sumber_data = st.radio(
        "Pilih Sumber Dataset:",
        ["Generate Dataset ECG Sintetis (Cepat & Siap Uji)", "Upload File CSV Terpisah (Takikardia & Bradikardia)"],
        horizontal=True
    )

    if sumber_data == "Generate Dataset ECG Sintetis (Cepat & Siap Uji)":
        col1, col2 = st.columns(2)
        with col1:
            n_per_class = st.slider("Jumlah Sampel per Kelas (disarankan ≥ 40 agar tidak overfitting)", 20, 150, 50, step=10)
        with col2:
            test_ratio = st.slider("Persentase Data Testing (%)", 10, 40, 20, step=5) / 100.0

        if st.button("🔄 Generate Dataset ECG", type="primary"):
            X_bradi = np.array([generate_ecg_signal(np.random.uniform(40, 58), duration=5.0, fs=fs) for _ in range(n_per_class)])
            X_taki = np.array([generate_ecg_signal(np.random.uniform(105, 145), duration=5.0, fs=fs) for _ in range(n_per_class)])

            # Desired Output (d) format one-hot seperti MLP.pdf:
            # Bradikardia = [1, 0], Takikardia = [0, 1]
            y_bradi = np.tile([1.0, 0.0], (n_per_class, 1))
            y_taki = np.tile([0.0, 1.0], (n_per_class, 1))

            X_all = np.vstack([X_bradi, X_taki])
            y_all = np.vstack([y_bradi, y_taki])

            # Acak urutan data (shuffle) dan bagi menjadi Training & Testing
            idx = np.random.permutation(len(X_all))
            X_all, y_all = X_all[idx], y_all[idx]
            split = int(len(X_all) * (1 - test_ratio))

            st.session_state.X_train, st.session_state.y_train = X_all[:split], y_all[:split]
            st.session_state.X_test, st.session_state.y_test = X_all[split:], y_all[split:]
            st.success(f"Dataset berhasil dibuat! Training: {len(st.session_state.X_train)} sampel | Testing: {len(st.session_state.X_test)} sampel.")

    else:
        st.info("Unggah file CSV terpisah untuk kelas Bradikardia dan Takikardia (tiap baris = 1 rekaman sinyal ECG, atau 1 kolom panjang).")
        c1, c2 = st.columns(2)
        with c1:
            file_bradi = st.file_uploader("Upload Database Bradikardia (.csv)", type=["csv"])
        with c2:
            file_taki = st.file_uploader("Upload Database Takikardia (.csv)", type=["csv"])

        test_ratio_csv = st.slider("Persentase Split Testing (%)", 10, 40, 20, step=5) / 100.0

        if file_bradi is not None and file_taki is not None:
            if st.button("📥 Muat & Proses Dataset CSV", type="primary"):
                X_bradi = load_csv_signals(file_bradi, target_len=seq_len)
                X_taki = load_csv_signals(file_taki, target_len=seq_len)

                y_bradi = np.tile([1.0, 0.0], (len(X_bradi), 1))
                y_taki = np.tile([0.0, 1.0], (len(X_taki), 1))

                X_all = np.vstack([X_bradi, X_taki])
                y_all = np.vstack([y_bradi, y_taki])

                idx = np.random.permutation(len(X_all))
                X_all, y_all = X_all[idx], y_all[idx]
                split = max(1, int(len(X_all) * (1 - test_ratio_csv)))

                st.session_state.X_train, st.session_state.y_train = X_all[:split], y_all[:split]
                st.session_state.X_test, st.session_state.y_test = X_all[split:], y_all[split:]
                st.success(f"CSV berhasil dimuat! Bradikardia: {len(X_bradi)} | Takikardia: {len(X_taki)} | Total Train: {len(st.session_state.X_train)}")

    # Preview sampel sinyal jika dataset sudah siap
    if st.session_state.X_train is not None:
        st.markdown("---")
        st.write("**Pratinjau Sampel Sinyal ECG (Bradikardia vs Takikardia):**")
        idx_b = np.where(st.session_state.y_train[:, 0] == 1.0)[0]
        idx_t = np.where(st.session_state.y_train[:, 1] == 1.0)[0]

        fig, axes = plt.subplots(1, 2, figsize=(12, 3))
        t_axis = np.arange(seq_len) / fs
        if len(idx_b) > 0:
            axes[0].plot(t_axis, st.session_state.X_train[idx_b[0]], color="#1f77b4")
            axes[0].set_title("Contoh Sinyal Bradikardia (RR Renggang, < 60 BPM)")
            axes[0].set_xlabel("Waktu (detik)"); axes[0].set_ylabel("Amplitudo (mV)"); axes[0].grid(True, alpha=0.3)
        if len(idx_t) > 0:
            axes[1].plot(t_axis, st.session_state.X_train[idx_t[0]], color="#d62728")
            axes[1].set_title("Contoh Sinyal Takikardia (RR Rapat, > 100 BPM)")
            axes[1].set_xlabel("Waktu (detik)"); axes[1].grid(True, alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig)

# ------------------------------------------------------------------------------
# TAB 2: TRAINING MODEL (BACKPROPAGATION + GRAFIK MSE & MU(K))
# ------------------------------------------------------------------------------
with tab2:
    st.subheader("Proses Learning / Training CNN-LSTM")
    if st.session_state.X_train is None:
        st.warning("Silakan buat atau upload dataset terlebih dahulu di Tab 1.")
    else:
        st.write(f"Data Training siap: **{len(st.session_state.X_train)} sampel** | Data Testing: **{len(st.session_state.X_test)} sampel**.")

        if st.button("🚀 Mulai Training (Start)", type="primary"):
            model = CNNLSTMFromScratch(
                seq_len=seq_len, num_filters=num_filters, kernel_size=kernel_size,
                conv_stride=2, pool_size=10, lstm_hidden=lstm_hidden,
                num_classes=2, alpha=alpha
            )

            mse_history = []
            miu_history = []
            progress_bar = st.progress(0)
            status_text = st.empty()

            X_tr, y_tr = st.session_state.X_train, st.session_state.y_train
            n_tr = len(X_tr)

            for epoch in range(1, max_epochs + 1):
                # Hitung adaptive learning rate mu(k) (Materi 2 Slide 32 & Materi 4 Slide 20)
                miu_k = miu_0 / (1.0 + epoch / tau) if use_adaptive_miu else miu_0
                miu_history.append(miu_k)

                # Acak urutan pola tiap epoch
                perm = np.random.permutation(n_tr)
                mse_total = 0.0

                for q in perm:
                    _, cache = model.forward(X_tr[q])
                    mse_q = model.backward_and_update(y_tr[q], cache, miu=miu_k, momentum=momentum)
                    mse_total += mse_q

                # Rata-rata MSE per epoch
                mse_avg = mse_total / n_tr
                mse_history.append(mse_avg)

                progress_bar.progress(epoch / max_epochs)
                status_text.text(f"Epoch {epoch}/{max_epochs} | MSE: {mse_avg:.6f} | μ(k): {miu_k:.5f}")

                # Cek konvergensi (MSE < epsilon, sesuai SLP & MLP.pdf)
                if mse_avg < epsilon:
                    status_text.text(f"Konvergen pada Epoch {epoch}! MSE ({mse_avg:.6f}) < ε ({epsilon})")
                    progress_bar.progress(1.0)
                    break

            st.session_state.model = model
            st.session_state.mse_history = mse_history
            st.session_state.miu_history = miu_history
            st.success("Training selesai! Bobot optimum telah tersimpan. Silakan lanjut ke Tab 3 untuk Testing.")

        # Tampilkan Grafik Error (MSE) dan Grafik miu(k) seperti GUI PPT Materi 4 Slide 23
        if len(st.session_state.mse_history) > 0:
            col_g1, col_g2 = st.columns(2)
            with col_g1:
                fig_mse, ax1 = plt.subplots(figsize=(6, 3.5))
                ax1.plot(range(1, len(st.session_state.mse_history) + 1), st.session_state.mse_history, color="red", linewidth=2)
                ax1.set_title("Grafik Error (MSE vs Epoch)")
                ax1.set_xlabel("Epoch (k)"); ax1.set_ylabel("MSE")
                ax1.grid(True, linestyle="--", alpha=0.5)
                st.pyplot(fig_mse)
            with col_g2:
                fig_miu, ax2 = plt.subplots(figsize=(6, 3.5))
                ax2.plot(range(1, len(st.session_state.miu_history) + 1), st.session_state.miu_history, color="blue", linewidth=2)
                ax2.set_title("Grafik Adaptive Learning Rate μ(k)")
                ax2.set_xlabel("Epoch (k)"); ax2.set_ylabel("μ(k)")
                ax2.grid(True, linestyle="--", alpha=0.5)
                st.pyplot(fig_miu)

# ------------------------------------------------------------------------------
# TAB 3: TESTING & MEMO DIAGNOSIS
# ------------------------------------------------------------------------------
with tab3:
    st.subheader("Evaluasi Model & Memo Diagnosis Pasien")
    if st.session_state.model is None:
        st.warning("Model belum dilatih. Silakan jalankan Training di Tab 2 terlebih dahulu.")
    else:
        model = st.session_state.model

        # 1. Evaluasi Akurasi Keseluruhan pada Testing Set
        if st.session_state.X_test is not None and len(st.session_state.X_test) > 0:
            correct = 0
            for x_te, y_te in zip(st.session_state.X_test, st.session_state.y_test):
                y_pred, _ = model.forward(x_te)
                if np.argmax(y_pred) == np.argmax(y_te):
                    correct += 1
            acc = (correct / len(st.session_state.X_test)) * 100.0
            st.metric("🎯 Akurasi Keseluruhan pada Testing Set", f"{acc:.2f}% ({correct}/{len(st.session_state.X_test)} benar)")

        st.markdown("---")
        st.write("**Uji Sinyal ECG Individual:**")
        mode_uji = st.radio("Pilih Data Uji:", ["Pilih dari Testing Set", "Upload Sinyal ECG Baru (.csv)", "Simulasi Sinyal Cepat (Custom BPM)"], horizontal=True)

        test_signal = None
        true_label_str = "Tidak diketahui (Data Baru)"

        if mode_uji == "Pilih dari Testing Set" and st.session_state.X_test is not None:
            idx_pilih = st.selectbox("Pilih Indeks Sampel Testing:", range(len(st.session_state.X_test)))
            test_signal = st.session_state.X_test[idx_pilih]
            true_label_str = "TAKIKARDIA" if np.argmax(st.session_state.y_test[idx_pilih]) == 1 else "BRADIKARDIA"
        elif mode_uji == "Upload Sinyal ECG Baru (.csv)":
            up_test = st.file_uploader("Upload 1 file CSV sinyal ECG pasien", type=["csv"], key="test_csv")
            if up_test is not None:
                sigs = load_csv_signals(up_test, target_len=seq_len)
                if len(sigs) > 0:
                    test_signal = sigs[0]
        else:
            custom_bpm = st.slider("Atur Heart Rate Simulasi (BPM):", 35, 160, 120)
            test_signal = generate_ecg_signal(custom_bpm, duration=5.0, fs=fs)
            true_label_str = "TAKIKARDIA" if custom_bpm > 100 else ("BRADIKARDIA" if custom_bpm < 60 else "NORMAL (Batas)")

        if test_signal is not None:
            memo = build_diagnosis_memo(test_signal, model, fs=fs)

            # Plot Sinyal ECG + R-Peaks + Area Fokus CNN
            fig_t, ax_t = plt.subplots(figsize=(11, 3.2))
            t_axis = np.arange(len(test_signal)) / fs
            ax_t.plot(t_axis, test_signal, label="Sinyal ECG", color="#2c3e50")
            if len(memo["peaks"]) > 0:
                ax_t.scatter(memo["peaks"] / fs, test_signal[memo["peaks"]], color="red", zorder=5, label="Puncak R (R-Peak)")
            ax_t.axvspan(memo["idx_range"][0] / fs, memo["idx_range"][1] / fs, color="orange", alpha=0.25, label="Fokus Aktivasi CNN")
            ax_t.set_title(f"Analisis Sinyal ECG Uji | Prediksi: {memo['label']}")
            ax_t.set_xlabel("Waktu (detik)"); ax_t.set_ylabel("Amplitudo (mV)")
            ax_t.legend(loc="upper right"); ax_t.grid(True, alpha=0.3)
            st.pyplot(fig_t)

            # Panel Memo Diagnosis (sesuai rincian pesan Olip di grup)
            st.subheader("📋 Memo Hasil Diagnosis")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Hasil Klasifikasi", memo["label"])
            m2.metric("Estimasi Heart Rate", f"{memo['est_bpm']:.1f} BPM")
            m3.metric("Interval RR Rata-rata", f"{memo['mean_rr']:.3f} dtk")
            m4.metric("Kepercayaan Diri CNN-LSTM", f"{memo['confidence']:.2f}%")

            memo_text = (
                f"========================================================\n"
                f"             MEMO PENDUKUNG DIAGNOSIS ARITMIA           \n"
                f"========================================================\n"
                f"• Label Sebenarnya (Ground Truth) : {true_label_str}\n"
                f"• Hasil Prediksi Sistem           : {memo['label']}\n"
                f"• Output Neuron [Y_Bradi, Y_Taki] : [{memo['y_bradi']:.4f}, {memo['y_taki']:.4f}]\n"
                f"• Indeks Sampel Deteksi Utama     : Indeks {memo['idx_range'][0]} s.d. {memo['idx_range'][1]} "
                f"(detik {memo['idx_range'][0]/fs:.2f} - {memo['idx_range'][1]/fs:.2f})\n"
                f"• Jumlah Puncak R Terdeteksi      : {len(memo['peaks'])} puncak\n"
                f"• Interval RR Rata-rata           : {memo['mean_rr']:.3f} detik ({memo['mean_rr']*1000:.1f} ms)\n"
                f"• Estimasi Heart Rate             : {memo['est_bpm']:.1f} BPM\n"
                f"• Tingkat Kepercayaan Diri CNN    : {memo['confidence']:.2f}%\n"
                f"• Tingkat Temporal Memori LSTM    : {memo['lstm_status']} (Rata-rata Forget Gate: {memo['mean_forget']:.2f})\n"
                f"========================================================"
            )
            st.code(memo_text, language="text")
