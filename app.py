import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ==============================================================================
# KONFIGURASI HALAMAN & STYLING MINIMALIS 
# ==============================================================================
st.set_page_config(
    page_title="ECG Arrhythmia Classifier | 1D CNN-LSTM",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    /* Font & warna dasar */
    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        color: #1E293B;
    }

    /* Ruang atas halaman agar lebih proporsional */
    .block-container {
        padding-top: 2.2rem;
        padding-bottom: 3rem;
        max-width: 1180px;
    }

    /* Header utama */
    .main-title {
        font-size: 2.0rem;
        font-weight: 700;
        color: #0F172A;
        letter-spacing: -0.025em;
        margin-bottom: 0.25rem;
        line-height: 1.2;
    }
    .main-subtitle {
        font-size: 0.95rem;
        color: #64748B;
        margin-bottom: 1.8rem;
        font-weight: 400;
    }

    /* Styling Sidebar */
    section[data-testid="stSidebar"] {
        background-color: #F8FAFC;
        border-right: 1px solid #E2E8F0;
    }
    .sidebar-section-title {
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #64748B;
        margin-top: 1.2rem;
        margin-bottom: 0.5rem;
    }

    /* Styling Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 2rem;
        border-bottom: 1px solid #E2E8F0;
    }
    .stTabs [data-baseweb="tab"] {
        height: 46px;
        padding-left: 0;
        padding-right: 0;
        font-size: 0.95rem;
        font-weight: 500;
        color: #64748B;
        background-color: transparent;
    }
    .stTabs [aria-selected="true"] {
        color: #0F172A !important;
        font-weight: 600 !important;
        border-bottom-color: #0F172A !important;
    }

    /* Tombol Primary yang elegan (Deep Slate) */
    .stButton > button[kind="primary"] {
        background-color: #0F172A;
        color: #FFFFFF;
        border: none;
        border-radius: 6px;
        padding: 0.55rem 1.4rem;
        font-weight: 500;
        letter-spacing: 0.01em;
        transition: all 0.15s ease;
    }
    .stButton > button[kind="primary"]:hover {
        background-color: #334155;
        color: #FFFFFF;
    }

    /* Kartu Metrik */
    div[data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 1rem 1.15rem;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
    }
    div[data-testid="stMetricLabel"] {
        font-size: 0.8rem;
        color: #64748B;
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.55rem;
        color: #0F172A;
        font-weight: 700;
    }

    /* Kotak Memo Diagnosis */
    .memo-card {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-left: 4px solid #0F172A;
        border-radius: 8px;
        padding: 1.4rem 1.6rem;
        margin-top: 1rem;
    }
    .memo-header {
        font-size: 0.82rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #475569;
        margin-bottom: 1rem;
        border-bottom: 1px solid #E2E8F0;
        padding-bottom: 0.5rem;
    }
    .memo-table {
        width: 100%;
        border-collapse: collapse;
        font-size: 0.92rem;
    }
    .memo-table td {
        padding: 0.45rem 0;
        border-bottom: 1px solid #F1F5F9;
    }
    .memo-table tr:last-child td {
        border-bottom: none;
    }
    .memo-key {
        color: #64748B;
        width: 42%;
        font-weight: 500;
    }
    .memo-val {
        color: #0F172A;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

# Pengaturan tema Matplotlib agar serasi dengan UI minimalis
plt.rcParams.update({
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": 10.5,
    "axes.titleweight": "semibold",
    "axes.titlecolor": "#0F172A",
    "axes.labelsize": 9,
    "axes.labelcolor": "#475569",
    "xtick.color": "#64748B",
    "ytick.color": "#64748B",
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "grid.color": "#E2E8F0",
    "grid.linestyle": "--",
    "grid.linewidth": 0.6,
})


# ==============================================================================
# BAGIAN 1: FUNGSI AKTIVASI & TURUNANNYA 
# ==============================================================================
def binary_sigmoid(v, alpha=1.0):
    """
    Binary Sigmoid Function (Materi 2 Slide 12 & SLP):
    y = 1 / (1 + exp(-alpha * v))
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
    """
    n_samples = int(duration * fs)
    t = np.linspace(0, duration, n_samples)
    signal = np.zeros(n_samples)

    # Interval RR dalam detik = 60 / BPM
    rr_interval = 60.0 / bpm
    r_pos = np.random.uniform(0.15, min(0.5, rr_interval * 0.8))

    while r_pos < duration - 0.1:
        # Gelombang P, Q, R, S, T
        signal += 0.15 * np.exp(-((t - (r_pos - 0.14)) ** 2) / (2 * 0.025 ** 2))
        signal -= 0.15 * np.exp(-((t - (r_pos - 0.03)) ** 2) / (2 * 0.010 ** 2))
        signal += 1.20 * np.exp(-((t - r_pos) ** 2) / (2 * 0.012 ** 2))
        signal -= 0.25 * np.exp(-((t - (r_pos + 0.03)) ** 2) / (2 * 0.012 ** 2))
        signal += 0.30 * np.exp(-((t - (r_pos + 0.20)) ** 2) / (2 * 0.045 ** 2))

        # Variabilitas alami (HRV) pada interval RR berikutnya
        jitter = np.random.normal(0, 0.02 * rr_interval)
        r_pos += max(0.25, rr_interval + jitter)

    signal += np.random.normal(0, noise_level, n_samples)
    return signal

def detect_r_peaks_manual(signal, fs=100):
    """
    Mendeteksi indeks puncak R (R-Peak) secara manual tanpa library scipy.
    Menghitung rata-rata interval RR dan estimasi Heart Rate (BPM).
    """
    sig_norm = (signal - np.mean(signal)) / (np.std(signal) + 1e-8)
    threshold = 1.5
    min_dist = int(0.25 * fs)

    peaks = []
    for i in range(1, len(sig_norm) - 1):
        if sig_norm[i] > threshold and sig_norm[i] > sig_norm[i - 1] and sig_norm[i] >= sig_norm[i + 1]:
            if len(peaks) == 0 or (i - peaks[-1]) >= min_dist:
                peaks.append(i)
            elif sig_norm[i] > sig_norm[peaks[-1]]:
                peaks[-1] = i

    peaks = np.array(peaks, dtype=int)
    if len(peaks) >= 2:
        rr_intervals = np.diff(peaks) / float(fs)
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

        # 1. Inisialisasi Bobot & Bias 1D CNN (nilai random kecil, Materi 4 Slide 16)
        self.W_conv = np.random.uniform(-0.3, 0.3, (num_filters, kernel_size))
        self.th_conv = np.zeros(num_filters)

        # 2. Inisialisasi Bobot & Bias LSTM
        concat_dim = self.H + self.num_filters
        scale = 0.5 / np.sqrt(concat_dim)

        self.Wf = np.random.uniform(-scale, scale, (self.H, concat_dim))
        self.bf = np.ones(self.H) * 0.5

        self.Wi = np.random.uniform(-scale, scale, (self.H, concat_dim))
        self.bi = np.zeros(self.H)

        self.Wc = np.random.uniform(-scale, scale, (self.H, concat_dim))
        self.bc = np.zeros(self.H)

        self.Wo = np.random.uniform(-scale, scale, (self.H, concat_dim))
        self.bo = np.zeros(self.H)

        # 3. Inisialisasi Bobot & Threshold Output Layer (seperti Layer 3 di MLP.pdf)
        self.W_out = np.random.uniform(-0.5, 0.5, (num_classes, self.H))
        self.th_out = np.zeros(num_classes)

        # Buffer untuk Momentum Updating (Materi 4 Slide 17)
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
        # Normalisasi Z-score sinyal input
        x = (x_raw - np.mean(x_raw)) / (np.std(x_raw) + 1e-8)

        # TAHAP 1: 1D CONVOLUTION (Ekstraksi Fitur Gelombang ECG)
        conv_len = (len(x) - self.kernel_size) // self.conv_stride + 1
        conv_pre = np.zeros((conv_len, self.num_filters))

        for i in range(conv_len):
            start = i * self.conv_stride
            window = x[start:start + self.kernel_size]
            conv_pre[i] = self.W_conv @ window + self.th_conv

        conv_act = relu(conv_pre)

        # TAHAP 2: 1D MAX POOLING (Downsampling ke Time Steps)
        T = conv_len // self.pool_size
        pooled = np.zeros((T, self.num_filters))
        pool_argmax = np.zeros((T, self.num_filters), dtype=int)

        for t in range(T):
            start = t * self.pool_size
            end = start + self.pool_size
            seg = conv_act[start:end]
            idx_max = np.argmax(seg, axis=0)
            pool_argmax[t] = start + idx_max
            pooled[t] = seg[idx_max, np.arange(self.num_filters)]

        # TAHAP 3: LSTM (Memori Temporal / Recurrent NN dengan delay z^-1)
        h_prev = np.zeros(self.H)
        c_prev = np.zeros(self.H)
        lstm_cache = []

        for t in range(T):
            xt = pooled[t]
            concat = np.concatenate([h_prev, xt])

            f_t = binary_sigmoid(self.Wf @ concat + self.bf, self.alpha)
            i_t = binary_sigmoid(self.Wi @ concat + self.bi, self.alpha)
            c_tilde = bipolar_sigmoid(self.Wc @ concat + self.bc, self.alpha)
            c_t = f_t * c_prev + i_t * c_tilde
            o_t = binary_sigmoid(self.Wo @ concat + self.bo, self.alpha)
            tanh_c = bipolar_sigmoid(c_t, self.alpha)
            h_t = o_t * tanh_c

            lstm_cache.append({
                "concat": concat, "c_prev": c_prev, "h_prev": h_prev,
                "f_t": f_t, "i_t": i_t, "c_tilde": c_tilde,
                "c_t": c_t, "o_t": o_t, "tanh_c": tanh_c, "h_t": h_t
            })
            h_prev, c_prev = h_t, c_t

        # TAHAP 4: OUTPUT LAYER (Klasifikasi Akhir seperti Layer 3 MLP.pdf)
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
        y_out = cache["y_out"]
        g_out = cache["g_out"]
        h_last = cache["h_last"]

        # 1. Hitung Error Sesaat: E = 0.5 * sum((d - y)^2)
        er = d_target - y_out
        mse_sample = 0.5 * np.sum(er ** 2)

        # 2. Delta Error Output Layer: delta = (d - y) * g(v)
        delta_out = er * g_out
        dW_out = np.outer(delta_out, h_last)
        dth_out = delta_out

        dh_next = self.W_out.T @ delta_out
        dc_next = np.zeros(self.H)

        # 3. Backpropagation Through Time (BPTT) pada LSTM
        lstm_cache = cache["lstm_cache"]
        T = len(lstm_cache)

        dWf = np.zeros_like(self.Wf); dbf = np.zeros_like(self.bf)
        dWi = np.zeros_like(self.Wi); dbi = np.zeros_like(self.bi)
        dWc = np.zeros_like(self.Wc); dbc = np.zeros_like(self.bc)
        dWo = np.zeros_like(self.Wo); dbo = np.zeros_like(self.bo)
        d_pooled = np.zeros_like(cache["pooled"])

        for t in reversed(range(T)):
            st_t = lstm_cache[t]
            concat = st_t["concat"]
            c_prev = st_t["c_prev"]
            f_t, i_t, c_tilde, o_t = st_t["f_t"], st_t["i_t"], st_t["c_tilde"], st_t["o_t"]
            tanh_c = st_t["tanh_c"]

            do = dh_next * tanh_c
            delta_o = do * d_binary_sigmoid(o_t, self.alpha)

            dc_total = dc_next + dh_next * o_t * d_bipolar_sigmoid(tanh_c, self.alpha)
            delta_f = (dc_total * c_prev) * d_binary_sigmoid(f_t, self.alpha)
            delta_i = (dc_total * c_tilde) * d_binary_sigmoid(i_t, self.alpha)
            delta_c = (dc_total * i_t) * d_bipolar_sigmoid(c_tilde, self.alpha)

            dWf += np.outer(delta_f, concat); dbf += delta_f
            dWi += np.outer(delta_i, concat); dbi += delta_i
            dWc += np.outer(delta_c, concat); dbc += delta_c
            dWo += np.outer(delta_o, concat); dbo += delta_o

            d_concat = (self.Wf.T @ delta_f + self.Wi.T @ delta_i +
                        self.Wc.T @ delta_c + self.Wo.T @ delta_o)
            dh_next = d_concat[:self.H]
            d_pooled[t] = d_concat[self.H:]
            dc_next = dc_total * f_t

        # 4. Backprop melalui Max Pooling 1D
        d_conv_act = np.zeros_like(cache["conv_act"])
        pool_argmax = cache["pool_argmax"]
        for t in range(T):
            for f in range(self.num_filters):
                d_conv_act[pool_argmax[t, f], f] += d_pooled[t, f]

        # 5. Backprop melalui ReLU & 1D Convolution
        d_conv_pre = d_conv_act * d_relu(cache["conv_pre"])
        dW_conv = np.zeros_like(self.W_conv)
        dth_conv = np.sum(d_conv_pre, axis=0)

        x_norm = cache["x_norm"]
        for i in range(len(d_conv_pre)):
            start = i * self.conv_stride
            window = x_norm[start:start + self.kernel_size]
            dW_conv += np.outer(d_conv_pre[i], window)

        # Clipping gradien untuk stabilitas numerik
        clip_val = 5.0
        grads = [dW_out, dth_out, dWf, dbf, dWi, dbi, dWc, dbc, dWo, dbo, dW_conv, dth_conv]
        grads = [np.clip(g, -clip_val, clip_val) for g in grads]
        dW_out, dth_out, dWf, dbf, dWi, dbi, dWc, dbc, dWo, dbo, dW_conv, dth_conv = grads

        # 6. Update Bobot & Threshold dengan Momentum (Materi 4 Slide 17)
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
# BAGIAN 4: UTILITAS BACA FILE (CSV / TXT) & ANALISIS MEMO DIAGNOSIS
# ==============================================================================
def load_signal_file(uploaded_file, target_len=500):
    """
    Membaca file dataset ECG (.csv atau .txt) dengan deteksi pemisah otomatis
    (koma, tab, atau spasi).
    """
    try:
        df = pd.read_csv(uploaded_file, header=None, sep=None, engine="python")
    except Exception:
        uploaded_file.seek(0)
        df = pd.read_csv(uploaded_file, header=None, delim_whitespace=True)

    df_num = df.apply(pd.to_numeric, errors="coerce").dropna(how="all").dropna(axis=1, how="all")
    arr = df_num.values

    signals = []
    if arr.shape[1] == 1 or arr.shape[0] == 1:
        flat = arr.flatten()
        flat = flat[~np.isnan(flat)]
        n_seg = len(flat) // target_len
        for i in range(n_seg):
            signals.append(flat[i * target_len:(i + 1) * target_len])
        if n_seg == 0 and len(flat) > 20:
            x_old = np.linspace(0, 1, len(flat))
            x_new = np.linspace(0, 1, target_len)
            signals.append(np.interp(x_new, x_old, flat))
    else:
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
    Menghasilkan indeks pendukung diagnosis untuk panel Memo.
    """
    y_out, cache = model.forward(signal)
    pred_idx = int(np.argmax(y_out))
    pred_label = "Takikardia" if pred_idx == 1 else "Bradikardia"

    conf_pct = (y_out[pred_idx] / (np.sum(y_out) + 1e-8)) * 100.0
    peaks, rr_intervals, mean_rr, est_bpm = detect_r_peaks_manual(signal, fs=fs)

    conv_energy = np.mean(cache["conv_act"], axis=1)
    top_conv_idx = int(np.argmax(conv_energy))
    sample_idx_start = top_conv_idx * model.conv_stride
    sample_idx_end = min(len(signal) - 1, sample_idx_start + model.kernel_size * 5)

    f_gates = np.array([step["f_t"] for step in cache["lstm_cache"]])
    c_states = np.array([step["c_t"] for step in cache["lstm_cache"]])
    mean_forget = float(np.mean(f_gates))
    std_cell = float(np.mean(np.std(c_states, axis=0)))

    if mean_forget >= 0.65 and std_cell < 0.35:
        lstm_memory_status = "Konsisten Tinggi"
    elif mean_forget >= 0.45:
        lstm_memory_status = "Stabil"
    else:
        lstm_memory_status = "Fluktuatif"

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
# BAGIAN 5: ANTARMUKA PENGGUNA MINIMALIS (STREAMLIT UI)
# ==============================================================================
st.markdown('<div class="main-title">Klasifikasi Aritmia ECG: Takikardia & Bradikardia</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="main-subtitle">Implementasi Hybrid 1D CNN-LSTM From Scratch (Python & NumPy) &mdash; Project ETS Dasar Sistem Cerdas</div>',
    unsafe_allow_html=True
)

# Inisialisasi Session State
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

# Sidebar Pengaturan Parameter
with st.sidebar:
    st.markdown("### Parameter Jaringan")
    fs = st.number_input("Frekuensi Sampling ECG (Hz)", min_value=50, max_value=500, value=100, step=10)
    seq_len = int(5 * fs)

    st.markdown('<div class="sidebar-section-title">Arsitektur CNN-LSTM</div>', unsafe_allow_html=True)
    num_filters = st.slider("Jumlah Filter CNN", 2, 8, 4)
    kernel_size = st.slider("Ukuran Kernel CNN", 3, 15, 7, step=2)
    lstm_hidden = st.slider("Hidden Unit LSTM", 4, 16, 8)

    st.markdown('<div class="sidebar-section-title">Parameter Training</div>', unsafe_allow_html=True)
    miu_0 = st.number_input("Learning Rate Awal (μ₀)", min_value=0.001, max_value=1.0, value=0.05, format="%.3f")
    use_adaptive_miu = st.checkbox("Adaptive μ(k) (Search-Then-Converge)", value=True)
    tau = st.number_input("Konstanta Tau (τ)", min_value=10.0, max_value=10000.0, value=100.0, step=10.0)
    alpha = st.number_input("Slope Factor Sigmoid (α)", min_value=0.1, max_value=5.0, value=1.0, step=0.1)
    momentum = st.slider("Momentum (α_mom)", 0.0, 0.9, 0.2, step=0.05)
    epsilon = st.number_input("Error Limit / Epsilon (ε)", min_value=0.0001, max_value=0.5, value=0.01, format="%.4f")
    max_epochs = st.slider("Maksimum Epoch", 10, 200, 40, step=5)

# Tiga Tab Utama
tab1, tab2, tab3 = st.tabs(["01  Input Dataset", "02  Training Model", "03  Testing & Memo Diagnosis"])

# ------------------------------------------------------------------------------
# TAB 1: INPUT DATASET
# ------------------------------------------------------------------------------
with tab1:
    st.markdown("#### Persiapan Database Sinyal ECG")
    sumber_data = st.radio(
        "Sumber Dataset",
        ["Generate Dataset Sintetis", "Upload File Terpisah (.csv / .txt)"],
        horizontal=True
    )

    if sumber_data == "Generate Dataset Sintetis":
        col1, col2 = st.columns(2)
        with col1:
            n_per_class = st.slider("Jumlah Sampel per Kelas (disarankan ≥ 40)", 20, 150, 50, step=10)
        with col2:
            test_ratio = st.slider("Persentase Data Testing (%)", 10, 40, 20, step=5) / 100.0

        if st.button("Generate Dataset ECG", type="primary"):
            X_bradi = np.array([generate_ecg_signal(np.random.uniform(40, 58), duration=5.0, fs=fs) for _ in range(n_per_class)])
            X_taki = np.array([generate_ecg_signal(np.random.uniform(105, 145), duration=5.0, fs=fs) for _ in range(n_per_class)])

            # Desired Output: Bradikardia = [1, 0], Takikardia = [0, 1]
            y_bradi = np.tile([1.0, 0.0], (n_per_class, 1))
            y_taki = np.tile([0.0, 1.0], (n_per_class, 1))

            X_all = np.vstack([X_bradi, X_taki])
            y_all = np.vstack([y_bradi, y_taki])

            idx = np.random.permutation(len(X_all))
            X_all, y_all = X_all[idx], y_all[idx]
            split = int(len(X_all) * (1 - test_ratio))

            st.session_state.X_train, st.session_state.y_train = X_all[:split], y_all[:split]
            st.session_state.X_test, st.session_state.y_test = X_all[split:], y_all[split:]
            st.success(f"Dataset siap digunakan. Training: {len(st.session_state.X_train)} sampel | Testing: {len(st.session_state.X_test)} sampel.")

    else:
        st.caption("Unggah file dataset secara terpisah untuk kelas Bradikardia dan Takikardia (format .csv atau .txt).")
        c1, c2 = st.columns(2)
        with c1:
            file_bradi = st.file_uploader("Database Bradikardia (.csv / .txt)", type=["csv", "txt"])
        with c2:
            file_taki = st.file_uploader("Database Takikardia (.csv / .txt)", type=["csv", "txt"])

        test_ratio_csv = st.slider("Persentase Split Testing (%)", 10, 40, 20, step=5) / 100.0

        if file_bradi is not None and file_taki is not None:
            if st.button("Muat & Proses Dataset", type="primary"):
                X_bradi = load_signal_file(file_bradi, target_len=seq_len)
                X_taki = load_signal_file(file_taki, target_len=seq_len)

                y_bradi = np.tile([1.0, 0.0], (len(X_bradi), 1))
                y_taki = np.tile([0.0, 1.0], (len(X_taki), 1))

                X_all = np.vstack([X_bradi, X_taki])
                y_all = np.vstack([y_bradi, y_taki])

                idx = np.random.permutation(len(X_all))
                X_all, y_all = X_all[idx], y_all[idx]
                split = max(1, int(len(X_all) * (1 - test_ratio_csv)))

                st.session_state.X_train, st.session_state.y_train = X_all[:split], y_all[:split]
                st.session_state.X_test, st.session_state.y_test = X_all[split:], y_all[split:]
                st.success(f"Dataset dimuat. Bradikardia: {len(X_bradi)} | Takikardia: {len(X_taki)} | Training: {len(st.session_state.X_train)} sampel.")

    if st.session_state.X_train is not None:
        st.divider()
        st.markdown("**Pratinjau Sinyal ECG (Training Set)**")
        idx_b = np.where(st.session_state.y_train[:, 0] == 1.0)[0]
        idx_t = np.where(st.session_state.y_train[:, 1] == 1.0)[0]

        fig, axes = plt.subplots(1, 2, figsize=(12, 3.0))
        t_axis = np.arange(seq_len) / fs
        if len(idx_b) > 0:
            axes[0].plot(t_axis, st.session_state.X_train[idx_b[0]], color="#0F4C81", linewidth=1.2)
            axes[0].set_title("Sampel Bradikardia (RR Renggang, < 60 BPM)")
            axes[0].set_xlabel("Waktu (detik)"); axes[0].set_ylabel("Amplitudo (mV)"); axes[0].grid(True)
        if len(idx_t) > 0:
            axes[1].plot(t_axis, st.session_state.X_train[idx_t[0]], color="#991B1B", linewidth=1.2)
            axes[1].set_title("Sampel Takikardia (RR Rapat, > 100 BPM)")
            axes[1].set_xlabel("Waktu (detik)"); axes[1].grid(True)
        plt.tight_layout()
        st.pyplot(fig)

# ------------------------------------------------------------------------------
# TAB 2: TRAINING MODEL
# ------------------------------------------------------------------------------
with tab2:
    st.markdown("#### Proses Training Jaringan (Backpropagation & BPTT)")
    if st.session_state.X_train is None:
        st.info("Silakan siapkan dataset terlebih dahulu pada tab 01 Input Dataset.")
    else:
        st.caption(f"Data aktif: {len(st.session_state.X_train)} sampel Training | {len(st.session_state.X_test)} sampel Testing.")

        if st.button("Mulai Training", type="primary"):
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
                miu_k = miu_0 / (1.0 + epoch / tau) if use_adaptive_miu else miu_0
                miu_history.append(miu_k)

                perm = np.random.permutation(n_tr)
                mse_total = 0.0

                for q in perm:
                    _, cache = model.forward(X_tr[q])
                    mse_q = model.backward_and_update(y_tr[q], cache, miu=miu_k, momentum=momentum)
                    mse_total += mse_q

                mse_avg = mse_total / n_tr
                mse_history.append(mse_avg)

                progress_bar.progress(epoch / max_epochs)
                status_text.caption(f"Epoch {epoch} / {max_epochs}  |  MSE: {mse_avg:.6f}  |  μ(k): {miu_k:.5f}")

                if mse_avg < epsilon:
                    status_text.caption(f"Konvergen pada Epoch {epoch} — MSE ({mse_avg:.6f}) < ε ({epsilon})")
                    progress_bar.progress(1.0)
                    break

            st.session_state.model = model
            st.session_state.mse_history = mse_history
            st.session_state.miu_history = miu_history
            st.success("Training selesai. Bobot optimum tersimpan dan siap diuji pada tab 03 Testing & Memo Diagnosis.")

        if len(st.session_state.mse_history) > 0:
            st.divider()
            col_g1, col_g2 = st.columns(2)
            with col_g1:
                fig_mse, ax1 = plt.subplots(figsize=(6, 3.3))
                ax1.plot(range(1, len(st.session_state.mse_history) + 1), st.session_state.mse_history, color="#0F172A", linewidth=1.8)
                ax1.set_title("Kurva Konvergensi Error (MSE vs Epoch)")
                ax1.set_xlabel("Epoch (k)"); ax1.set_ylabel("Mean Square Error")
                ax1.grid(True)
                plt.tight_layout()
                st.pyplot(fig_mse)
            with col_g2:
                fig_miu, ax2 = plt.subplots(figsize=(6, 3.3))
                ax2.plot(range(1, len(st.session_state.miu_history) + 1), st.session_state.miu_history, color="#0F4C81", linewidth=1.8)
                ax2.set_title("Adaptive Learning Rate μ(k)")
                ax2.set_xlabel("Epoch (k)"); ax2.set_ylabel("μ(k)")
                ax2.grid(True)
                plt.tight_layout()
                st.pyplot(fig_miu)

# ------------------------------------------------------------------------------
# TAB 3: TESTING & MEMO DIAGNOSIS
# ------------------------------------------------------------------------------
with tab3:
    st.markdown("#### Evaluasi Model & Memo Diagnosis")
    if st.session_state.model is None:
        st.info("Model belum dilatih. Jalankan proses training pada tab 02 Training Model terlebih dahulu.")
    else:
        model = st.session_state.model

        if st.session_state.X_test is not None and len(st.session_state.X_test) > 0:
            correct = 0
            for x_te, y_te in zip(st.session_state.X_test, st.session_state.y_test):
                y_pred, _ = model.forward(x_te)
                if np.argmax(y_pred) == np.argmax(y_te):
                    correct += 1
            acc = (correct / len(st.session_state.X_test)) * 100.0
            c_acc, _ = st.columns([1, 2])
            c_acc.metric("Akurasi Testing Set", f"{acc:.1f}%", f"{correct} dari {len(st.session_state.X_test)} sampel benar", delta_color="off")

        st.divider()
        mode_uji = st.radio(
            "Pilih Sinyal Uji",
            ["Testing Set", "Upload File Baru (.csv / .txt)", "Simulasi Custom BPM"],
            horizontal=True
        )

        test_signal = None
        true_label_str = "Tidak diketahui (Data Baru)"

        if mode_uji == "Testing Set" and st.session_state.X_test is not None:
            idx_pilih = st.selectbox("Indeks Sampel Testing", range(len(st.session_state.X_test)))
            test_signal = st.session_state.X_test[idx_pilih]
            true_label_str = "Takikardia" if np.argmax(st.session_state.y_test[idx_pilih]) == 1 else "Bradikardia"
        elif mode_uji == "Upload File Baru (.csv / .txt)":
            up_test = st.file_uploader("Upload 1 file sinyal ECG pasien", type=["csv", "txt"], key="test_file")
            if up_test is not None:
                sigs = load_signal_file(up_test, target_len=seq_len)
                if len(sigs) > 0:
                    test_signal = sigs[0]
        else:
            custom_bpm = st.slider("Heart Rate Simulasi (BPM)", 35, 160, 120)
            test_signal = generate_ecg_signal(custom_bpm, duration=5.0, fs=fs)
            true_label_str = "Takikardia" if custom_bpm > 100 else ("Bradikardia" if custom_bpm < 60 else "Normal (Batas)")

        if test_signal is not None:
            memo = build_diagnosis_memo(test_signal, model, fs=fs)

            # Plot Sinyal ECG Uji
            fig_t, ax_t = plt.subplots(figsize=(11, 3.1))
            t_axis = np.arange(len(test_signal)) / fs
            ax_t.plot(t_axis, test_signal, label="Sinyal ECG", color="#1E293B", linewidth=1.2)
            if len(memo["peaks"]) > 0:
                ax_t.scatter(memo["peaks"] / fs, test_signal[memo["peaks"]], color="#B91C1C", s=26, zorder=5, label="R-Peak")
            ax_t.axvspan(memo["idx_range"][0] / fs, memo["idx_range"][1] / fs, color="#CBD5E1", alpha=0.45, label="Fokus Aktivasi CNN")
            ax_t.set_title(f"Analisis Sinyal ECG  |  Prediksi: {memo['label']}")
            ax_t.set_xlabel("Waktu (detik)"); ax_t.set_ylabel("Amplitudo (mV)")
            ax_t.legend(loc="upper right", frameon=False, fontsize=8.5)
            ax_t.grid(True)
            plt.tight_layout()
            st.pyplot(fig_t)

            # 4 Kartu Metrik Ringkas
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Klasifikasi", memo["label"])
            m2.metric("Estimasi Heart Rate", f"{memo['est_bpm']:.1f} BPM")
            m3.metric("Interval RR Rata-rata", f"{memo['mean_rr']:.3f} dtk")
            m4.metric("Kepercayaan CNN-LSTM", f"{memo['confidence']:.1f}%")

            # Panel Memo Diagnosis (HTML Table Minimalis)
            st.markdown(f"""
            <div class="memo-card">
                <div class="memo-header">Memo Indeks Pendukung Diagnosis</div>
                <table class="memo-table">
                    <tr><td class="memo-key">Ground Truth (Label Sebenarnya)</td><td class="memo-val">{true_label_str}</td></tr>
                    <tr><td class="memo-key">Hasil Prediksi Sistem</td><td class="memo-val">{memo['label']}</td></tr>
                    <tr><td class="memo-key">Output Neuron [Y_Bradi, Y_Taki]</td><td class="memo-val">[{memo['y_bradi']:.4f}, {memo['y_taki']:.4f}]</td></tr>
                    <tr><td class="memo-key">Indeks Segmen Deteksi Utama</td><td class="memo-val">Indeks {memo['idx_range'][0]} &ndash; {memo['idx_range'][1]} (detik {memo['idx_range'][0]/fs:.2f} &ndash; {memo['idx_range'][1]/fs:.2f})</td></tr>
                    <tr><td class="memo-key">Jumlah Puncak R Terdeteksi</td><td class="memo-val">{len(memo['peaks'])} puncak</td></tr>
                    <tr><td class="memo-key">Interval RR Rata-rata</td><td class="memo-val">{memo['mean_rr']:.3f} detik ({memo['mean_rr']*1000:.1f} ms)</td></tr>
                    <tr><td class="memo-key">Estimasi Heart Rate</td><td class="memo-val">{memo['est_bpm']:.1f} BPM</td></tr>
                    <tr><td class="memo-key">Tingkat Kepercayaan Diri CNN</td><td class="memo-val">{memo['confidence']:.2f}%</td></tr>
                    <tr><td class="memo-key">Tingkat Temporal Memori LSTM</td><td class="memo-val">{memo['lstm_status']} (Rata-rata Forget Gate: {memo['mean_forget']:.2f})</td></tr>
                </table>
            </div>
            """, unsafe_allow_html=True)
