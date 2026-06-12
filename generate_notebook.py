import json
import os

# Define the cells for the Jupyter Notebook
cells = []

# Cell 1: Title & Group info
cells.append({
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "# TUGAS BESAR DASAR KECERDASAN BUATAN (DKA)\n",
        "## SISTEM PREDIKSI PEMBATALAN RESERVASI HOTEL MENGGUNAKAN LOGIKA FUZZY MAMDANI DAN SUGENO FROM SCRATCH\n",
        "\n",
        "---\n",
        "\n",
        "**NAMA ANGGOTA:**\n",
        "1. **Nadiah**\n",
        "\n",
        "**KELAS: IF-48-02**"
    ]
})

# Cell 2: Markdown - Langkah 1
cells.append({
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "### Langkah 1: Import Library & Persiapan Awal\n",
        "Mengimpor pustaka (library) dasar Python yang diperlukan untuk pemrosesan data, manipulasi matriks, visualisasi grafik (termasuk `seaborn` untuk Heatmap korelasi), dan metrik evaluasi (`sklearn` untuk MAE, Akurasi, serta Confusion Matrix)."
    ]
})

# Cell 3: Code - Imports
cells.append({
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "import pandas as pd\n",
        "import numpy as np\n",
        "import matplotlib.pyplot as plt\n",
        "import seaborn as sns\n",
        "from sklearn.model_selection import train_test_split\n",
        "from sklearn.metrics import mean_absolute_error, confusion_matrix, ConfusionMatrixDisplay, accuracy_score"
    ]
})

# Cell 4: Markdown - Langkah 2
cells.append({
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "### Langkah 2: Exploratory Data Analysis (EDA) & Data Preprocessing\n",
        "Membaca berkas dataset riil hotel bookings dari `hotel_bookings.csv`, kemudian melakukan tahap **Preprocessing** (pembersihan data hilang, data duplikat) dan analisis **Korelasi (Heatmap)** antar parameter fitur."
    ]
})

# Cell 5: Markdown - 2.1 Preprocessing
cells.append({
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "#### 2.1. Pra-pemrosesan Data (Preprocessing)\n",
        "Sebelum memodelkan logika fuzzy, kita membersihkan dataset dari data kosong (*missing values*) dan baris duplikat agar model yang dievaluasi didasarkan pada data yang bersih."
    ]
})

# Cell 6: Code - Preprocessing
cells.append({
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "# Memuat dataset\n",
        "df = pd.read_csv('hotel_bookings.csv')\n",
        "print(f\"Dataset asli memiliki {df.shape[0]} baris dan {df.shape[1]} kolom.\")\n",
        "\n",
        "# Pilih 5 variabel input dan 1 target biner\n",
        "selected_columns = [\n",
        "    'lead_time', \n",
        "    'adr', \n",
        "    'total_of_special_requests', \n",
        "    'required_car_parking_spaces', \n",
        "    'previous_cancellations',\n",
        "    'is_canceled'\n",
        "]\n",
        "df_selected = df[selected_columns].copy()\n",
        "\n",
        "print(\"=== MENGECEK DATA KOSONG (MISSING VALUES) ===\")\n",
        "print(df_selected.isnull().sum())\n",
        "\n",
        "# Bersihkan nilai NaN\n",
        "df_selected.dropna(inplace=True)\n",
        "print(f\"Data setelah pembersihan NaN: {df_selected.shape[0]} baris.\")\n",
        "\n",
        "print(\"\\n=== MENGECEK DATA DUPLIKAT ===\")\n",
        "print(\"Jumlah data duplikat:\", df_selected.duplicated().sum())\n",
        "\n",
        "# Lakukan Stratified Downsampling sebanyak 10.000 baris\n",
        "df_0 = df_selected[df_selected['is_canceled'] == 0].sample(5000, random_state=42)\n",
        "df_1 = df_selected[df_selected['is_canceled'] == 1].sample(5000, random_state=42)\n",
        "df_sampled = pd.concat([df_0, df_1]).sample(frac=1, random_state=42).reset_index(drop=True)\n",
        "\n",
        "print(f\"\\nData setelah stratified sampling: {df_sampled.shape[0]} baris.\")\n",
        "print(df_sampled['is_canceled'].value_counts())\n",
        "\n",
        "# Tampilkan sebagian data\n",
        "print(\"\\nTabel Data Sampel (5 baris pertama):\")\n",
        "display(df_sampled.head())"
    ]
})

# Cell 7: Markdown - 2.2 Train-Test Split
cells.append({
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "#### 2.2. Pembagian Data (Train-Test Split)\n",
        "Membagi dataset menjadi **80% Data Latih (Train Set)** untuk analisis statistik (EDA) & pembentukan aturan fuzzy, dan **20% Data Uji (Test Set)** untuk mengevaluasi performa prediksi model fuzzy di bagian akhir."
    ]
})

# Cell 8: Code - Train-Test Split
cells.append({
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "# Melakukan split dataset (80% train, 20% test)\n",
        "train_data, test_data = train_test_split(df_sampled, test_size=0.2, random_state=42)\n",
        "train_data = train_data.reset_index(drop=True)\n",
        "test_data = test_data.reset_index(drop=True)\n",
        "print(\"Dimensi Dataset Utama :\", df_sampled.shape)\n",
        "print(\"Dimensi Data Latih (Train Set) :\", train_data.shape)\n",
        "print(\"Dimensi Data Uji (Test Set)  :\", test_data.shape)"
    ]
})

# Cell 9: Markdown - 2.3 Matriks Korelasi & Heatmap
cells.append({
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "#### 2.3. Matriks Korelasi & Heatmap\n",
        "Matriks korelasi digunakan untuk mengukur kekuatan hubungan linear antar variabel numerik. Nilainya berkisar antara -1 hingga 1. Visualisasi korelasi dilakukan menggunakan **Heatmap** dari library `seaborn`."
    ]
})

# Cell 10: Code - Matriks Korelasi & Heatmap
cells.append({
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "# Menghitung matriks korelasi pada Train Set\n",
        "corr_matrix = train_data.corr()\n",
        "print(\"=== MATRIKS KORELASI (TRAIN SET) ===\")\n",
        "print(corr_matrix)\n",
        "\n",
        "# Visualisasi Matriks Korelasi (Heatmap)\n",
        "plt.figure(figsize=(8, 6))\n",
        "sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=\".2f\", vmin=-1, vmax=1)\n",
        "plt.title('Correlation Matrix Heatmap')\n",
        "plt.show()"
    ]
})

# Cell 11: Markdown - 2.4 Visualisasi Distribusi Fitur
cells.append({
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "#### 2.4. Visualisasi Distribusi Fitur (Histogram)\n",
        "Visualisasi distribusi frekuensi dari 5 fitur input pada data latih (Train Set) menggunakan histogram."
    ]
})

# Cell 12: Code - Visualisasi Distribusi Fitur
cells.append({
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "# Histogram persebaran fitur pada train set\n",
        "features = ['lead_time', 'adr', 'total_of_special_requests', 'required_car_parking_spaces', 'previous_cancellations']\n",
        "fig, axes = plt.subplots(3, 2, figsize=(12, 10))\n",
        "axes = axes.flatten()\n",
        "for i, col in enumerate(features):\n",
        "    axes[i].hist(train_data[col], bins=20, color='#3182CE', edgecolor='black', alpha=0.7)\n",
        "    axes[i].set_title(f'Distribusi {col} (Train Set)')\n",
        "    axes[i].set_xlabel(col)\n",
        "    axes[i].set_ylabel('Frekuensi')\n",
        "    axes[i].grid(axis='y', linestyle='--', alpha=0.5)\n",
        "axes[-1].axis('off')\n",
        "plt.tight_layout()\n",
        "plt.show()"
    ]
})

# Cell 13: Markdown - Langkah 3
cells.append({
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "### Langkah 3: Fuzzifikasi (Fuzzification)\n",
        "Mengubah nilai masukan tegas (crisp input) menjadi nilai linguistik fuzzy menggunakan fungsi keanggotaan matematis piecewise yang telah ditentukan untuk masing-masing variabel."
    ]
})

# Cell 14: Markdown - 3.1 Lead Time
cells.append({
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "#### 3.1. Variabel Input: Lead Time (Hari)\n",
        "- Kategori: **Rendah** (<= 30 hari), **Sedang** (15 s.d. 120 hari), **Tinggi** (>= 90 hari)."
    ]
})

# Cell 15: Code - Lead Time definition & plot
cells.append({
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "def fuzzy_lead_time(x):\n",
        "    # Rendah\n",
        "    if x <= 0:\n",
        "        low = 1.0\n",
        "    elif 0 < x < 30:\n",
        "        low = (30.0 - x) / 30.0\n",
        "    else:\n",
        "        low = 0.0\n",
        "        \n",
        "    # Sedang\n",
        "    if x <= 15 or x >= 120:\n",
        "        med = 0.0\n",
        "    elif 15 < x < 60:\n",
        "        med = (x - 15.0) / 45.0\n",
        "    else:\n",
        "        med = (120.0 - x) / 60.0\n",
        "        \n",
        "    # Tinggi\n",
        "    if x <= 90:\n",
        "        high = 0.0\n",
        "    elif 90 < x < 180:\n",
        "        high = (x - 90.0) / 90.0\n",
        "    else:\n",
        "        high = 1.0\n",
        "        \n",
        "    return {'Rendah': low, 'Sedang': med, 'Tinggi': high}\n",
        "\n",
        "# Visualisasi Kurva Keanggotaan Lead Time\n",
        "x_lt = np.linspace(0, 250, 500)\n",
        "y_lt_l = [fuzzy_lead_time(x)['Rendah'] for x in x_lt]\n",
        "y_lt_m = [fuzzy_lead_time(x)['Sedang'] for x in x_lt]\n",
        "y_lt_h = [fuzzy_lead_time(x)['Tinggi'] for x in x_lt]\n",
        "\n",
        "plt.figure(figsize=(6, 4))\n",
        "plt.plot(x_lt, y_lt_l, label='Rendah', color='#E53E3E', linewidth=2)\n",
        "plt.plot(x_lt, y_lt_m, label='Sedang', color='#DD6B20', linewidth=2)\n",
        "plt.plot(x_lt, y_lt_h, label='Tinggi', color='#3182CE', linewidth=2)\n",
        "plt.title('Kurva Keanggotaan Lead Time')\n",
        "plt.xlabel('Lead Time (Hari)')\n",
        "plt.ylabel('Derajat Keanggotaan')\n",
        "plt.legend()\n",
        "plt.grid(True, linestyle='--', alpha=0.5)\n",
        "plt.show()\n",
        "\n",
        "# Contoh Fuzzifikasi\n",
        "print(\"Hasil fuzzifikasi Lead Time 50 hari:\", fuzzy_lead_time(50))"
    ]
})

# Cell 16: Markdown - 3.2 ADR
cells.append({
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "#### 3.2. Variabel Input: Average Daily Rate (ADR) (EUR)\n",
        "- Kategori: **Rendah** (<= 75 EUR), **Sedang** (50 s.d. 200 EUR), **Tinggi** (>= 150 EUR)."
    ]
})

# Cell 17: Code - ADR definition & plot
cells.append({
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "def fuzzy_adr(x):\n",
        "    # Rendah\n",
        "    if x <= 0:\n",
        "        low = 1.0\n",
        "    elif 0 < x < 75:\n",
        "        low = (75.0 - x) / 75.0\n",
        "    else:\n",
        "        low = 0.0\n",
        "        \n",
        "    # Sedang\n",
        "    if x <= 50 or x >= 200:\n",
        "        med = 0.0\n",
        "    elif 50 < x < 120:\n",
        "        med = (x - 50.0) / 70.0\n",
        "    else:\n",
        "        med = (200.0 - x) / 80.0\n",
        "        \n",
        "    # Tinggi\n",
        "    if x <= 150:\n",
        "        high = 0.0\n",
        "    elif 150 < x < 250:\n",
        "        high = (x - 150.0) / 100.0\n",
        "    else:\n",
        "        high = 1.0\n",
        "        \n",
        "    return {'Rendah': low, 'Sedang': med, 'Tinggi': high}\n",
        "\n",
        "# Visualisasi Kurva Keanggotaan ADR\n",
        "x_adr = np.linspace(0, 300, 500)\n",
        "y_adr_l = [fuzzy_adr(x)['Rendah'] for x in x_adr]\n",
        "y_adr_m = [fuzzy_adr(x)['Sedang'] for x in x_adr]\n",
        "y_adr_h = [fuzzy_adr(x)['Tinggi'] for x in x_adr]\n",
        "\n",
        "plt.figure(figsize=(6, 4))\n",
        "plt.plot(x_adr, y_adr_l, label='Rendah', color='#E53E3E', linewidth=2)\n",
        "plt.plot(x_adr, y_adr_m, label='Sedang', color='#DD6B20', linewidth=2)\n",
        "plt.plot(x_adr, y_adr_h, label='Tinggi', color='#3182CE', linewidth=2)\n",
        "plt.title('Kurva Keanggotaan ADR')\n",
        "plt.xlabel('Average Daily Rate (ADR) (EUR)')\n",
        "plt.ylabel('Derajat Keanggotaan')\n",
        "plt.legend()\n",
        "plt.grid(True, linestyle='--', alpha=0.5)\n",
        "plt.show()\n",
        "\n",
        "# Contoh Fuzzifikasi\n",
        "print(\"Hasil fuzzifikasi ADR 100 EUR:\", fuzzy_adr(100))"
    ]
})

# Cell 18: Markdown - 3.3 Special Requests
cells.append({
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "#### 3.3. Variabel Input: Total of Special Requests\n",
        "- Kategori: **Rendah** (<= 2 permintaan), **Sedang** (1 s.d. 3 permintaan), **Tinggi** (>= 2 permintaan)."
    ]
})

# Cell 19: Code - Special Requests definition & plot
cells.append({
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "def fuzzy_special_requests(x):\n",
        "    # Rendah\n",
        "    if x <= 0:\n",
        "        low = 1.0\n",
        "    elif 0 < x < 2:\n",
        "        low = (2.0 - x) / 2.0\n",
        "    else:\n",
        "        low = 0.0\n",
        "        \n",
        "    # Sedang\n",
        "    if x <= 1 or x >= 3:\n",
        "        med = 0.0\n",
        "    elif 1 < x < 2:\n",
        "        med = x - 1.0\n",
        "    else:\n",
        "        med = 3.0 - x\n",
        "        \n",
        "    # Tinggi\n",
        "    if x <= 2:\n",
        "        high = 0.0\n",
        "    elif 2 < x < 3:\n",
        "        high = x - 2.0\n",
        "    else:\n",
        "        high = 1.0\n",
        "        \n",
        "    return {'Rendah': low, 'Sedang': med, 'Tinggi': high}\n",
        "\n",
        "# Visualisasi Kurva Keanggotaan Special Requests\n",
        "x_sr = np.linspace(0, 5, 500)\n",
        "y_sr_l = [fuzzy_special_requests(x)['Rendah'] for x in x_sr]\n",
        "y_sr_m = [fuzzy_special_requests(x)['Sedang'] for x in x_sr]\n",
        "y_sr_h = [fuzzy_special_requests(x)['Tinggi'] for x in x_sr]\n",
        "\n",
        "plt.figure(figsize=(6, 4))\n",
        "plt.plot(x_sr, y_sr_l, label='Rendah', color='#E53E3E', linewidth=2)\n",
        "plt.plot(x_sr, y_sr_m, label='Sedang', color='#DD6B20', linewidth=2)\n",
        "plt.plot(x_sr, y_sr_h, label='Tinggi', color='#3182CE', linewidth=2)\n",
        "plt.title('Kurva Keanggotaan Total of Special Requests')\n",
        "plt.xlabel('Jumlah Permintaan Spesial')\n",
        "plt.ylabel('Derajat Keanggotaan')\n",
        "plt.legend()\n",
        "plt.grid(True, linestyle='--', alpha=0.5)\n",
        "plt.show()\n",
        "\n",
        "# Contoh Fuzzifikasi\n",
        "print(\"Hasil fuzzifikasi Special Requests 1:\", fuzzy_special_requests(1))"
    ]
})

# Cell 20: Markdown - 3.4 Parking Spaces
cells.append({
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "#### 3.4. Variabel Input: Required Car Parking Spaces\n",
        "- Kategori: **Rendah** (<= 0), **Tinggi** (>= 1)."
    ]
})

# Cell 21: Code - Parking Spaces definition & plot
cells.append({
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "def fuzzy_parking_spaces(x):\n",
        "    if x <= 0:\n",
        "        low = 1.0\n",
        "        high = 0.0\n",
        "    elif 0 < x < 1:\n",
        "        low = 1.0 - x\n",
        "        high = x\n",
        "    else:\n",
        "        low = 0.0\n",
        "        high = 1.0\n",
        "    return {'Rendah': low, 'Tinggi': high}\n",
        "\n",
        "# Visualisasi Kurva Keanggotaan Parking Spaces\n",
        "x_ps = np.linspace(0, 4, 500)\n",
        "y_ps_l = [fuzzy_parking_spaces(x)['Rendah'] for x in x_ps]\n",
        "y_ps_h = [fuzzy_parking_spaces(x)['Tinggi'] for x in x_ps]\n",
        "\n",
        "plt.figure(figsize=(6, 4))\n",
        "plt.plot(x_ps, y_ps_l, label='Rendah', color='#E53E3E', linewidth=2)\n",
        "plt.plot(x_ps, y_ps_h, label='Tinggi', color='#3182CE', linewidth=2)\n",
        "plt.title('Kurva Keanggotaan Required Car Parking Spaces')\n",
        "plt.xlabel('Jumlah Tempat Parkir Mobil')\n",
        "plt.ylabel('Derajat Keanggotaan')\n",
        "plt.legend()\n",
        "plt.grid(True, linestyle='--', alpha=0.5)\n",
        "plt.show()\n",
        "\n",
        "# Contoh Fuzzifikasi\n",
        "print(\"Hasil fuzzifikasi Parking Spaces 1:\", fuzzy_parking_spaces(1))"
    ]
})

# Cell 22: Markdown - 3.5 Previous Cancellations
cells.append({
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "#### 3.5. Variabel Input: Previous Cancellations\n",
        "- Kategori: **Rendah** (<= 0), **Tinggi** (>= 1)."
    ]
})

# Cell 23: Code - Previous Cancellations definition & plot
cells.append({
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "def fuzzy_previous_cancellations(x):\n",
        "    # Rendah\n",
        "    if x <= 0:\n",
        "        low = 1.0\n",
        "    elif 0 < x < 1:\n",
        "        low = 1.0 - x\n",
        "    else:\n",
        "        low = 0.0\n",
        "        \n",
        "    # Tinggi\n",
        "    if x <= 1:\n",
        "        high = 0.0\n",
        "    elif 1 < x < 2:\n",
        "        high = x - 1.0\n",
        "    else:\n",
        "        high = 1.0\n",
        "        \n",
        "    return {'Rendah': low, 'Tinggi': high}\n",
        "\n",
        "# Visualisasi Kurva Keanggotaan Previous Cancellations\n",
        "x_pc = np.linspace(0, 5, 500)\n",
        "y_pc_l = [fuzzy_previous_cancellations(x)['Rendah'] for x in x_pc]\n",
        "y_pc_h = [fuzzy_previous_cancellations(x)['Tinggi'] for x in x_pc]\n",
        "\n",
        "plt.figure(figsize=(6, 4))\n",
        "plt.plot(x_pc, y_pc_l, label='Rendah', color='#E53E3E', linewidth=2)\n",
        "plt.plot(x_pc, y_pc_h, label='Tinggi', color='#3182CE', linewidth=2)\n",
        "plt.title('Kurva Keanggotaan Previous Cancellations')\n",
        "plt.xlabel('Jumlah Pembatalan Sebelumnya')\n",
        "plt.ylabel('Derajat Keanggotaan')\n",
        "plt.legend()\n",
        "plt.grid(True, linestyle='--', alpha=0.5)\n",
        "plt.show()\n",
        "\n",
        "# Contoh Fuzzifikasi\n",
        "print(\"Hasil fuzzifikasi Previous Cancellations 2:\", fuzzy_previous_cancellations(2))"
    ]
})

# Cell 24: Markdown - 3.6 Output Cancellation Probability
cells.append({
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "#### 3.6. Variabel Output: Cancellation Probability (Mamdani)\n",
        "- Kategori Keanggotaan: **Rendah** (0.0 s.d. 0.4), **Sedang** (0.2 s.d. 0.8), **Tinggi** (0.6 s.d. 1.0)."
    ]
})

# Cell 25: Code - Output Cancellation Probability definition & plot
cells.append({
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "def mamdani_out_low(z):\n",
        "    if z <= 0.0:\n",
        "        return 1.0\n",
        "    elif 0.0 < z < 0.4:\n",
        "        return (0.4 - z) / 0.4\n",
        "    else:\n",
        "        return 0.0\n",
        "\n",
        "def mamdani_out_med(z):\n",
        "    if z <= 0.2 or z >= 0.8:\n",
        "        return 0.0\n",
        "    elif 0.2 < z < 0.5:\n",
        "        return (z - 0.2) / 0.3\n",
        "    else:\n",
        "        return (0.8 - z) / 0.3\n",
        "\n",
        "def mamdani_out_high(z):\n",
        "    if z <= 0.6:\n",
        "        return 0.0\n",
        "    elif 0.6 < z < 1.0:\n",
        "        return (z - 0.6) / 0.4\n",
        "    else:\n",
        "        return 1.0\n",
        "\n",
        "# Visualisasi Kurva Keanggotaan Output\n",
        "z_vals = np.linspace(0, 1, 500)\n",
        "y_out_l = [mamdani_out_low(z) for z in z_vals]\n",
        "y_out_m = [mamdani_out_med(z) for z in z_vals]\n",
        "y_out_h = [mamdani_out_high(z) for z in z_vals]\n",
        "\n",
        "plt.figure(figsize=(6, 4))\n",
        "plt.plot(z_vals, y_out_l, label='Rendah', color='#E53E3E', linewidth=2)\n",
        "plt.plot(z_vals, y_out_m, label='Sedang', color='#DD6B20', linewidth=2)\n",
        "plt.plot(z_vals, y_out_h, label='Tinggi', color='#3182CE', linewidth=2)\n",
        "plt.title('Kurva Keanggotaan Output (Mamdani)')\n",
        "plt.xlabel('Cancellation Probability')\n",
        "plt.ylabel('Derajat Keanggotaan')\n",
        "plt.legend()\n",
        "plt.grid(True, linestyle='--', alpha=0.5)\n",
        "plt.show()"
    ]
})

# Cell 26: Markdown - Langkah 4
cells.append({
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "### Langkah 4: Evaluasi Aturan Fuzzy (Inference Engine)\n",
        "Mendefinisikan 25 aturan basis logika fuzzy. Setiap aturan menggunakan operator AND (min) untuk menghitung kekuatan pembakaran (firing strength/alpha) yang memetakan masukan linguistik ke konsekuen Mamdani (Rendah, Sedang, Tinggi) dan Sugeno (konstanta real 0.10, 0.50, 0.90)."
    ]
})

# Cell 27: Code - Rule Evaluation code
cells.append({
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "def evaluate_rules(lt, adr, sr, ps, pc):\n",
        "    f_lt = fuzzy_lead_time(lt)\n",
        "    f_adr = fuzzy_adr(adr)\n",
        "    f_sr = fuzzy_special_requests(sr)\n",
        "    f_ps = fuzzy_parking_spaces(ps)\n",
        "    f_pc = fuzzy_previous_cancellations(pc)\n",
        "    \n",
        "    alphas = {}\n",
        "    \n",
        "    # R1: IF Lead Time Tinggi AND ADR Tinggi AND Previous Cancellations Tinggi -> Risiko Tinggi\n",
        "    alphas['R1'] = min(f_lt['Tinggi'], f_adr['Tinggi'], f_pc['Tinggi'])\n",
        "    # R2: IF Lead Time Rendah AND Required Parking >= 1 -> Risiko Rendah\n",
        "    alphas['R2'] = min(f_lt['Rendah'], f_ps['Tinggi'])\n",
        "    # R3: IF Previous Cancellations Tinggi AND Special Requests Rendah -> Risiko Tinggi\n",
        "    alphas['R3'] = min(f_pc['Tinggi'], f_sr['Rendah'])\n",
        "    # R4: IF Lead Time Sedang AND Special Requests Tinggi -> Risiko Rendah\n",
        "    alphas['R4'] = min(f_lt['Sedang'], f_sr['Tinggi'])\n",
        "    # R5: IF Lead Time Tinggi AND ADR Rendah AND Special Requests Rendah -> Risiko Sedang\n",
        "    alphas['R5'] = min(f_lt['Tinggi'], f_adr['Rendah'], f_sr['Rendah'])\n",
        "    # R6: IF Lead Time Rendah AND ADR Sedang AND Previous Cancellations Rendah -> Risiko Rendah\n",
        "    alphas['R6'] = min(f_lt['Rendah'], f_adr['Sedang'], f_pc['Rendah'])\n",
        "    # R7: IF Lead Time Tinggi AND Special Requests Rendah AND Required Parking Rendah -> Risiko Tinggi\n",
        "    alphas['R7'] = min(f_lt['Tinggi'], f_sr['Rendah'], f_ps['Rendah'])\n",
        "    # R8: IF ADR Tinggi AND Special Requests Sedang -> Risiko Sedang\n",
        "    alphas['R8'] = min(f_adr['Tinggi'], f_sr['Sedang'])\n",
        "    # R9: IF Previous Cancellations Tinggi AND Required Parking Rendah -> Risiko Tinggi\n",
        "    alphas['R9'] = min(f_pc['Tinggi'], f_ps['Rendah'])\n",
        "    # R10: IF Lead Time Rendah AND ADR Rendah AND Special Requests Tinggi -> Risiko Rendah\n",
        "    alphas['R10'] = min(f_lt['Rendah'], f_adr['Rendah'], f_sr['Tinggi'])\n",
        "    # R11: IF Lead Time Sedang AND ADR Tinggi AND Previous Cancellations Rendah -> Risiko Sedang\n",
        "    alphas['R11'] = min(f_lt['Sedang'], f_adr['Tinggi'], f_pc['Rendah'])\n",
        "    # R12: IF Lead Time Tinggi AND Previous Cancellations Rendah AND Special Requests Sedang -> Risiko Sedang\n",
        "    alphas['R12'] = min(f_lt['Tinggi'], f_pc['Rendah'], f_sr['Sedang'])\n",
        "    # R13: IF Required Parking >= 1 AND Special Requests Tinggi -> Risiko Rendah\n",
        "    alphas['R13'] = min(f_ps['Tinggi'], f_sr['Tinggi'])\n",
        "    # R14: IF Lead Time Sedang AND ADR Sedang AND Previous Cancellations Tinggi -> Risiko Tinggi\n",
        "    alphas['R14'] = min(f_lt['Sedang'], f_adr['Sedang'], f_pc['Tinggi'])\n",
        "    # R15: IF Lead Time Tinggi AND ADR Tinggi AND Special Requests Rendah -> Risiko Tinggi\n",
        "    alphas['R15'] = min(f_lt['Tinggi'], f_adr['Tinggi'], f_sr['Rendah'])\n",
        "    # R16: IF Lead Time Rendah AND Previous Cancellations Rendah -> Risiko Rendah\n",
        "    alphas['R16'] = min(f_lt['Rendah'], f_pc['Rendah'])\n",
        "    # R17: IF Lead Time Tinggi AND Previous Cancellations Tinggi -> Risiko Tinggi\n",
        "    alphas['R17'] = min(f_lt['Tinggi'], f_pc['Tinggi'])\n",
        "    # R18: IF ADR Rendah AND Required Parking >= 1 -> Risiko Rendah\n",
        "    alphas['R18'] = min(f_adr['Rendah'], f_ps['Tinggi'])\n",
        "    # R19: IF Lead Time Sedang AND Previous Cancellations Tinggi -> Risiko Tinggi\n",
        "    alphas['R19'] = min(f_lt['Sedang'], f_pc['Tinggi'])\n",
        "    # R20: IF Lead Time Sedang AND ADR Rendah AND Special Requests Rendah -> Risiko Sedang\n",
        "    alphas['R20'] = min(f_lt['Sedang'], f_adr['Rendah'], f_sr['Rendah'])\n",
        "    # R21: IF Lead Time Tinggi AND Required Parking >= 1 -> Risiko Rendah\n",
        "    alphas['R21'] = min(f_lt['Tinggi'], f_ps['Tinggi'])\n",
        "    # R22: IF ADR Tinggi AND Previous Cancellations Tinggi -> Risiko Tinggi\n",
        "    alphas['R22'] = min(f_adr['Tinggi'], f_pc['Tinggi'])\n",
        "    # R23: IF Lead Time Rendah AND Special Requests Rendah -> Risiko Rendah\n",
        "    alphas['R23'] = min(f_lt['Rendah'], f_sr['Rendah'])\n",
        "    # R24: IF ADR Sedang AND Special Requests Rendah -> Risiko Sedang\n",
        "    alphas['R24'] = min(f_adr['Sedang'], f_sr['Rendah'])\n",
        "    # R25: IF Previous Cancellations Rendah AND Required Parking Rendah AND Special Requests Tinggi -> Risiko Rendah\n",
        "    alphas['R25'] = min(f_pc['Rendah'], f_ps['Rendah'], f_sr['Tinggi'])\n",
        "    \n",
        "    consequents_mamdani = {\n",
        "        'R1': 'Tinggi', 'R2': 'Rendah', 'R3': 'Tinggi', 'R4': 'Rendah', 'R5': 'Sedang',\n",
        "        'R6': 'Rendah', 'R7': 'Tinggi', 'R8': 'Sedang', 'R9': 'Tinggi', 'R10': 'Rendah',\n",
        "        'R11': 'Sedang', 'R12': 'Sedang', 'R13': 'Rendah', 'R14': 'Tinggi', 'R15': 'Tinggi',\n",
        "        'R16': 'Rendah', 'R17': 'Tinggi', 'R18': 'Rendah', 'R19': 'Tinggi', 'R20': 'Sedang',\n",
        "        'R21': 'Rendah', 'R22': 'Tinggi', 'R23': 'Rendah', 'R24': 'Sedang', 'R25': 'Rendah'\n",
        "    }\n",
        "    \n",
        "    consequents_sugeno = {\n",
        "        'R1': 0.90, 'R2': 0.10, 'R3': 0.90, 'R4': 0.10, 'R5': 0.50,\n",
        "        'R6': 0.10, 'R7': 0.90, 'R8': 0.50, 'R9': 0.90, 'R10': 0.10,\n",
        "        'R11': 0.50, 'R12': 0.50, 'R13': 0.10, 'R14': 0.90, 'R15': 0.90,\n",
        "        'R16': 0.10, 'R17': 0.90, 'R18': 0.10, 'R19': 0.90, 'R20': 0.50,\n",
        "        'R21': 0.10, 'R22': 0.90, 'R23': 0.10, 'R24': 0.50, 'R25': 0.10\n",
        "    }\n",
        "    \n",
        "    return alphas, consequents_mamdani, consequents_sugeno\n",
        "\n",
        "# Contoh evaluasi aturan\n",
        "alphas, _, _ = evaluate_rules(100, 240, 5, 2, 10)\n",
        "print(\"Beberapa firing strength aturan (top 5):\")\n",
        "for rule in list(alphas.keys())[:5]:\n",
        "    print(f\"{rule}: {alphas[rule]:.4f}\")"
    ]
})

# Cell 28: Markdown - Langkah 5
cells.append({
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "### Langkah 5: Defuzzifikasi (Mamdani & Sugeno)\n",
        "Mengubah keluaran himpunan fuzzy (agregasi area untuk Mamdani, bobot konstanta untuk Sugeno) menjadi nilai tegas tunggal. Mamdani diselesaikan dengan metode Centroid (COA) secara numerik, sedangkan Sugeno diselesaikan menggunakan Weighted Average."
    ]
})

# Cell 29: Code - Defuzzification code
cells.append({
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "def compute_mamdani(lt, adr, sr, ps, pc):\n",
        "    alphas, consequents_mamdani, _ = evaluate_rules(lt, adr, sr, ps, pc)\n",
        "    z_vals = np.arange(0.0, 1.01, 0.01)\n",
        "    numerator = 0.0\n",
        "    denominator = 0.0\n",
        "    \n",
        "    for z in z_vals:\n",
        "        mu_agg = 0.0\n",
        "        for rule_id, alpha in alphas.items():\n",
        "            if alpha > 0:\n",
        "                cons = consequents_mamdani[rule_id]\n",
        "                if cons == 'Rendah':\n",
        "                    mu_val = mamdani_out_low(z)\n",
        "                elif cons == 'Sedang':\n",
        "                    mu_val = mamdani_out_med(z)\n",
        "                else:\n",
        "                    mu_val = mamdani_out_high(z)\n",
        "                \n",
        "                clipped_val = min(alpha, mu_val)\n",
        "                if clipped_val > mu_agg:\n",
        "                    mu_agg = clipped_val\n",
        "        \n",
        "        numerator += z * mu_agg\n",
        "        denominator += mu_agg\n",
        "        \n",
        "    if denominator == 0.0:\n",
        "        return 0.0\n",
        "    return numerator / denominator\n",
        "\n",
        "def compute_sugeno(lt, adr, sr, ps, pc):\n",
        "    alphas, _, consequents_sugeno = evaluate_rules(lt, adr, sr, ps, pc)\n",
        "    numerator = 0.0\n",
        "    denominator = 0.0\n",
        "    \n",
        "    for rule_id, alpha in alphas.items():\n",
        "        k_val = consequents_sugeno[rule_id]\n",
        "        numerator += alpha * k_val\n",
        "        denominator += alpha\n",
        "        \n",
        "    if denominator == 0.0:\n",
        "        return 0.0\n",
        "    return numerator / denominator\n",
        "\n",
        "# Pengujian defuzzifikasi\n",
        "print(\"Hasil defuzzifikasi Mamdani:\", compute_mamdani(100, 240, 5, 2, 10))\n",
        "print(\"Hasil defuzzifikasi Sugeno :\", compute_sugeno(100, 240, 5, 2, 10))"
    ]
})

# Cell 30: Markdown - Langkah 6
cells.append({
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "### Langkah 6: Prediksi Pembatalan & Kategori Risiko\n",
        "Membuat fungsi pembungkus (wrapper) prediksi untuk memprediksi probabilitas pembatalan berdasarkan input numerik riil dan metode pilihan, serta mengkategorikannya menjadi risiko rendah (< 0.5) atau risiko tinggi (>= 0.5)."
    ]
})

# Cell 31: Code - Prediction & Categorization wrapper code
cells.append({
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "def prediksi_pembatalan(lt, adr, sr, ps, pc, method=\"Mamdani\"):\n",
        "    if method.lower() == \"sugeno\":\n",
        "        return compute_sugeno(lt, adr, sr, ps, pc)\n",
        "    else:\n",
        "        return compute_mamdani(lt, adr, sr, ps, pc)\n",
        "\n",
        "def kategori_pembatalan(prob):\n",
        "    return \"Risiko Tinggi\" if prob >= 0.5 else \"Risiko Rendah\"\n",
        "\n",
        "# Menghitung prediksi final untuk suatu sample\n",
        "prob = prediksi_pembatalan(100, 240, 5, 2, 10, method=\"Mamdani\")\n",
        "kategori = kategori_pembatalan(prob)\n",
        "\n",
        "print(\"=======- HASIL PREDIKSI RESERVASI -=======\")\n",
        "print(\"Probabilitas Pembatalan :\", round(prob, 4))\n",
        "print(\"Kategori Risiko         :\", kategori)"
    ]
})

# Cell 32: Markdown - Langkah 7
cells.append({
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "### Langkah 7: Pengujian & Evaluasi Performa (Mamdani vs Sugeno)\n",
        "Kita membandingkan hasil prediksi kedua model fuzzy *from scratch* ini dengan data riil pada **seluruh Test Set** (data uji yang belum pernah digunakan) untuk menghitung metrik error secara komprehensif: akurasi dan **Mean Absolute Error (MAE)**. Terakhir, kita mengevaluasi performa klasifikasi menggunakan **Confusion Matrix**."
    ]
})

# Cell 33: Code - Test set evaluation loop
cells.append({
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "y_true = test_data['is_canceled'].values\n",
        "mamdani_preds = []\n",
        "sugeno_preds = []\n",
        "\n",
        "total = len(test_data)\n",
        "for idx, (index, row) in enumerate(test_data.iterrows()):\n",
        "    pred_m = prediksi_pembatalan(\n",
        "        row['lead_time'], row['adr'], row['total_of_special_requests'], \n",
        "        row['required_car_parking_spaces'], row['previous_cancellations'], \n",
        "        method=\"Mamdani\"\n",
        "    )\n",
        "    pred_s = prediksi_pembatalan(\n",
        "        row['lead_time'], row['adr'], row['total_of_special_requests'], \n",
        "        row['required_car_parking_spaces'], row['previous_cancellations'], \n",
        "        method=\"Sugeno\"\n",
        "    )\n",
        "    \n",
        "    mamdani_preds.append(pred_m)\n",
        "    sugeno_preds.append(pred_s)\n",
        "    \n",
        "    if (idx + 1) % 500 == 0 or (idx + 1) == total:\n",
        "        print(f\"Progress: {idx + 1}/{total} data selesai dievaluasi...\")\n",
        "\n",
        "mamdani_preds = np.array(mamdani_preds)\n",
        "sugeno_preds = np.array(sugeno_preds)\n",
        "m_class = np.array([1 if p >= 0.5 else 0 for p in mamdani_preds])\n",
        "s_class = np.array([1 if p >= 0.5 else 0 for p in sugeno_preds])\n",
        "\n",
        "print(f\"\\nTotal data uji yang dievaluasi: {total}\")"
    ]
})

# Cell 34: Markdown - 7.1 Metrik Evaluation From Scratch
cells.append({
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "#### 7.1. Implementasi Metrik Evaluasi From Scratch\n",
        "Sebelum menggunakan pustaka `sklearn` sebagai validasi, kita menghitung metrik Akurasi dan MAE secara manual untuk membuktikan pemahaman rumus."
    ]
})

# Cell 35: Code - Metrik Evaluation From Scratch
cells.append({
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "# MAE (Mean Absolute Error)\n",
        "def hitung_mae(actual, predicted):\n",
        "    return np.mean(np.abs(actual - predicted))\n",
        "\n",
        "# Akurasi\n",
        "def hitung_akurasi(actual, predicted_classes):\n",
        "    return np.mean(actual == predicted_classes)\n",
        "\n",
        "mae_m_manual = hitung_mae(y_true, mamdani_preds)\n",
        "mae_s_manual = hitung_mae(y_true, sugeno_preds)\n",
        "acc_m_manual = hitung_akurasi(y_true, m_class)\n",
        "acc_s_manual = hitung_akurasi(y_true, s_class)\n",
        "\n",
        "print(\"=== EVALUASI METRIK (IMPLEMENTASI FROM SCRATCH) ===\")\n",
        "print(f\"Akurasi Mamdani : {acc_m_manual*100:.2f}% | Akurasi Sugeno : {acc_s_manual*100:.2f}%\")\n",
        "print(f\"MAE  Mamdani    : {mae_m_manual:.4f}   | MAE  Sugeno    : {mae_s_manual:.4f}\")"
    ]
})

# Cell 36: Markdown - 7.2 Validasi Metrik Scikit-Learn
cells.append({
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "#### 7.2. Validasi Metrik menggunakan Scikit-Learn\n",
        "Melakukan validasi nilai metrik di atas dengan library `scikit-learn`."
    ]
})

# Cell 37: Code - Validasi Metrik Scikit-Learn
cells.append({
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "print(\"=== VALIDASI METRIK DENGAN SCIKIT-LEARN ===\")\n",
        "print(f\"Akurasi Mamdani : {accuracy_score(y_true, m_class)*100:.2f}%\")\n",
        "print(f\"Akurasi Sugeno  : {accuracy_score(y_true, s_class)*100:.2f}%\")\n",
        "print(f\"MAE Mamdani     : {mean_absolute_error(y_true, mamdani_preds):.4f}\")\n",
        "print(f\"MAE Sugeno      : {mean_absolute_error(y_true, sugeno_preds):.4f}\")"
    ]
})

# Cell 38: Markdown - 7.3 Visualisasi Confusion Matrix
cells.append({
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "#### 7.3. Visualisasi Confusion Matrix\n",
        "Confusion Matrix digunakan untuk menganalisis performa klasifikasi model fuzzy Mamdani dan Sugeno secara detail. Visualisasi dilakukan menggunakan heatmap dari library `seaborn`."
    ]
})

# Cell 39: Code - Visualisasi Confusion Matrix
cells.append({
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "def get_confusion_matrix(y_t, y_p):\n",
        "    tp = np.sum((y_t == 1) & (y_p == 1))\n",
        "    fp = np.sum((y_t == 0) & (y_p == 1))\n",
        "    fn = np.sum((y_t == 1) & (y_p == 0))\n",
        "    tn = np.sum((y_t == 0) & (y_p == 0))\n",
        "    return np.array([[tn, fp], [fn, tp]])\n",
        "\n",
        "m_cm = get_confusion_matrix(y_true, m_class)\n",
        "s_cm = get_confusion_matrix(y_true, s_class)\n",
        "\n",
        "fig, axes = plt.subplots(1, 2, figsize=(12, 5))\n",
        "sns.heatmap(m_cm, annot=True, fmt='d', cmap='Blues', ax=axes[0], xticklabels=['Not Canceled', 'Canceled'], yticklabels=['Not Canceled', 'Canceled'])\n",
        "axes[0].set_title('Confusion Matrix - Mamdani')\n",
        "axes[0].set_ylabel('True Label')\n",
        "axes[0].set_xlabel('Predicted Label')\n",
        "\n",
        "sns.heatmap(s_cm, annot=True, fmt='d', cmap='Blues', ax=axes[1], xticklabels=['Not Canceled', 'Canceled'], yticklabels=['Not Canceled', 'Canceled'])\n",
        "axes[1].set_title('Confusion Matrix - Sugeno')\n",
        "axes[1].set_ylabel('True Label')\n",
        "axes[1].set_xlabel('Predicted Label')\n",
        "plt.tight_layout()\n",
        "plt.show()"
    ]
})

# Cell 40: Markdown - 7.4 Visualisasi Perbandingan
cells.append({
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "#### 7.4. Visualisasi Perbandingan Akurasi\n",
        "Visualisasi diagram batang perbandingan akurasi prediksi kelas pembatalan antara metode Mamdani dan Sugeno."
    ]
})

# Cell 41: Code - Visualisasi Perbandingan
cells.append({
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "# Perbandingan Akurasi\n",
        "plt.figure(figsize=(6, 4))\n",
        "plt.bar(['Mamdani', 'Sugeno'], [acc_m_manual, acc_s_manual], color=['#E53E3E', '#3182CE'])\n",
        "plt.title('Perbandingan Akurasi')\n",
        "plt.ylabel('Akurasi')\n",
        "plt.ylim(0, 1.0)\n",
        "plt.grid(axis='y', linestyle='--', alpha=0.5)\n",
        "plt.tight_layout()\n",
        "plt.show()"
    ]
})

# Construct notebook structure
notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "name": "python"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 2
}

# Save the notebook file
notebook_path = "hotel_fuzzy_analysis.ipynb"
with open(notebook_path, "w", encoding="utf-8") as f:
    json.dump(notebook, f, indent=1)

print(f"Jupyter Notebook '{notebook_path}' berhasil dibuat dengan format JSON yang valid.")
