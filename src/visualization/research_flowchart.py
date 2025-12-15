"""
Generate Research Methodology Flowchart
Diagram Alur Penelitian untuk Bab 2 - Metode Penelitian
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import matplotlib.lines as mlines

# Set font untuk publikasi
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 10

# Create figure
fig, ax = plt.subplots(figsize=(12, 16))
ax.set_xlim(0, 10)
ax.set_ylim(0, 20)
ax.axis('off')

# Define colors (professional journal style)
color_start = '#2E86AB'  # Blue - Start/End
color_process = '#A23B72'  # Purple - Process
color_data = '#F18F01'  # Orange - Data
color_model = '#C73E1D'  # Red - Model
color_evaluation = '#6A994E'  # Green - Evaluation

def add_box(ax, x, y, width, height, text, color, style='round'):
    """Add a rounded box with text"""
    if style == 'round':
        box = FancyBboxPatch((x, y), width, height,
                            boxstyle="round,pad=0.1",
                            facecolor=color, edgecolor='black',
                            linewidth=2, alpha=0.9)
    elif style == 'cylinder':
        box = FancyBboxPatch((x, y), width, height,
                            boxstyle="round,pad=0.15",
                            facecolor=color, edgecolor='black',
                            linewidth=2, alpha=0.9)
    else:
        box = FancyBboxPatch((x, y), width, height,
                            boxstyle="square,pad=0.1",
                            facecolor=color, edgecolor='black',
                            linewidth=2, alpha=0.9)
    
    ax.add_patch(box)
    ax.text(x + width/2, y + height/2, text,
           ha='center', va='center', fontsize=9, weight='bold',
           color='white', wrap=True)

def add_arrow(ax, x1, y1, x2, y2, label=''):
    """Add arrow between boxes"""
    arrow = FancyArrowPatch((x1, y1), (x2, y2),
                           arrowstyle='->,head_width=0.4,head_length=0.8',
                           color='black', linewidth=2,
                           connectionstyle="arc3,rad=0")
    ax.add_patch(arrow)
    
    if label:
        mid_x, mid_y = (x1 + x2) / 2, (y1 + y2) / 2
        ax.text(mid_x + 0.3, mid_y, label, fontsize=8, 
               bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='gray'))

# ============================================
# FASE 0: START
# ============================================
y_pos = 19
add_box(ax, 3.5, y_pos, 3, 0.8, 'Mulai\n(Start)', color_start, 'round')

# ============================================
# FASE 1: PERSIAPAN DATA
# ============================================
y_pos -= 1.5
add_arrow(ax, 5, 19, 5, y_pos + 0.8, '')

# Judul Fase
ax.text(5, y_pos + 1.2, 'FASE 1: PERSIAPAN DAN PENGOLAHAN DATA', 
       ha='center', fontsize=11, weight='bold',
       bbox=dict(boxstyle='round,pad=0.5', facecolor='lightgray', edgecolor='black', linewidth=1.5))

y_pos -= 1
# Dataset
add_box(ax, 3.5, y_pos, 3, 0.8, 'Dataset SQL Injection\n(Kaggle)', color_data, 'cylinder')

y_pos -= 1.3
add_arrow(ax, 5, y_pos + 1.3, 5, y_pos + 0.8, '')

# Data Cleaning
add_box(ax, 3.5, y_pos, 3, 0.8, 'Data Cleaning\n(Normalisasi, Lowercase)', color_process)

y_pos -= 1.3
add_arrow(ax, 5, y_pos + 1.3, 5, y_pos + 0.8, '')

# Tokenisasi Karakter
add_box(ax, 3.5, y_pos, 3, 0.8, 'Tokenisasi Karakter\n(Character-Level)', color_process)

y_pos -= 1.3
add_arrow(ax, 5, y_pos + 1.3, 5, y_pos + 0.8, '')

# Vektorisasi & Padding
add_box(ax, 3.5, y_pos, 3, 0.8, 'Vektorisasi & Padding\n(Sequence Length: 200)', color_process)

y_pos -= 1.3
add_arrow(ax, 5, y_pos + 1.3, 5, y_pos + 0.8, '')

# Split Data
add_box(ax, 3.5, y_pos, 3, 0.8, 'Pembagian Data\nTrain(70%):Val(10%):Test(20%)', color_process)

# ============================================
# FASE 2: PENGEMBANGAN MODEL
# ============================================
y_pos -= 1.5
add_arrow(ax, 5, y_pos + 1.5, 5, y_pos + 1.2, '')

# Judul Fase
ax.text(5, y_pos + 1.5, 'FASE 2: PENGEMBANGAN MODEL', 
       ha='center', fontsize=11, weight='bold',
       bbox=dict(boxstyle='round,pad=0.5', facecolor='lightgray', edgecolor='black', linewidth=1.5))

y_pos -= 1

# Split ke dua model (parallel)
# Arrow split
ax.plot([5, 2.5], [y_pos + 1, y_pos + 0.5], 'k-', linewidth=2)
ax.plot([5, 7.5], [y_pos + 1, y_pos + 0.5], 'k-', linewidth=2)

# Model LSTM (kiri)
add_box(ax, 1, y_pos - 1, 3, 1.2, 'Model LSTM\nEmbedding → LSTM(128)\n→ LSTM(64) → Dense\n→ Sigmoid', 
       color_model)

# Model GRU (kanan)
add_box(ax, 6, y_pos - 1, 3, 1.2, 'Model GRU\nEmbedding → GRU(128)\n→ GRU(64) → Dense\n→ Sigmoid', 
       color_model)

# ============================================
# FASE 3: PELATIHAN MODEL
# ============================================
y_pos -= 2.5
# Arrows from both models
ax.plot([2.5, 5], [y_pos + 1.3, y_pos + 0.8], 'k-', linewidth=2)
ax.plot([7.5, 5], [y_pos + 1.3, y_pos + 0.8], 'k-', linewidth=2)

# Judul Fase
ax.text(5, y_pos + 1.2, 'FASE 3: PELATIHAN DAN VALIDASI', 
       ha='center', fontsize=11, weight='bold',
       bbox=dict(boxstyle='round,pad=0.5', facecolor='lightgray', edgecolor='black', linewidth=1.5))

y_pos -= 0.8

# Hyperparameter
add_box(ax, 3.5, y_pos, 3, 0.8, 'Konfigurasi Hyperparameter\n(Epochs:50, Batch:32, Opt:Adam)', 
       color_process)

y_pos -= 1.2
add_arrow(ax, 5, y_pos + 1.2, 5, y_pos + 0.8, '')

# Training Process
add_box(ax, 3.5, y_pos, 3, 0.8, 'Proses Training\n(Early Stopping, Checkpoint)', color_process)

y_pos -= 1.2
add_arrow(ax, 5, y_pos + 1.2, 5, y_pos + 0.8, '')

# Validation
add_box(ax, 3.5, y_pos, 3, 0.8, 'Validasi Model\n(Validation Set)', color_evaluation)

# ============================================
# FASE 4: EVALUASI & KOMPARASI
# ============================================
y_pos -= 1.5
add_arrow(ax, 5, y_pos + 1.5, 5, y_pos + 1.2, '')

# Judul Fase
ax.text(5, y_pos + 1.5, 'FASE 4: EVALUASI DAN KOMPARASI', 
       ha='center', fontsize=11, weight='bold',
       bbox=dict(boxstyle='round,pad=0.5', facecolor='lightgray', edgecolor='black', linewidth=1.5))

y_pos -= 0.8

# Testing
add_box(ax, 3.5, y_pos, 3, 0.8, 'Pengujian Model\n(Test Set)', color_evaluation)

y_pos -= 1.2
add_arrow(ax, 5, y_pos + 1.2, 5, y_pos + 0.8, '')

# Metrik Evaluasi
add_box(ax, 3.5, y_pos, 3, 1, 'Metrik Evaluasi\nAkurasi, Presisi, Recall\nF1-Score, Waktu Training\nWaktu Prediksi', 
       color_evaluation)

y_pos -= 1.5
add_arrow(ax, 5, y_pos + 1.5, 5, y_pos + 0.8, '')

# Analisis Komparatif
add_box(ax, 3.5, y_pos, 3, 0.8, 'Analisis Komparatif\nLSTM vs GRU', color_evaluation)

# ============================================
# FASE 5: OUTPUT
# ============================================
y_pos -= 1.3
add_arrow(ax, 5, y_pos + 1.3, 5, y_pos + 0.8, '')

# Result
add_box(ax, 3.5, y_pos, 3, 0.8, 'Hasil Penelitian\n& Rekomendasi', color_start, 'round')

y_pos -= 1
add_arrow(ax, 5, y_pos + 1, 5, y_pos + 0.8, '')

# END
add_box(ax, 3.5, y_pos, 3, 0.8, 'Selesai\n(End)', color_start, 'round')

# ============================================
# LEGEND
# ============================================
legend_y = 0.5
legend_elements = [
    mpatches.Patch(facecolor=color_start, edgecolor='black', label='Start/End'),
    mpatches.Patch(facecolor=color_data, edgecolor='black', label='Data'),
    mpatches.Patch(facecolor=color_process, edgecolor='black', label='Proses'),
    mpatches.Patch(facecolor=color_model, edgecolor='black', label='Model Deep Learning'),
    mpatches.Patch(facecolor=color_evaluation, edgecolor='black', label='Evaluasi')
]

ax.legend(handles=legend_elements, loc='lower center', ncol=3, 
         frameon=True, fontsize=9, title='Keterangan')

# Title
fig.suptitle('Gambar 1. Diagram Alur Penelitian\nDeteksi SQL Injection dengan LSTM dan GRU', 
            fontsize=12, weight='bold', y=0.98)

# Save
plt.tight_layout()
plt.savefig('../../results/figures/research_flowchart.png', dpi=300, bbox_inches='tight', 
           facecolor='white', edgecolor='none')
print("✓ Flowchart berhasil dibuat: results/figures/research_flowchart.png")

plt.savefig('../../results/figures/research_flowchart.pdf', bbox_inches='tight', 
           facecolor='white', edgecolor='none')
print("✓ Flowchart berhasil dibuat: results/figures/research_flowchart.pdf (untuk jurnal)")

plt.show()
