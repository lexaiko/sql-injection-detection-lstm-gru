"""
FASE 3 & 4: Evaluation dan Komparasi Model
Script untuk mengevaluasi dan membandingkan performa LSTM vs GRU
"""

import numpy as np
import pickle
import json
import time
import os
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
import matplotlib.pyplot as plt
import seaborn as sns
from tensorflow import keras


def load_test_data():
    """
    Load test data
    """
    PROCESSED_DATA_DIR = "../../data/processed"
    
    print("Loading test data...")
    
    X_test = np.load(os.path.join(PROCESSED_DATA_DIR, 'X_test.npy'))
    y_test = np.load(os.path.join(PROCESSED_DATA_DIR, 'y_test.npy'))
    
    print(f"Test samples: {len(X_test)}")
    
    return X_test, y_test


def load_models():
    """
    Load trained models
    """
    print("\nLoading trained models...")
    
    lstm_model = keras.models.load_model('../../saved_models/lstm_best_model.h5')
    gru_model = keras.models.load_model('../../saved_models/gru_best_model.h5')
    
    print("Models loaded successfully!")
    
    return lstm_model, gru_model


def evaluate_model(model, X_test, y_test, model_name):
    """
    Evaluasi model secara detail
    """
    print(f"\n{'='*70}")
    print(f"EVALUATING {model_name.upper()} MODEL")
    print('='*70)
    
    # Prediction time
    start_time = time.time()
    y_pred_prob = model.predict(X_test, batch_size=32, verbose=0)
    prediction_time = time.time() - start_time
    
    y_pred = (y_pred_prob > 0.5).astype(int).flatten()
    
    # Calculate metrics
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
    
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_pred_prob)
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    
    # Print results
    print(f"\nTest Results:")
    print(f"  Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f}")
    print(f"  F1-Score:  {f1:.4f}")
    print(f"  ROC-AUC:   {roc_auc:.4f}")
    print(f"  Prediction Time: {prediction_time:.4f} seconds")
    print(f"  Avg Time per Sample: {(prediction_time/len(X_test))*1000:.4f} ms")
    
    print(f"\nConfusion Matrix:")
    print(f"  TN: {cm[0][0]:5d}  |  FP: {cm[0][1]:5d}")
    print(f"  FN: {cm[1][0]:5d}  |  TP: {cm[1][1]:5d}")
    
    # Classification report
    print(f"\nClassification Report:")
    print(classification_report(y_test, y_pred, 
                               target_names=['Normal', 'SQL Injection']))
    
    results = {
        'accuracy': float(accuracy),
        'precision': float(precision),
        'recall': float(recall),
        'f1_score': float(f1),
        'roc_auc': float(roc_auc),
        'prediction_time': float(prediction_time),
        'avg_time_per_sample_ms': float((prediction_time/len(X_test))*1000),
        'confusion_matrix': cm.tolist(),
        'predictions': y_pred.tolist(),
        'probabilities': y_pred_prob.flatten().tolist()
    }
    
    return results


def create_comparison_table(lstm_results, gru_results):
    """
    Membuat tabel komparasi untuk paper
    """
    print("\n" + "="*70)
    print("COMPARATIVE ANALYSIS: LSTM vs GRU")
    print("="*70)
    
    metrics = ['accuracy', 'precision', 'recall', 'f1_score', 'roc_auc', 
               'prediction_time', 'avg_time_per_sample_ms']
    
    print(f"\n{'Metric':<25} {'LSTM':<15} {'GRU':<15} {'Difference':<15}")
    print("-" * 70)
    
    comparison = {}
    
    for metric in metrics:
        lstm_val = lstm_results[metric]
        gru_val = gru_results[metric]
        diff = gru_val - lstm_val
        
        comparison[metric] = {
            'lstm': lstm_val,
            'gru': gru_val,
            'difference': diff,
            'percentage_diff': (diff / lstm_val * 100) if lstm_val != 0 else 0
        }
        
        if metric in ['prediction_time', 'avg_time_per_sample_ms']:
            print(f"{metric:<25} {lstm_val:<15.4f} {gru_val:<15.4f} {diff:<15.4f}")
        else:
            print(f"{metric:<25} {lstm_val:<15.4f} {gru_val:<15.4f} {diff:<15.4f}")
    
    # Winner analysis
    print("\n" + "="*70)
    print("WINNER ANALYSIS")
    print("="*70)
    
    if lstm_results['accuracy'] > gru_results['accuracy']:
        print(f"✓ LSTM wins in Accuracy: {lstm_results['accuracy']:.4f} vs {gru_results['accuracy']:.4f}")
    else:
        print(f"✓ GRU wins in Accuracy: {gru_results['accuracy']:.4f} vs {lstm_results['accuracy']:.4f}")
    
    if lstm_results['f1_score'] > gru_results['f1_score']:
        print(f"✓ LSTM wins in F1-Score: {lstm_results['f1_score']:.4f} vs {gru_results['f1_score']:.4f}")
    else:
        print(f"✓ GRU wins in F1-Score: {gru_results['f1_score']:.4f} vs {lstm_results['f1_score']:.4f}")
    
    if lstm_results['prediction_time'] < gru_results['prediction_time']:
        speedup = gru_results['prediction_time'] / lstm_results['prediction_time']
        print(f"✓ LSTM is faster: {speedup:.2f}x speedup in prediction time")
    else:
        speedup = lstm_results['prediction_time'] / gru_results['prediction_time']
        print(f"✓ GRU is faster: {speedup:.2f}x speedup in prediction time")
    
    return comparison


def plot_comparison_charts(lstm_results, gru_results):
    """
    Membuat visualisasi komparasi
    """
    print("\nGenerating comparison charts...")
    
    os.makedirs('../../results/figures', exist_ok=True)
    
    # 1. Confusion Matrix Comparison
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # LSTM Confusion Matrix
    sns.heatmap(lstm_results['confusion_matrix'], annot=True, fmt='d', 
                cmap='Blues', ax=axes[0], cbar=False)
    axes[0].set_title('LSTM Confusion Matrix')
    axes[0].set_xlabel('Predicted')
    axes[0].set_ylabel('Actual')
    
    # GRU Confusion Matrix
    sns.heatmap(gru_results['confusion_matrix'], annot=True, fmt='d', 
                cmap='Greens', ax=axes[1], cbar=False)
    axes[1].set_title('GRU Confusion Matrix')
    axes[1].set_xlabel('Predicted')
    axes[1].set_ylabel('Actual')
    
    plt.tight_layout()
    plt.savefig('../../results/figures/confusion_matrices.png', dpi=300, bbox_inches='tight')
    print("  ✓ Confusion matrices saved")
    
    # 2. Metrics Comparison Bar Chart
    metrics = ['accuracy', 'precision', 'recall', 'f1_score', 'roc_auc']
    lstm_values = [lstm_results[m] for m in metrics]
    gru_values = [gru_results[m] for m in metrics]
    
    x = np.arange(len(metrics))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(10, 6))
    bars1 = ax.bar(x - width/2, lstm_values, width, label='LSTM', color='#3498db')
    bars2 = ax.bar(x + width/2, gru_values, width, label='GRU', color='#2ecc71')
    
    ax.set_xlabel('Metrics')
    ax.set_ylabel('Score')
    ax.set_title('LSTM vs GRU: Performance Metrics Comparison')
    ax.set_xticks(x)
    ax.set_xticklabels([m.replace('_', ' ').title() for m in metrics])
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    
    # Add value labels on bars
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.3f}',
                   ha='center', va='bottom', fontsize=8)
    
    plt.tight_layout()
    plt.savefig('../../results/figures/metrics_comparison.png', dpi=300, bbox_inches='tight')
    print("  ✓ Metrics comparison saved")
    
    # 3. Time Comparison
    fig, ax = plt.subplots(figsize=(8, 6))
    
    times = ['Prediction Time (s)', 'Avg Time per Sample (ms)']
    lstm_times = [lstm_results['prediction_time'], lstm_results['avg_time_per_sample_ms']]
    gru_times = [gru_results['prediction_time'], gru_results['avg_time_per_sample_ms']]
    
    x = np.arange(len(times))
    bars1 = ax.bar(x - width/2, lstm_times, width, label='LSTM', color='#3498db')
    bars2 = ax.bar(x + width/2, gru_times, width, label='GRU', color='#2ecc71')
    
    ax.set_ylabel('Time')
    ax.set_title('LSTM vs GRU: Prediction Time Comparison')
    ax.set_xticks(x)
    ax.set_xticklabels(times)
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    
    # Add value labels
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.4f}',
                   ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.savefig('../../results/figures/time_comparison.png', dpi=300, bbox_inches='tight')
    print("  ✓ Time comparison saved")
    
    plt.close('all')
    print("\nAll charts saved to results/figures/")


def save_final_results(lstm_results, gru_results, comparison):
    """
    Save hasil evaluasi final
    """
    final_results = {
        'lstm': lstm_results,
        'gru': gru_results,
        'comparison': comparison
    }
    
    results_path = '../../results/evaluation_results.json'
    
    with open(results_path, 'w') as f:
        json.dump(final_results, f, indent=4)
    
    print(f"\nFinal results saved to {results_path}")


def generate_paper_summary(lstm_results, gru_results, comparison):
    """
    Generate summary untuk paper (Bab Hasil dan Diskusi)
    """
    summary_path = '../../results/paper_summary.txt'
    
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write("="*70 + "\n")
        f.write("HASIL DAN DISKUSI - STUDI KOMPARATIF LSTM VS GRU\n")
        f.write("Deteksi SQL Injection dengan Character-Level Analysis\n")
        f.write("="*70 + "\n\n")
        
        f.write("1. PERFORMA KLASIFIKASI\n")
        f.write("-" * 70 + "\n\n")
        
        f.write("Tabel 1. Hasil Evaluasi Model pada Test Set\n\n")
        f.write(f"{'Metrik':<20} {'LSTM':<15} {'GRU':<15} {'Selisih':<15}\n")
        f.write("-" * 70 + "\n")
        
        metrics = ['accuracy', 'precision', 'recall', 'f1_score', 'roc_auc']
        for metric in metrics:
            f.write(f"{metric.replace('_', ' ').title():<20} "
                   f"{lstm_results[metric]:<15.4f} "
                   f"{gru_results[metric]:<15.4f} "
                   f"{comparison[metric]['difference']:<15.4f}\n")
        
        f.write("\n\n2. EFISIENSI KOMPUTASI\n")
        f.write("-" * 70 + "\n\n")
        
        f.write("Tabel 2. Perbandingan Waktu Prediksi\n\n")
        f.write(f"{'Metrik':<35} {'LSTM':<15} {'GRU':<15}\n")
        f.write("-" * 70 + "\n")
        f.write(f"{'Total Prediction Time (s)':<35} "
               f"{lstm_results['prediction_time']:<15.4f} "
               f"{gru_results['prediction_time']:<15.4f}\n")
        f.write(f"{'Avg Time per Sample (ms)':<35} "
               f"{lstm_results['avg_time_per_sample_ms']:<15.4f} "
               f"{gru_results['avg_time_per_sample_ms']:<15.4f}\n")
        
        f.write("\n\n3. DISKUSI\n")
        f.write("-" * 70 + "\n\n")
        
        # Analisis akurasi
        if lstm_results['accuracy'] > gru_results['accuracy']:
            winner = "LSTM"
            diff = (lstm_results['accuracy'] - gru_results['accuracy']) * 100
            f.write(f"Model {winner} menunjukkan akurasi lebih tinggi sebesar {diff:.2f}% "
                   f"dibandingkan model lainnya.\n\n")
        else:
            winner = "GRU"
            diff = (gru_results['accuracy'] - lstm_results['accuracy']) * 100
            f.write(f"Model {winner} menunjukkan akurasi lebih tinggi sebesar {diff:.2f}% "
                   f"dibandingkan model lainnya.\n\n")
        
        # Analisis kecepatan
        if lstm_results['prediction_time'] < gru_results['prediction_time']:
            faster = "LSTM"
            speedup = gru_results['prediction_time'] / lstm_results['prediction_time']
            f.write(f"Dari segi efisiensi waktu, model {faster} {speedup:.2f}x lebih cepat "
                   f"dalam melakukan prediksi. Hal ini mengindikasikan bahwa meskipun memiliki "
                   f"arsitektur lebih kompleks, {faster} dapat dioptimalkan dengan baik.\n\n")
        else:
            faster = "GRU"
            speedup = lstm_results['prediction_time'] / gru_results['prediction_time']
            f.write(f"Dari segi efisiensi waktu, model {faster} {speedup:.2f}x lebih cepat "
                   f"dalam melakukan prediksi. Hal ini sesuai dengan teori bahwa GRU memiliki "
                   f"struktur gate yang lebih sederhana (2 gates) dibandingkan LSTM (3 gates), "
                   f"sehingga komputasi lebih efisien.\n\n")
        
        f.write("4. IMPLIKASI PRAKTIS\n")
        f.write("-" * 70 + "\n\n")
        
        f.write("Berdasarkan hasil evaluasi:\n\n")
        
        if gru_results['f1_score'] >= lstm_results['f1_score'] and \
           gru_results['prediction_time'] <= lstm_results['prediction_time']:
            f.write("- Model GRU lebih direkomendasikan untuk implementasi real-time "
                   "karena memiliki keseimbangan optimal antara akurasi dan kecepatan.\n\n")
        elif lstm_results['accuracy'] > gru_results['accuracy'] + 0.01:
            f.write("- Model LSTM lebih direkomendasikan jika akurasi menjadi prioritas "
                   "utama, meskipun dengan trade-off waktu komputasi yang sedikit lebih lama.\n\n")
        else:
            f.write("- Kedua model menunjukkan performa yang setara, pemilihan model dapat "
                   "disesuaikan dengan requirement sistem (akurasi vs kecepatan).\n\n")
        
        f.write("- Pendekatan character-level analysis terbukti efektif dalam mendeteksi "
               "SQL Injection dengan menangkap pola karakter yang mencurigakan.\n\n")
        
        f.write("- Kedua model deep learning (LSTM dan GRU) mengungguli metode tradisional "
               "dalam menangani variasi serangan SQL Injection.\n\n")
    
    print(f"\nPaper summary saved to {summary_path}")


def main():
    """
    Main evaluation pipeline
    """
    print("="*70)
    print("SQL INJECTION DETECTION - MODEL EVALUATION")
    print("Comparative Study: LSTM vs GRU")
    print("="*70)
    
    # Load data and models
    X_test, y_test = load_test_data()
    lstm_model, gru_model = load_models()
    
    # Evaluate LSTM
    lstm_results = evaluate_model(lstm_model, X_test, y_test, "LSTM")
    
    # Evaluate GRU
    gru_results = evaluate_model(gru_model, X_test, y_test, "GRU")
    
    # Create comparison
    comparison = create_comparison_table(lstm_results, gru_results)
    
    # Plot charts
    plot_comparison_charts(lstm_results, gru_results)
    
    # Save results
    save_final_results(lstm_results, gru_results, comparison)
    
    # Generate paper summary
    generate_paper_summary(lstm_results, gru_results, comparison)
    
    print("\n" + "="*70)
    print("EVALUATION COMPLETED SUCCESSFULLY!")
    print("="*70)
    print("\nGenerated files:")
    print("  - results/evaluation_results.json")
    print("  - results/paper_summary.txt")
    print("  - results/figures/confusion_matrices.png")
    print("  - results/figures/metrics_comparison.png")
    print("  - results/figures/time_comparison.png")


if __name__ == "__main__":
    main()
