import json
import matplotlib.pyplot as plt

# Load training history
with open('results/training_results.json') as f:
    data = json.load(f)

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# LSTM plots
axes[0,0].plot(data['lstm']['history']['loss'], label='Training', linewidth=2)
axes[0,0].plot(data['lstm']['history']['val_loss'], label='Validation', linestyle='--', linewidth=2)
axes[0,0].set_title('LSTM - Loss', fontsize=14)
axes[0,0].set_xlabel('Epoch')
axes[0,0].set_ylabel('Binary Crossentropy')
axes[0,0].legend()
axes[0,0].grid(alpha=0.3)

axes[0,1].plot(data['lstm']['history']['accuracy'], label='Training', linewidth=2)
axes[0,1].plot(data['lstm']['history']['val_accuracy'], label='Validation', linestyle='--', linewidth=2)
axes[0,1].set_title('LSTM - Accuracy', fontsize=14)
axes[0,1].set_xlabel('Epoch')
axes[0,1].set_ylabel('Accuracy')
axes[0,1].legend()
axes[0,1].grid(alpha=0.3)

# GRU plots
axes[1,0].plot(data['gru']['history']['loss'], label='Training', linewidth=2, color='orange')
axes[1,0].plot(data['gru']['history']['val_loss'], label='Validation', linestyle='--', linewidth=2, color='orange')
axes[1,0].set_title('GRU - Loss', fontsize=14)
axes[1,0].set_xlabel('Epoch')
axes[1,0].set_ylabel('Binary Crossentropy')
axes[1,0].legend()
axes[1,0].grid(alpha=0.3)

axes[1,1].plot(data['gru']['history']['accuracy'], label='Training', linewidth=2, color='orange')
axes[1,1].plot(data['gru']['history']['val_accuracy'], label='Validation', linestyle='--', linewidth=2, color='orange')
axes[1,1].set_title('GRU - Accuracy', fontsize=14)
axes[1,1].set_xlabel('Epoch')
axes[1,1].set_ylabel('Accuracy')
axes[1,1].legend()
axes[1,1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig('results/figures/training_history.png', dpi=300, bbox_inches='tight')