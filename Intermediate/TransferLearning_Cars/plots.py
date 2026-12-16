from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

def _finish(fig, save_path):
    """Save and close the figure if a path is given, otherwise show it."""
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=120, bbox_inches='tight')
        plt.close(fig)
    else:
        plt.show()

def plot_history(history, save_path=None):
    fig, axes = plt.subplots(1, 2, figsize=(10,5))
    
    axes[0].plot(history['train_loss'], label='Training Loss')
    axes[0].plot(history['val_loss'], label='Validation Loss')
    axes[0].set(xlabel='Epochs', ylabel='Loss', title='Training and Validation Loss')

    axes[1].plot(history['train_acc'], label='Training Accuracy')
    axes[1].plot(history['val_acc'], label='Validation Accuracy')
    axes[1].set(xlabel='Epochs', ylabel='Accuracy', title='Training and Validation Accuracy')

    for ax in axes:
        ax.legend()
        ax.grid(True)

    _finish(fig, save_path)



def plot_confusion_matrix(true_labels, predicted_labels, class_names, title="", save_path=None):
    fig, ax = plt.subplots(figsize=(8, 7))
    
    cm = confusion_matrix(true_labels, predicted_labels)
    cm_disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    cm_disp.plot(xticks_rotation=90, ax=ax)

    ax.set_title(title)
    fig.tight_layout()

    _finish(fig, save_path)