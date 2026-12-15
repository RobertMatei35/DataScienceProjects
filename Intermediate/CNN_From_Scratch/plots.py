import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

def plot_history(history):
    fig, axes = plt.subplots(1, 2, figsize=(10,5))
    
    axes[0].plot(history['train_loss'], label='Training Loss')
    axes[0].plot(history['val_loss'], label='Validation Loss')
    axes[0].set(xlabel='Epochs', ylabel='Loss', title='Training and Validation Loss')

    axes[1].plot(history['train_acc'], label='Training Loss')
    axes[1].plot(history['val_acc'], label='Validation Accuracy')
    axes[1].set(xlabel='Epochs', ylabel='Accuracy', title='Training and Validation Accuracy')

    for ax in axes:
        ax.legend()
        ax.grid(True)

    plt.show()



def plot_confusion_matrix(true_labels, predicted_labels, class_names, title=""):
    fig, ax = plt.subplots(figsize=(8, 7))
    
    cm = confusion_matrix(true_labels, predicted_labels)
    cm_disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    cm_disp.plot(xticks_rotation=90, ax=ax)

    ax.set_title(title)
    fig.tight_layout()

    plt.show()