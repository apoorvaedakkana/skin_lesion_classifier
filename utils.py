import matplotlib.pyplot as plt

def plot_metrics(history, save_path):
    """
    Plots training and validation loss and accuracy.
    
    Args:
        history (dict): Dictionary containing training history.
        save_path (str): Path to save the plot.
    """
    epochs = range(len(history['train_loss']))
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Plot loss
    ax1.plot(epochs, history['train_loss'], label='Training Loss')
    ax1.plot(epochs, history['val_loss'], label='Validation Loss')
    ax1.set_title('Training and Validation Loss')
    ax1.set_xlabel('Epochs')
    ax1.set_ylabel('Loss')
    ax1.legend()
    
    # Plot accuracy
    ax2.plot(epochs, history['train_acc'], label='Training Accuracy')
    ax2.plot(epochs, history['val_acc'], label='Validation Accuracy')
    ax2.set_title('Training and Validation Accuracy')
    ax2.set_xlabel('Epochs')
    ax2.set_ylabel('Accuracy')
    ax2.legend()
    
    plt.tight_layout()
    plt.savefig(save_path)
    plt.show()