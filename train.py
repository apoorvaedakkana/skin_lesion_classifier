import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import pandas as pd
from tqdm import tqdm
import os
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.preprocessing import StandardScaler

from model import MultimodalClassifier
from dataset import SkinLesionDataset, get_transforms
from utils import plot_metrics

# --- Configuration ---
DATA_DIR = 'data'
PART1_IMAGE_DIR = os.path.join(DATA_DIR, 'imgs_part_1')
PART2_IMAGE_DIR = os.path.join(DATA_DIR, 'imgs_part_2')
PART3_IMAGE_DIR = os.path.join(DATA_DIR, 'imgs_part_3')
METADATA_FILE = os.path.join(DATA_DIR, 'PAD-UFES-20.csv')
NUM_CLASSES = 6
LEARNING_RATE = 0.001
BATCH_SIZE = 32
NUM_EPOCHS = 20
MODEL_SAVE_PATH = 'models/multimodal_classifier_best.pth'
PLOTS_SAVE_PATH = 'plots/training_metrics.png'

def train_model():
    # --- Device Setup ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # --- Data Loading and Preprocessing ---
    try:
        df = pd.read_csv(METADATA_FILE)
    except FileNotFoundError:
        print(f"Error: Metadata file not found at {METADATA_FILE}.")
        print("Please ensure the PAD-UFES-20.csv file is in the 'data/' directory.")
        return

    df.rename(columns={'diagnostic': 'diagnosis'}, inplace=True)

    all_image_dirs = [PART1_IMAGE_DIR, PART2_IMAGE_DIR, PART3_IMAGE_DIR]
    
    df['full_image_path'] = None
    found_images_count = 0
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Locating images"):
        img_id = row['img_id']
        img_file_name = img_id
        
        found = False
        for img_dir in all_image_dirs:
            path = os.path.join(img_dir, img_file_name)
            if os.path.exists(path):
                df.loc[idx, 'full_image_path'] = path
                found_images_count += 1
                found = True
                break
    
    df = df.dropna(subset=['full_image_path']).reset_index(drop=True)
    if df.empty:
        print("Error: No valid image files found for the entries in the metadata.")
        return
    print(f"Found {found_images_count} images out of {len(df)} entries in metadata.")

    clinical_features = ['age', 'gender', 'fitzpatrick', 'diameter_1', 'diameter_2',
                         'skin_cancer_history', 'itch', 'grew', 'changed', 'elevation']
    
    for feature in clinical_features:
        s = df[feature].astype(str).str.upper()
        if feature == 'gender':
            s = s.replace({'MALE': '0', 'FEMALE': '1', 'UNKNOWN': '0', 'NAN': '0', '': '0'})
        elif feature in ['skin_cancer_history', 'itch', 'grew', 'changed', 'elevation']:
            s = s.replace({'TRUE': '1', 'FALSE': '0', 'UNK': '0', 'UNKNOWN': '0', 'NAN': '0', '': '0'})
        df[feature] = pd.to_numeric(s, errors='coerce').fillna(0).astype(float)
    
    df[clinical_features] = df[clinical_features].astype(np.float32)
    scaler = StandardScaler()
    df[clinical_features] = scaler.fit_transform(df[clinical_features])

    # --- Calculate Class Weights ---
    class_counts = df['diagnosis'].value_counts().sort_index()
    class_labels = sorted(df['diagnosis'].unique())
    
    class_weights = compute_class_weight(
        class_weight='balanced',
        classes=np.unique(class_labels),
        y=df['diagnosis']
    )
    class_weights_tensor = torch.tensor(class_weights, dtype=torch.float).to(device)
    
    print("Calculated Class Weights:")
    for label, weight in zip(class_labels, class_weights_tensor):
        print(f"  Class '{label}': {weight:.4f}")

    # --- Data Splitting and Datasets ---
    train_df, val_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df['diagnosis'])

    train_transform, val_transform = get_transforms()
    
    train_dataset = SkinLesionDataset(train_df, transform=train_transform, clinical_features=clinical_features)
    val_dataset = SkinLesionDataset(val_df, transform=val_transform, clinical_features=clinical_features)
    
    train_dataloader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
    val_dataloader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)
    
    # --- Model, Loss, and Optimizer Setup ---
    clinical_feature_dim = len(clinical_features)
    model = MultimodalClassifier(NUM_CLASSES, clinical_feature_dim).to(device)

    # Use the calculated class weights here!
    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # --- Training Loop ---
    best_val_loss = float('inf')
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}

    for epoch in range(NUM_EPOCHS):
        model.train()
        running_loss = 0.0
        correct_train = 0
        total_train = 0
        
        for images, clinical_data, labels in tqdm(train_dataloader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS} (Train)"):
            images, clinical_data, labels = images.to(device), clinical_data.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images, clinical_data)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs.data, 1)
            total_train += labels.size(0)
            correct_train += (predicted == labels).sum().item()
        
        epoch_train_loss = running_loss / len(train_dataset)
        epoch_train_acc = correct_train / total_train
        
        # --- Validation Loop ---
        model.eval()
        running_val_loss = 0.0
        correct_val = 0
        total_val = 0
        
        with torch.no_grad():
            for images, clinical_data, labels in tqdm(val_dataloader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS} (Val)"):
                images, clinical_data, labels = images.to(device), clinical_data.to(device), labels.to(device)
                
                outputs = model(images, clinical_data)
                loss = criterion(outputs, labels)
                
                running_val_loss += loss.item() * images.size(0)
                _, predicted = torch.max(outputs.data, 1)
                total_val += labels.size(0)
                correct_val += (predicted == labels).sum().item()
                
        epoch_val_loss = running_val_loss / len(val_dataset)
        epoch_val_acc = correct_val / total_val
        
        history['train_loss'].append(epoch_train_loss)
        history['train_acc'].append(epoch_train_acc)
        history['val_loss'].append(epoch_val_loss)
        history['val_acc'].append(epoch_val_acc)
        
        print(f"Epoch {epoch+1}/{NUM_EPOCHS} - Train loss: {epoch_train_loss:.4f}, Train acc: {epoch_train_acc:.4f}, "
              f"Val loss: {epoch_val_loss:.4f}, Val acc: {epoch_val_acc:.4f}")
        
        # Save the best model based on validation loss
        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
            print(f"Model saved to {MODEL_SAVE_PATH}")

    print("Training finished.")

    # Plot metrics
    os.makedirs(os.path.dirname(PLOTS_SAVE_PATH), exist_ok=True)
    plot_metrics(history, PLOTS_SAVE_PATH)
    plt.show()

if __name__ == "__main__":
    train_model()