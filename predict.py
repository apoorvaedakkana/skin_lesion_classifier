import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
from PIL import Image
import os
import cv2
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
from tqdm import tqdm
from sklearn.model_selection import train_test_split

from model import MultimodalClassifier
from dataset import SkinLesionDataset, get_transforms
from sklearn.preprocessing import StandardScaler

class GradCAM:
    """
    Implements Grad-CAM for visualizing important regions in an image for classification.
    """
    def __init__(self, model, target_layer_name):
        """
        Initializes Grad-CAM.
        """
        self.model = model
        self.model.eval()
        self.feature_maps = None
        self.gradients = None

        # Register hooks to capture feature maps and gradients
        # The layer name 'layer4' is consistent for ResNet-50
        self.hook_feature = model.resnet._modules.get(target_layer_name).register_forward_hook(self.save_feature_maps)
        self.hook_gradient = model.resnet._modules.get(target_layer_name).register_backward_hook(self.save_gradients)

    def save_feature_maps(self, module, input, output):
        self.feature_maps = output

    def save_gradients(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def __call__(self, input_image, clinical_data, target_class=None):
        self.model.zero_grad()
        output = self.model(input_image, clinical_data)
        if target_class is None:
            target_class = output.argmax(dim=1).item()
        
        one_hot = torch.zeros_like(output, device=output.device)
        one_hot[0][target_class] = 1
        output.backward(gradient=one_hot, retain_graph=True)
        
        gradients = self.gradients.cpu().data.numpy()[0]
        feature_maps = self.feature_maps.cpu().data.numpy()[0]
        weights = np.mean(gradients, axis=(1, 2))
        
        cam = np.zeros(feature_maps.shape[1:], dtype=np.float32)
        for i, w in enumerate(weights):
            cam += w * feature_maps[i]
        
        cam = np.maximum(cam, 0)
        cam = cv2.resize(cam, (input_image.shape[3], input_image.shape[2]))
        cam = cam - np.min(cam)
        cam = cam / np.max(cam)
        
        return cam

    def __del__(self):
        if self.hook_feature:
            self.hook_feature.remove()
        if self.hook_gradient:
            self.hook_gradient.remove()


def predict_and_evaluate(model, dataloader, device, grad_cam_target_layer=None, output_dir='predictions'):
    """
    Makes predictions on a dataset and evaluates model performance.
    Optionally generates Grad-CAM heatmaps.
    """
    model.to(device)
    model.eval()

    all_predictions = []
    all_labels = []

    os.makedirs(output_dir, exist_ok=True)

    grad_cam_instance = None
    if grad_cam_target_layer:
        grad_cam_instance = GradCAM(model, grad_cam_target_layer)
        print(f"Grad-CAM initialized with target layer: {grad_cam_target_layer}")

    idx_to_diagnosis = {
        0: 'BCC', 1: 'MEL', 2: 'NV', 3: 'SCC', 4: 'ACK', 5: 'SEK'
    }

    for i, (images, clinical_data, labels) in enumerate(tqdm(dataloader, desc="Predicting")):
        original_image_tensor = images[0].cpu()
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        original_image_np = (original_image_tensor * std + mean).permute(1, 2, 0).numpy()
        original_image_np = np.clip(original_image_np, 0, 1)

        images, clinical_data, labels = images.to(device), clinical_data.to(device), labels.to(device)

        # CRITICAL FIX: The image tensor needs requires_grad=True for the Grad-CAM backward pass
        images.requires_grad_(True) 
        
        outputs = model(images, clinical_data)
        
        # We need to detach for the main prediction metrics to avoid Grad-CAM memory overhead
        with torch.no_grad():
            _, predicted = torch.max(outputs.data, 1)

        all_predictions.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

        if grad_cam_instance and i < 50:
            predicted_class_idx = predicted[0].item()
            true_class_idx = labels[0].item()

            cam = grad_cam_instance(images, clinical_data, target_class=predicted_class_idx)
            
            heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
            heatmap = np.float32(heatmap) / 255
            
            if original_image_np.shape[-1] == 1:
                original_image_np = np.stack([original_image_np]*3, axis=-1)

            blended_image = cv2.addWeighted(
                (original_image_np * 255).astype(np.uint8), 0.5,
                (cv2.resize(heatmap, (original_image_np.shape[1], original_image_np.shape[0])) * 255).astype(np.uint8), 0.5, 0)
            blended_image = cv2.cvtColor(blended_image, cv2.COLOR_BGR2RGB)

            plt.figure(figsize=(8, 4))
            plt.subplot(1, 2, 1)
            plt.imshow(original_image_np)
            plt.title(f"Original (True: {idx_to_diagnosis[true_class_idx]})")
            plt.axis('off')

            plt.subplot(1, 2, 2)
            plt.imshow(blended_image)
            plt.title(f"Grad-CAM (Pred: {idx_to_diagnosis[predicted_class_idx]})")
            plt.axis('off')
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, f"grad_cam_sample_{i}.png"))
            plt.close()

    class_names = [idx_to_diagnosis[i] for i in sorted(idx_to_diagnosis.keys())]
    print("\n--- Classification Report ---")
    print(classification_report(all_labels, all_predictions, target_names=class_names))

    print("\n--- Confusion Matrix ---")
    cm = confusion_matrix(all_labels, all_predictions)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.title('Confusion Matrix')
    plt.savefig(os.path.join(output_dir, 'confusion_matrix.png'))
    plt.show()


if __name__ == '__main__':
    # --- Configuration ---
    DATA_DIR = 'data'
    PART1_IMAGE_DIR = os.path.join(DATA_DIR, 'imgs_part_1')
    PART2_IMAGE_DIR = os.path.join(DATA_DIR, 'imgs_part_2')
    PART3_IMAGE_DIR = os.path.join(DATA_DIR, 'imgs_part_3') # New directory
    METADATA_FILE = os.path.join(DATA_DIR, 'PAD-UFES-20.csv')
    MODEL_LOAD_PATH = 'models/multimodal_classifier_best.pth'
    NUM_CLASSES = 6
    BATCH_SIZE = 1
    GRAD_CAM_TARGET_LAYER = 'layer4' 

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    try:
        df = pd.read_csv(METADATA_FILE)
    except FileNotFoundError:
        print(f"Error: Metadata file not found at {METADATA_FILE}.")
        print("Please ensure the PAD-UFES-20.csv file is in the 'data/' directory.")
        exit()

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
        exit()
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

    _, val_transform = get_transforms()
    dataset = SkinLesionDataset(df, transform=val_transform, clinical_features=clinical_features)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)

    clinical_feature_dim = len(clinical_features)
    model = MultimodalClassifier(NUM_CLASSES, clinical_feature_dim)
    try:
        model.load_state_dict(torch.load(MODEL_LOAD_PATH, map_location=device))
        print(f"Model loaded successfully from {MODEL_LOAD_PATH}")
    except FileNotFoundError:
        print(f"Error: Trained model not found at {MODEL_LOAD_PATH}.")
        exit()

    print("Starting prediction and evaluation...")
    predict_and_evaluate(model, dataloader, device, grad_cam_target_layer=GRAD_CAM_TARGET_LAYER)
    print("Prediction and evaluation finished.")