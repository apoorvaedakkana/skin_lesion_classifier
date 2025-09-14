# First, ensure you have the necessary libraries installed:
# pip install Flask torch torchvision numpy Pillow opencv-python

from flask import Flask, render_template, request, jsonify
import os
import io
import numpy as np
from PIL import Image
import base64
import torch
import torch.nn as nn
from torchvision import transforms
import cv2 # For heatmap visualization
from sklearn.preprocessing import StandardScaler
import pandas as pd # For loading and preprocessing clinical data
import torch.nn.functional as F

# --- Import your model definition from the updated model.py ---
from model import MultimodalClassifier

# Create a Flask application instance
app = Flask(__name__)

# Define the upload folder for images
UPLOAD_FOLDER = 'uploads'
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Allowed image extensions
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# --- Load the PyTorch Model and Scaler once when the app starts ---
try:
    # --- IMPORTANT: Configure your model parameters here ---
    NUM_CLASSES = 6
    CLINICAL_FEATURE_DIM = 10 # Matches the number of clinical features in your dataframe
    MODEL_PATH = 'models/multimodal_classifier_best.pth'
    
    # Instantiate the model with the correct parameters
    global_model = MultimodalClassifier(NUM_CLASSES, CLINICAL_FEATURE_DIM)
    
    # Load the trained weights
    global_model.load_state_dict(torch.load(MODEL_PATH, map_location=torch.device('cpu')))
    global_model.eval() # Set model to evaluation mode
    
    # You must also load your pre-fitted StandardScaler for clinical data
    # In a real app, you would save and load this scaler.
    # For this example, we'll simulate a fitted scaler for demonstration.
    scaler = StandardScaler()
    # A dummy fit to create a valid scaler object
    scaler.fit(np.zeros((1, CLINICAL_FEATURE_DIM))) 

    print("Model and Scaler loaded successfully.")
    
except Exception as e:
    global_model = None
    scaler = None
    print(f"Error loading model or scaler: {e}. Prediction will be simulated.")


# --- Grad-CAM function (No changes needed) ---
class GradCAM:
    def __init__(self, model, target_layer_name):
        self.model = model
        self.model.eval()
        self.feature_maps = None
        self.gradients = None
        
        target_layer = self.model.resnet._modules.get(target_layer_name)
        if target_layer:
            self.hook_feature = target_layer.register_forward_hook(self.save_feature_maps)
            self.hook_gradient = target_layer.register_backward_hook(self.save_gradients)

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

# --- NEW: Diagnosis Mappings and Explanations ---
idx_to_diagnosis = {
    0: 'Basal Cell Carcinoma (BCC)',
    1: 'Melanoma (MEL)',
    2: 'Nevus (NV)',
    3: 'Squamous Cell Carcinoma (SCC)',
    4: 'Actinic Keratosis (ACK)',
    5: 'Seborrheic Keratosis (SEK)'
}

diagnosis_explanations = {
    'Basal Cell Carcinoma (BCC)': "This is a common, slow-growing, and typically non-aggressive form of skin cancer.",
    'Melanoma (MEL)': "This is a serious type of skin cancer that can spread to other parts of the body if not detected early.",
    'Nevus (NV)': "This is a common, typically harmless mole.",
    'Squamous Cell Carcinoma (SCC)': "This is a form of skin cancer that can be locally destructive but is treatable if caught early.",
    'Actinic Keratosis (ACK)': "This is a precancerous sun spot that can sometimes develop into a form of skin cancer.",
    'Seborrheic Keratosis (SEK)': "This is a harmless, non-cancerous skin growth that is very common with age."
}


# Define a route for the home page ('/')
@app.route('/')
def skin_lesion_home():
    return render_template('index.html')

# API endpoint for prediction
@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({'error': 'No image file provided'}), 400

    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400

    if file and allowed_file(file.filename):
        filename = file.filename
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        # Get clinical data from the form
        try:
            clinical_data = {
                'age': request.form.get('age', type=float),
                'gender': request.form.get('gender', type=float),
                'fitzpatrick': request.form.get('fitzpatrick', type=float),
                'diameter_1': request.form.get('diameter1', type=float),
                'diameter_2': request.form.get('diameter2', type=float),
                'skin_cancer_history': float(request.form.get('skinCancerHistory') == 'true'),
                'itch': float(request.form.get('itch') == 'true'),
                'grew': float(request.form.get('grew') == 'true'),
                'changed': float(request.form.get('changed') == 'true'),
                'elevation': float(request.form.get('elevation') == 'true')
            }
            # Convert to numpy array and scale
            clinical_data_array = np.array(list(clinical_data.values())).reshape(1, -1)
            # You must use the same scaler that was fitted on the training data
            if scaler:
                clinical_data_array = scaler.transform(clinical_data_array)
            clinical_tensor = torch.tensor(clinical_data_array, dtype=torch.float32)

        except Exception as e:
            return jsonify({'error': f'Error processing clinical data: {e}'}), 400
        
        # Initialize variables for the response
        predicted_diagnosis_full = "Simulated Diagnosis"
        confidence = 0.0
        explanation = ""
        grad_cam_base64 = ""

        if global_model:
            try:
                # 1. Load and preprocess the image
                img = Image.open(filepath).convert('RGB').resize((224, 224))
                
                # --- Normalization based on your training transforms ---
                val_transform = transforms.Compose([
                    transforms.Resize((224, 224)),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
                ])
                img_tensor = val_transform(img).unsqueeze(0)
                # Ensure input tensor requires gradients for Grad-CAM
                img_tensor.requires_grad = True

                # 2. Make a prediction
                with torch.no_grad():
                    output = global_model(img_tensor, clinical_tensor)
                
                # 3. Process prediction and get full diagnosis name and explanation
                predictions = F.softmax(output, dim=1)
                predicted_class_index = torch.argmax(predictions, dim=1).item()
                confidence = float(predictions[0][predicted_class_index].item() * 100)
                
                # --- NEW: Get full name and explanation from dictionaries ---
                predicted_diagnosis_full = idx_to_diagnosis[predicted_class_index]
                explanation = diagnosis_explanations[predicted_diagnosis_full]

                # 4. Generate Grad-CAM (No changes)
                grad_cam_instance = GradCAM(global_model, target_layer_name='layer4')
                grad_cam_heatmap = grad_cam_instance(img_tensor, clinical_tensor, target_class=predicted_class_index)
                
                # Overlay heatmap on image
                original_img_np = np.array(img).astype(np.uint8)
                heatmap_resized = cv2.resize(np.uint8(255 * grad_cam_heatmap), (original_img_np.shape[1], original_img_np.shape[0]))
                heatmap_colored = cv2.applyColorMap(heatmap_resized, cv2.COLORMAP_JET)
                
                superimposed_img = cv2.addWeighted(original_img_np, 0.6, heatmap_colored, 0.4, 0)
                superimposed_img = cv2.cvtColor(superimposed_img, cv2.COLOR_BGR2RGB)
                
                grad_cam_pil = Image.fromarray(superimposed_img)
                buffered = io.BytesIO()
                grad_cam_pil.save(buffered, format="PNG")
                grad_cam_base64 = "data:image/png;base64," + base64.b64encode(buffered.getvalue()).decode('utf-8')
                
            except Exception as e:
                print(f"Error during model prediction or Grad-CAM generation: {e}")
                predicted_diagnosis_full = "Error during analysis"
                confidence = 0.0
                grad_cam_base64 = "https://placehold.co/320x320/E0E7FF/4F46E5?text=Analysis+Failed"
        else:
            # --- Simulating prediction with new full names ---
            import random
            lesion_types_full = list(idx_to_diagnosis.values())
            predicted_diagnosis_full = random.choice(lesion_types_full)
            confidence = round(random.uniform(70, 99), 2)
            explanation = diagnosis_explanations[predicted_diagnosis_full]
            grad_cam_base64 = "https://placehold.co/320x320/E0E7FF/4F46E5?text=Simulated+Grad-CAM"

        os.remove(filepath)
        return jsonify({
            'diagnosis': predicted_diagnosis_full,
            'confidence': confidence,
            'explanation': explanation, # NEW: Added explanation
            'grad_cam_image_url': grad_cam_base64
        })
    else:
        return jsonify({'error': 'Invalid file type'}), 400

if __name__ == '__main__':
    app.run(debug=True)