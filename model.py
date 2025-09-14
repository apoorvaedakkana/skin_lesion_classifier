import torch
import torch.nn as nn
import torchvision.models as models

class MultimodalClassifier(nn.Module):
    """
    Multimodal neural network for skin lesion classification.
    Combines image features (from ResNet-50) and clinical features (from a more complex MLP).
    """
    def __init__(self, num_classes: int, clinical_feature_dim: int):
        """
        Initializes the multimodal classifier.

        Args:
            num_classes (int): The number of output classes for classification.
            clinical_feature_dim (int): The dimensionality of the clinical input features.
        """
        super(MultimodalClassifier, self).__init__()

        # 1. Image Modality (ResNet-50)
        # Load a pre-trained ResNet-50 model 
        # ResNet-50 is a deeper and more powerful CNN compared to ResNet-18.
        self.resnet = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        # Freeze all layers initially to use it as a feature extractor.
        for param in self.resnet.parameters():
            param.requires_grad = False
        # The number of output features from ResNet-50's final layer is 2048.
        self.resnet.fc = nn.Identity()

        # 2. Clinical Modality (More Complex MLP)
        # This deeper network allows for learning more complex patterns from clinical data.
        self.clinical_mlp = nn.Sequential(
            nn.Linear(clinical_feature_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3)
        )

        # 3. Fusion and Classification Layer (More Complex)
        # The fused features are 2048 (from ResNet) + 64 (from MLP) = 2112.
        # This deeper fusion network helps the model learn interactions between modalities.
        self.fusion_fc = nn.Sequential(
            nn.Linear(2048 + 64, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )

    def forward(self, image_data: torch.Tensor, clinical_data: torch.Tensor):
        """
        Forward pass through the multimodal classifier.

        Args:
            image_data (torch.Tensor): Batch of image tensors with shape (N, 3, 224, 224).
            clinical_data (torch.Tensor): Batch of clinical feature tensors with shape (N, clinical_feature_dim).

        Returns:
            torch.Tensor: Logits for each class.
        """
        try:
            # Process image data through ResNet
            image_features = self.resnet(image_data)
            
            # Process clinical data through MLP
            clinical_features = self.clinical_mlp(clinical_data)

            # Concatenate (fuse) the features along the dimension 1
            combined_features = torch.cat((image_features, clinical_features), dim=1)

            # Pass through the fusion and classification layers
            output = self.fusion_fc(combined_features)
            return output
        
        except (RuntimeError, TypeError) as e:
            # This block helps catch common errors related to input data.
            print(f"An error occurred during the forward pass: {e}")
            print(f"Please check the shape and data type of your input tensors.")
            print(f"Expected image data shape: (N, 3, 224, 224), got {image_data.shape} with type {image_data.dtype}")
            print(f"Expected clinical data shape: (N, {self.clinical_mlp[0].in_features}), got {clinical_data.shape} with type {clinical_data.dtype}")
            raise # Re-raise the exception to stop execution and debug

if __name__ == '__main__':
    # Example Usage and self-check:
    num_classes = 6
    clinical_feature_dim = 3 # Example: age, sex, lesion_size

    # Create dummy input tensors
    dummy_image_data = torch.randn(4, 3, 224, 224) 
    dummy_clinical_data = torch.randn(4, clinical_feature_dim) 

    # Instantiate the model
    model = MultimodalClassifier(num_classes, clinical_feature_dim)

    # Perform a forward pass to verify
    output = model(dummy_image_data, dummy_clinical_data)

    print(f"Model output shape: {output.shape}") 
    print("Model architecture:")
    print(model)