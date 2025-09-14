// static/js/script.js

document.addEventListener('DOMContentLoaded', () => {
    const imageUpload = document.getElementById('imageUpload');
    const imagePreview = document.getElementById('imagePreview');
    const predictButton = document.getElementById('predictButton');
    const buttonText = document.getElementById('buttonText');
    const loadingSpinner = document.getElementById('loadingSpinner');
    const resultsSection = document.getElementById('resultsSection');
    const predictedDiagnosis = document.getElementById('predictedDiagnosis');
    const predictionConfidence = document.getElementById('predictionConfidence');
    const gradCamImage = document.getElementById('gradCamImage');

    // Clinical data inputs
    const ageInput = document.getElementById('age');
    const genderInput = document.getElementById('gender');
    const fitzpatrickInput = document.getElementById('fitzpatrick');
    const diameter1Input = document.getElementById('diameter1');
    const diameter2Input = document.getElementById('diameter2');
    const skinCancerHistoryCheckbox = document.getElementById('skinCancerHistory');
    const itchCheckbox = document.getElementById('itch');
    const grewCheckbox = document.getElementById('grew');
    const changedCheckbox = document.getElementById('changed');
    const bleedCheckbox = document.getElementById('bleed');
    const elevationCheckbox = document.getElementById('elevation');

    // Image preview logic
    if (imageUpload) {
        imageUpload.addEventListener('change', (event) => {
            const file = event.target.files[0];
            if (file) {
                const reader = new FileReader();
                reader.onload = (e) => {
                    imagePreview.src = e.target.result;
                    // You might want to remove the placeholder text if the image is loaded
                    // imagePreview.alt = "Uploaded Image";
                };
                reader.readAsDataURL(file);
            } else {
                imagePreview.src = "https://placehold.co/256x256/E0E7FF/4F46E5?text=Image+Preview"; // Reset to placeholder
            }
        });
    }

    // Prediction button click handler
    if (predictButton) {
        predictButton.addEventListener('click', async () => {
            const imageFile = imageUpload.files[0];

            if (!imageFile) {
                // Use a custom modal or message box instead of alert()
                displayMessage('Please upload an image first!', 'error');
                return;
            }

            // Show loading state
            predictButton.disabled = true;
            buttonText.textContent = 'Predicting...';
            loadingSpinner.classList.remove('hidden');
            resultsSection.classList.add('hidden'); // Hide previous results

            const formData = new FormData();
            formData.append('image', imageFile);
            formData.append('age', ageInput.value);
            formData.append('gender', genderInput.value);
            formData.append('fitzpatrick', fitzpatrickInput.value);
            formData.append('diameter1', diameter1Input.value);
            formData.append('diameter2', diameter2Input.value);
            formData.append('skinCancerHistory', skinCancerHistoryCheckbox.checked);
            formData.append('itch', itchCheckbox.checked);
            formData.append('grew', grewCheckbox.checked);
            formData.append('changed', changedCheckbox.checked);
            formData.append('bleed', bleedCheckbox.checked);
            formData.append('elevation', elevationCheckbox.checked);

            try {
                const response = await fetch('/predict', {
                    method: 'POST',
                    body: formData,
                });

                if (!response.ok) {
                    const errorData = await response.json();
                    throw new Error(errorData.error || 'Prediction failed');
                }

                const data = await response.json();

                // Update results section
                predictedDiagnosis.textContent = data.diagnosis;
                predictionConfidence.textContent = data.confidence;
                gradCamImage.src = data.grad_cam_image_url; // Update with actual Grad-CAM image from backend
                resultsSection.classList.remove('hidden');

            } catch (error) {
                console.error('Error during prediction:', error);
                displayMessage(`Error: ${error.message}`, 'error');
                resultsSection.classList.add('hidden'); // Hide results on error
            } finally {
                // Reset loading state
                predictButton.disabled = false;
                buttonText.textContent = 'Predict Lesion';
                loadingSpinner.classList.add('hidden');
            }
        });
    }

    // Function to display messages (instead of alert)
    function displayMessage(message, type = 'info') {
        const messageDiv = document.createElement('div');
        messageDiv.textContent = message;
        messageDiv.className = `p-3 rounded-lg mt-4 text-center ${type === 'error' ? 'bg-red-100 text-red-700' : 'bg-blue-100 text-blue-700'}`;
        
        // Append message below the button or in a dedicated message area
        const container = document.querySelector('.container');
        if (container) {
            const existingMessage = container.querySelector('.temp-message');
            if (existingMessage) {
                existingMessage.remove();
            }
            messageDiv.classList.add('temp-message'); // Add a class to easily find and remove
            container.insertBefore(messageDiv, resultsSection); // Insert before results
            setTimeout(() => messageDiv.remove(), 5000); // Remove after 5 seconds
        }
    }
});
