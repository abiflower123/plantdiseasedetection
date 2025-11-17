"""
Plant Disease Detection System using Custom CNN
A complete deep learning-based system for detecting plant diseases from leaf images
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator, load_img, img_to_array
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.utils import plot_model
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
from PIL import Image
import cv2
import json

# ==================== Configuration ====================
class Config:
    """Configuration parameters for the CNN system"""
    IMG_SIZE = 128  # Image dimensions
    BATCH_SIZE = 32
    EPOCHS = 100
    LEARNING_RATE = 0.001
    MODEL_PATH = 'plant_disease_cnn_model.h5'
    WEIGHTS_PATH = 'plant_disease_cnn_weights.h5'
    HISTORY_PATH = 'training_history.json'
    DATASET_PATH = 'plant_dataset'
    
    # CNN Architecture parameters
    CONV_FILTERS = [32, 64, 128, 256]
    DENSE_UNITS = [512, 256, 128]
    DROPOUT_RATE = 0.5

# ==================== Data Preprocessing ====================
class DataPreprocessor:
    """Handle data loading, augmentation and preprocessing"""
    
    def __init__(self, config):
        self.config = config
        
        # Training data augmentation
        self.train_datagen = ImageDataGenerator(
            rescale=1./255,
            rotation_range=30,
            width_shift_range=0.3,
            height_shift_range=0.3,
            shear_range=0.3,
            zoom_range=0.3,
            horizontal_flip=True,
            vertical_flip=True,
            brightness_range=[0.8, 1.2],
            fill_mode='nearest'
        )
        
        # Validation and test data (only rescaling)
        self.val_test_datagen = ImageDataGenerator(rescale=1./255)
    
    def load_dataset(self):
        """Load training, validation, and test datasets"""
        print("[INFO] Loading datasets...")
        
        train_dir = os.path.join(self.config.DATASET_PATH, 'train')
        val_dir = os.path.join(self.config.DATASET_PATH, 'validation')
        test_dir = os.path.join(self.config.DATASET_PATH, 'test')
        
        # Training data
        train_generator = self.train_datagen.flow_from_directory(
            train_dir,
            target_size=(self.config.IMG_SIZE, self.config.IMG_SIZE),
            batch_size=self.config.BATCH_SIZE,
            class_mode='categorical',
            shuffle=True
        )
        
        # Validation data
        val_generator = self.val_test_datagen.flow_from_directory(
            val_dir,
            target_size=(self.config.IMG_SIZE, self.config.IMG_SIZE),
            batch_size=self.config.BATCH_SIZE,
            class_mode='categorical',
            shuffle=False
        )
        
        # Test data
        test_generator = self.val_test_datagen.flow_from_directory(
            test_dir,
            target_size=(self.config.IMG_SIZE, self.config.IMG_SIZE),
            batch_size=self.config.BATCH_SIZE,
            class_mode='categorical',
            shuffle=False
        )
        
        print(f"[INFO] Training samples: {train_generator.samples}")
        print(f"[INFO] Validation samples: {val_generator.samples}")
        print(f"[INFO] Test samples: {test_generator.samples}")
        print(f"[INFO] Number of classes: {len(train_generator.class_indices)}")
        print(f"[INFO] Classes: {list(train_generator.class_indices.keys())}")
        
        return train_generator, val_generator, test_generator
    
    def visualize_samples(self, generator, num_samples=9):
        """Visualize sample images from the dataset"""
        fig, axes = plt.subplots(3, 3, figsize=(12, 12))
        axes = axes.ravel()
        
        batch_images, batch_labels = next(generator)
        class_names = list(generator.class_indices.keys())
        
        for i in range(min(num_samples, len(batch_images))):
            axes[i].imshow(batch_images[i])
            label_idx = np.argmax(batch_labels[i])
            axes[i].set_title(f'{class_names[label_idx]}')
            axes[i].axis('off')
        
        plt.tight_layout()
        plt.savefig('sample_images.png')
        plt.show()

# ==================== Custom CNN Model ====================
class CustomCNNModel:
    """Custom CNN architecture for plant disease detection"""
    
    def __init__(self, config, num_classes):
        self.config = config
        self.num_classes = num_classes
        self.model = None
    
    def build_model(self):
        """Build custom CNN model from scratch"""
        print("[INFO] Building Custom CNN model...")
        
        model = models.Sequential([
            # Input layer
            layers.Input(shape=(self.config.IMG_SIZE, self.config.IMG_SIZE, 3)),
            
            # First Convolutional Block
            layers.Conv2D(32, (3, 3), padding='same', activation='relu'),
            layers.BatchNormalization(),
            layers.Conv2D(32, (3, 3), padding='same', activation='relu'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Second Convolutional Block
            layers.Conv2D(64, (3, 3), padding='same', activation='relu'),
            layers.BatchNormalization(),
            layers.Conv2D(64, (3, 3), padding='same', activation='relu'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Third Convolutional Block
            layers.Conv2D(128, (3, 3), padding='same', activation='relu'),
            layers.BatchNormalization(),
            layers.Conv2D(128, (3, 3), padding='same', activation='relu'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Fourth Convolutional Block
            layers.Conv2D(256, (3, 3), padding='same', activation='relu'),
            layers.BatchNormalization(),
            layers.Conv2D(256, (3, 3), padding='same', activation='relu'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Fifth Convolutional Block
            layers.Conv2D(512, (3, 3), padding='same', activation='relu'),
            layers.BatchNormalization(),
            layers.Conv2D(512, (3, 3), padding='same', activation='relu'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Flatten and Dense Layers
            layers.Flatten(),
            
            # First Dense Block
            layers.Dense(512, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            
            # Second Dense Block
            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            
            # Third Dense Block
            layers.Dense(128, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            
            # Output Layer
            layers.Dense(self.num_classes, activation='softmax')
        ])
        
        # Compile the model
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.config.LEARNING_RATE),
            loss='categorical_crossentropy',
            metrics=['accuracy', keras.metrics.Precision(), keras.metrics.Recall()]
        )
        
        self.model = model
        return model
    
    def build_lightweight_model(self):
        """Build a lighter CNN model for faster training"""
        print("[INFO] Building Lightweight CNN model...")
        
        model = models.Sequential([
            # Input
            layers.Input(shape=(self.config.IMG_SIZE, self.config.IMG_SIZE, 3)),
            
            # Block 1
            layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
            layers.MaxPooling2D((2, 2)),
            layers.BatchNormalization(),
            
            # Block 2
            layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
            layers.MaxPooling2D((2, 2)),
            layers.BatchNormalization(),
            
            # Block 3
            layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
            layers.MaxPooling2D((2, 2)),
            layers.BatchNormalization(),
            
            # Block 4
            layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
            layers.MaxPooling2D((2, 2)),
            layers.BatchNormalization(),
            
            # Dense layers
            layers.Flatten(),
            layers.Dense(512, activation='relu'),
            layers.Dropout(0.5),
            layers.Dense(256, activation='relu'),
            layers.Dropout(0.3),
            layers.Dense(self.num_classes, activation='softmax')
        ])
        
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.config.LEARNING_RATE),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        self.model = model
        return model

# ==================== Model Training ====================
class CNNTrainer:
    """Train and evaluate the CNN model"""
    
    def __init__(self, model, config):
        self.model = model
        self.config = config
        self.history = None
    
    def get_callbacks(self):
        """Define training callbacks"""
        callbacks = [
            EarlyStopping(
                monitor='val_loss',
                patience=15,
                restore_best_weights=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.3,
                patience=5,
                min_lr=1e-7,
                verbose=1
            ),
            ModelCheckpoint(
                self.config.MODEL_PATH,
                monitor='val_accuracy',
                save_best_only=True,
                mode='max',
                verbose=1
            )
        ]
        return callbacks
    
    def train(self, train_generator, val_generator):
        """Train the CNN model"""
        print("\n[INFO] Starting training...")
        print(f"[INFO] Epochs: {self.config.EPOCHS}")
        print(f"[INFO] Batch size: {self.config.BATCH_SIZE}")
        print(f"[INFO] Learning rate: {self.config.LEARNING_RATE}")
        
        # Train the model
        self.history = self.model.fit(
            train_generator,
            validation_data=val_generator,
            epochs=self.config.EPOCHS,
            callbacks=self.get_callbacks(),
            verbose=1
        )
        
        # Save training history
        self.save_history()
        
        print("\n[INFO] Training completed!")
        return self.history
    
    def save_history(self):
        """Save training history to JSON file"""
        history_dict = {
            'accuracy': [float(x) for x in self.history.history['accuracy']],
            'val_accuracy': [float(x) for x in self.history.history['val_accuracy']],
            'loss': [float(x) for x in self.history.history['loss']],
            'val_loss': [float(x) for x in self.history.history['val_loss']]
        }
        
        with open(self.config.HISTORY_PATH, 'w') as f:
            json.dump(history_dict, f)
    
    def plot_training_curves(self):
        """Plot training and validation metrics"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        epochs = range(1, len(self.history.history['accuracy']) + 1)
        
        # Plot accuracy
        axes[0, 0].plot(epochs, self.history.history['accuracy'], 'b-', label='Training Accuracy', linewidth=2)
        axes[0, 0].plot(epochs, self.history.history['val_accuracy'], 'r-', label='Validation Accuracy', linewidth=2)
        axes[0, 0].set_title('Model Accuracy Over Epochs', fontsize=14, fontweight='bold')
        axes[0, 0].set_xlabel('Epoch', fontsize=12)
        axes[0, 0].set_ylabel('Accuracy', fontsize=12)
        axes[0, 0].legend(fontsize=10)
        axes[0, 0].grid(True, alpha=0.3)
        
        # Plot loss
        axes[0, 1].plot(epochs, self.history.history['loss'], 'b-', label='Training Loss', linewidth=2)
        axes[0, 1].plot(epochs, self.history.history['val_loss'], 'r-', label='Validation Loss', linewidth=2)
        axes[0, 1].set_title('Model Loss Over Epochs', fontsize=14, fontweight='bold')
        axes[0, 1].set_xlabel('Epoch', fontsize=12)
        axes[0, 1].set_ylabel('Loss', fontsize=12)
        axes[0, 1].legend(fontsize=10)
        axes[0, 1].grid(True, alpha=0.3)
        
        # Plot accuracy comparison
        axes[1, 0].bar(['Training', 'Validation'], 
                      [self.history.history['accuracy'][-1], 
                       self.history.history['val_accuracy'][-1]],
                      color=['blue', 'red'], alpha=0.7)
        axes[1, 0].set_title('Final Accuracy Comparison', fontsize=14, fontweight='bold')
        axes[1, 0].set_ylabel('Accuracy', fontsize=12)
        axes[1, 0].set_ylim([0, 1])
        for i, v in enumerate([self.history.history['accuracy'][-1], 
                               self.history.history['val_accuracy'][-1]]):
            axes[1, 0].text(i, v + 0.02, f'{v:.4f}', ha='center', fontweight='bold')
        
        # Plot loss comparison
        axes[1, 1].bar(['Training', 'Validation'], 
                      [self.history.history['loss'][-1], 
                       self.history.history['val_loss'][-1]],
                      color=['blue', 'red'], alpha=0.7)
        axes[1, 1].set_title('Final Loss Comparison', fontsize=14, fontweight='bold')
        axes[1, 1].set_ylabel('Loss', fontsize=12)
        for i, v in enumerate([self.history.history['loss'][-1], 
                               self.history.history['val_loss'][-1]]):
            axes[1, 1].text(i, v + 0.02, f'{v:.4f}', ha='center', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig('training_curves.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def evaluate(self, test_generator):
        """Evaluate model on test dataset"""
        print("\n[INFO] Evaluating model on test data...")
        
        # Get predictions
        test_generator.reset()
        y_pred_probs = self.model.predict(test_generator, verbose=1)
        y_pred = np.argmax(y_pred_probs, axis=1)
        y_true = test_generator.classes
        
        # Get class names
        class_names = list(test_generator.class_indices.keys())
        
        # Calculate metrics
        test_loss, test_accuracy = self.model.evaluate(test_generator, verbose=0)
        
        print("\n" + "="*60)
        print("TEST RESULTS")
        print("="*60)
        print(f"Test Loss: {test_loss:.4f}")
        print(f"Test Accuracy: {test_accuracy*100:.2f}%")
        print("="*60)
        
        # Classification report
        print("\nClassification Report:")
        print(classification_report(y_true, y_pred, target_names=class_names, digits=4))
        
        # Confusion matrix
        self.plot_confusion_matrix(y_true, y_pred, class_names)
        
        return test_accuracy
    
    def plot_confusion_matrix(self, y_true, y_pred, class_names):
        """Plot confusion matrix"""
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(12, 10))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=class_names, yticklabels=class_names,
                    cbar_kws={'label': 'Number of Predictions'})
        plt.title('Confusion Matrix', fontsize=16, fontweight='bold', pad=20)
        plt.ylabel('True Label', fontsize=12)
        plt.xlabel('Predicted Label', fontsize=12)
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.show()

# ==================== Disease Prediction ====================
class PlantDiseasePredictor:
    """Make predictions on new plant images"""
    
    def __init__(self, model_path, class_names, img_size=128):
        print("[INFO] Loading trained model...")
        self.model = keras.models.load_model(model_path)
        self.class_names = class_names
        self.img_size = img_size
        print("[INFO] Model loaded successfully!")
    
    def preprocess_image(self, image_path):
        """Preprocess image for prediction"""
        # Load and resize image
        img = load_img(image_path, target_size=(self.img_size, self.img_size))
        img_array = img_to_array(img)
        img_array = img_array / 255.0  # Normalize
        img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension
        
        return img_array, img
    
    def predict_disease(self, image_path):
        """Predict disease from image"""
        img_array, original_img = self.preprocess_image(image_path)
        
        # Make prediction
        predictions = self.model.predict(img_array, verbose=0)[0]
        predicted_idx = np.argmax(predictions)
        predicted_class = self.class_names[predicted_idx]
        confidence = predictions[predicted_idx] * 100
        
        return predicted_class, confidence, predictions
    
    def predict_with_visualization(self, image_path, top_k=5):
        """Predict and visualize results"""
        predicted_class, confidence, all_predictions = self.predict_disease(image_path)
        
        # Create visualization
        fig = plt.figure(figsize=(16, 6))
        
        # Original image
        ax1 = plt.subplot(1, 3, 1)
        img = Image.open(image_path)
        ax1.imshow(img)
        ax1.axis('off')
        ax1.set_title('Input Image', fontsize=14, fontweight='bold', pad=10)
        
        # Prediction result
        ax2 = plt.subplot(1, 3, 2)
        ax2.imshow(img)
        ax2.axis('off')
        result_text = f'Predicted: {predicted_class}\n\nConfidence: {confidence:.2f}%'
        color = 'green' if confidence > 80 else 'orange' if confidence > 60 else 'red'
        ax2.set_title(result_text, fontsize=14, fontweight='bold', 
                     color=color, pad=10)
        
        # Top-K predictions bar chart
        ax3 = plt.subplot(1, 3, 3)
        top_k_idx = np.argsort(all_predictions)[-top_k:][::-1]
        top_k_classes = [self.class_names[i] for i in top_k_idx]
        top_k_probs = [all_predictions[i] * 100 for i in top_k_idx]
        
        colors = ['green' if i == 0 else 'skyblue' for i in range(top_k)]
        bars = ax3.barh(range(top_k), top_k_probs, color=colors, alpha=0.8)
        ax3.set_yticks(range(top_k))
        ax3.set_yticklabels(top_k_classes, fontsize=10)
        ax3.set_xlabel('Confidence (%)', fontsize=11)
        ax3.set_title(f'Top {top_k} Predictions', fontsize=14, fontweight='bold', pad=10)
        ax3.set_xlim(0, 100)
        ax3.grid(axis='x', alpha=0.3)
        
        # Add percentage labels on bars
        for i, (bar, prob) in enumerate(zip(bars, top_k_probs)):
            ax3.text(prob + 1, i, f'{prob:.2f}%', 
                    va='center', fontsize=9, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig('prediction_result.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return predicted_class, confidence
    
    def batch_predict(self, image_folder):
        """Predict diseases for multiple images in a folder"""
        image_files = [f for f in os.listdir(image_folder) 
                      if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        
        results = []
        for img_file in image_files:
            img_path = os.path.join(image_folder, img_file)
            predicted_class, confidence, _ = self.predict_disease(img_path)
            results.append({
                'image': img_file,
                'predicted_class': predicted_class,
                'confidence': confidence
            })
            print(f"{img_file}: {predicted_class} ({confidence:.2f}%)")
        
        return results

# ==================== Disease Information System ====================
class DiseaseInformation:
    """Database of plant diseases with treatment information"""
    
    DISEASE_DB = {
        'Tomato_Early_Blight': {
            'scientific_name': 'Alternaria solani',
            'description': 'Fungal disease causing dark spots with concentric rings on lower leaves',
            'symptoms': ['Dark brown spots with concentric rings', 'Yellowing of leaves', 'Leaf drop'],
            'causes': ['High humidity', 'Warm temperatures (24-29°C)', 'Poor air circulation'],
            'treatment': [
                'Remove and destroy infected leaves',
                'Apply copper-based fungicides',
                'Use chlorothalonil or mancozeb fungicides',
                'Improve air circulation'
            ],
            'prevention': [
                'Crop rotation (3-4 years)',
                'Use disease-resistant varieties',
                'Avoid overhead irrigation',
                'Mulch around plants',
                'Proper plant spacing'
            ],
            'severity': 'Moderate to High'
        },
        'Tomato_Late_Blight': {
            'scientific_name': 'Phytophthora infestans',
            'description': 'Serious fungal disease causing rapid plant death',
            'symptoms': ['Water-soaked lesions on leaves', 'White fungal growth', 'Brown fruit rot'],
            'causes': ['Cool, wet weather', 'High humidity', 'Infected plant material'],
            'treatment': [
                'Apply copper-based fungicides immediately',
                'Remove and destroy all infected plants',
                'Use systemic fungicides like metalaxyl'
            ],
            'prevention': [
                'Use certified disease-free seeds',
                'Ensure good drainage',
                'Avoid working with wet plants',
                'Space plants adequately'
            ],
            'severity': 'Very High'
        },
        'Healthy': {
            'description': 'Plant is healthy with no visible disease symptoms',
            'recommendations': [
                'Continue regular watering schedule',
                'Maintain proper fertilization',
                'Monitor regularly for early disease signs',
                'Ensure adequate sunlight and air circulation'
            ]
        }
    }
    
    @staticmethod
    def get_disease_info(disease_name):
        """Retrieve information about a specific disease"""
        return DiseaseInformation.DISEASE_DB.get(
            disease_name,
            {
                'description': 'Disease information not available in database',
                'treatment': ['Consult with local agricultural extension service'],
                'prevention': ['Follow general plant care best practices']
            }
        )
    
    @staticmethod
    def display_info(disease_name):
        """Display formatted disease information"""
        info = DiseaseInformation.get_disease_info(disease_name)
        
        print("\n" + "="*70)
        print(f"DISEASE INFORMATION: {disease_name}")
        print("="*70)
        
        if 'scientific_name' in info:
            print(f"\nScientific Name: {info['scientific_name']}")
        
        print(f"\nDescription: {info['description']}")
        
        if 'symptoms' in info:
            print("\nSymptoms:")
            for symptom in info['symptoms']:
                print(f"  • {symptom}")
        
        if 'causes' in info:
            print("\nCauses:")
            for cause in info['causes']:
                print(f"  • {cause}")
        
        if 'treatment' in info:
            print("\nTreatment:")
            for treatment in info['treatment']:
                print(f"  • {treatment}")
        
        if 'prevention' in info:
            print("\nPrevention:")
            for prevention in info['prevention']:
                print(f"  • {prevention}")
        
        if 'severity' in info:
            print(f"\nSeverity Level: {info['severity']}")
        
        if 'recommendations' in info:
            print("\nRecommendations:")
            for rec in info['recommendations']:
                print(f"  • {rec}")
        
        print("="*70)

# ==================== Main Application ====================
def main():
    """Main application entry point"""
    
    print("\n" + "="*70)
    print(" "*15 + "PLANT DISEASE DETECTION SYSTEM")
    print(" "*20 + "Using Custom CNN")
    print("="*70)
    
    config = Config()
    
    print("\n📋 SELECT MODE:")
    print("  1️⃣  Train a new CNN model")
    print("  2️⃣  Predict disease from image")
    print("  3️⃣  Evaluate existing model")
    print("  4️⃣  Batch prediction on multiple images")
    print("  5️⃣  View model architecture")
    
    choice = input("\n👉 Enter your choice (1-5): ").strip()
    
    if choice == '1':
        # TRAINING MODE
        print("\n" + "="*70)
        print("TRAINING MODE")
        print("="*70)
        
        # Load data
        preprocessor = DataPreprocessor(config)
        train_gen, val_gen, test_gen = preprocessor.load_dataset()
        
        # Visualize samples
        print("\n[INFO] Visualizing sample images...")
        preprocessor.visualize_samples(train_gen)
        
        # Build model
        num_classes = len(train_gen.class_indices)
        cnn_model = CustomCNNModel(config, num_classes)
        
        model_type = input("\n👉 Choose model type (1: Full CNN, 2: Lightweight): ").strip()
        if model_type == '2':
            model = cnn_model.build_lightweight_model()
        else:
            model = cnn_model.build_model()
        
        print("\n[INFO] Model Summary:")
        model.summary()
        
        # Save model architecture diagram
        plot_model(model, to_file='model_architecture.png', 
                  show_shapes=True, show_layer_names=True)
        print("[INFO] Model architecture saved to 'model_architecture.png'")
        
        # Train model
        trainer = CNNTrainer(model, config)
        history = trainer.train(train_gen, val_gen)
        
        # Plot training curves
        print("\n[INFO] Plotting training curves...")
        trainer.plot_training_curves()
        
        # Evaluate on test data
        test_accuracy = trainer.evaluate(test_gen)
        
        print(f"\n✅ Training completed! Model saved to '{config.MODEL_PATH}'")
        print(f"📊 Final Test Accuracy: {test_accuracy*100:.2f}%")
        
    elif choice == '2':
        # PREDICTION MODE
        print("\n" + "="*70)
        print("PREDICTION MODE")
        print("="*70)
        
        # Load class names (update with your actual classes)
        class_names = ['Class_0', 'Class_1', 'Class_2']  # REPLACE WITH YOUR CLASSES
        
        if os.path.exists(config.MODEL_PATH):
            predictor = PlantDiseasePredictor(config.MODEL_PATH, class_names, config.IMG_SIZE)
            
            image_path = input("\n👉 Enter path to plant leaf image: ").strip()
            
            if os.path.exists(image_path):
                print("\n[INFO] Analyzing image...")
                disease, confidence = predictor.predict_with_visualization(image_path)
                
                print("\n" + "="*70)
                print("PREDICTION RESULT")
                print("="*70)
                print(f"🔍 Predicted Disease: {disease}")
                print(f"📊 Confidence: {confidence:.2f}%")
                print("="*70)
                
                # Display disease information
                DiseaseInformation.display_info(disease)
            else:
                print("❌ [ERROR] Image file not found!")
        else:
            print(f"❌ [ERROR] Model file '{config.MODEL_PATH}' not found!")
            print("Please train a model first (Option 1)")
    
    elif choice == '3':
        # EVALUATION MODE
        print("\n" + "="*70)
        print("EVALUATION MODE")
        print("="*70)
        
        if os.path.exists(config.MODEL_PATH):
            # Load data
            preprocessor = DataPreprocessor(config)
            _, _, test_gen = preprocessor.load_dataset()
            
            # Load model
            print("\n[INFO] Loading trained model...")
            model = keras.models.load_model(config.MODEL_PATH)
            
            # Evaluate
            trainer = CNNTrainer(model, config)
            test_accuracy = trainer.evaluate(test_gen)
            
            print(f"\n✅ Evaluation completed!")
            print(f"📊 Test Accuracy: {test_accuracy*100:.2f}%")
        else:
            print(f"❌ [ERROR] Model file '{config.MODEL_PATH}' not found!")
            print("Please train a model first (Option 1)")
    
    elif choice == '4':
        # BATCH PREDICTION MODE
        print("\n" + "="*70)
        print("BATCH PREDICTION MODE")
        print("="*70)
        
        # Load class names (update with your actual classes)
        class_names = ['Class_0', 'Class_1', 'Class_2']  # REPLACE WITH YOUR CLASSES
        
        if os.path.exists(config.MODEL_PATH):
            predictor = PlantDiseasePredictor(config.MODEL_PATH, class_names, config.IMG_SIZE)
            
            folder_path = input("\n👉 Enter folder path containing images: ").strip()
            
            if os.path.exists(folder_path):
                print("\n[INFO] Processing images...")
                results = predictor.batch_predict(folder_path)
                
                print("\n" + "="*70)
                print("BATCH PREDICTION RESULTS")
                print("="*70)
                print(f"Total images processed: {len(results)}")
                print("\nSummary:")
                
                # Create summary
                disease_counts = {}
                for result in results:
                    disease = result['predicted_class']
                    disease_counts[disease] = disease_counts.get(disease, 0) + 1
                
                for disease, count in disease_counts.items():
                    print(f"  • {disease}: {count} images")
                print("="*70)
            else:
                print("❌ [ERROR] Folder not found!")
        else:
            print(f"❌ [ERROR] Model file '{config.MODEL_PATH}' not found!")
            print("Please train a model first (Option 1)")
    
    elif choice == '5':
        # VIEW MODEL ARCHITECTURE
        print("\n" + "="*70)
        print("MODEL ARCHITECTURE")
        print("="*70)
        
        if os.path.exists(config.MODEL_PATH):
            print("\n[INFO] Loading model...")
            model = keras.models.load_model(config.MODEL_PATH)
            
            print("\n[INFO] Model Summary:")
            model.summary()
            
            # Save architecture diagram
            plot_model(model, to_file='model_architecture_view.png', 
                      show_shapes=True, show_layer_names=True, 
                      show_layer_activations=True)
            print("\n✅ Model architecture diagram saved to 'model_architecture_view.png'")
            
            # Display model parameters
            total_params = model.count_params()
            print(f"\n📊 Total Parameters: {total_params:,}")
            print(f"📊 Model Input Shape: {model.input_shape}")
            print(f"📊 Model Output Shape: {model.output_shape}")
        else:
            print(f"❌ [ERROR] Model file '{config.MODEL_PATH}' not found!")
            print("Please train a model first (Option 1)")
    
    else:
        print("❌ [ERROR] Invalid choice! Please select 1-5.")
    
    print("\n" + "="*70)
    print("Thank you for using Plant Disease Detection System!")
    print("="*70 + "\n")


# ==================== Additional Utilities ====================
class ModelAnalyzer:
    """Analyze and visualize CNN model performance"""
    
    @staticmethod
    def plot_feature_maps(model, image_path, layer_names=None):
        """Visualize feature maps from intermediate layers"""
        # Load and preprocess image
        img = load_img(image_path, target_size=(128, 128))
        img_array = img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0) / 255.0
        
        # Get layer outputs
        if layer_names is None:
            layer_names = [layer.name for layer in model.layers 
                          if 'conv' in layer.name][:8]
        
        layer_outputs = [model.get_layer(name).output for name in layer_names]
        activation_model = models.Model(inputs=model.input, outputs=layer_outputs)
        activations = activation_model.predict(img_array)
        
        # Plot feature maps
        images_per_row = 8
        for layer_name, layer_activation in zip(layer_names, activations):
            n_features = layer_activation.shape[-1]
            n_rows = n_features // images_per_row + (1 if n_features % images_per_row else 0)
            
            fig, axes = plt.subplots(n_rows, images_per_row, figsize=(16, 2*n_rows))
            fig.suptitle(f'Feature Maps: {layer_name}', fontsize=16, fontweight='bold')
            
            for i in range(n_features):
                row = i // images_per_row
                col = i % images_per_row
                ax = axes[row, col] if n_rows > 1 else axes[col]
                
                ax.imshow(layer_activation[0, :, :, i], cmap='viridis')
                ax.axis('off')
            
            # Hide unused subplots
            for i in range(n_features, n_rows * images_per_row):
                row = i // images_per_row
                col = i % images_per_row
                ax = axes[row, col] if n_rows > 1 else axes[col]
                ax.axis('off')
            
            plt.tight_layout()
            plt.savefig(f'feature_maps_{layer_name}.png', dpi=300, bbox_inches='tight')
            plt.show()
    
    @staticmethod
    def generate_grad_cam(model, image_path, class_idx, layer_name='conv2d_4'):
        """Generate Grad-CAM visualization"""
        # Load and preprocess image
        img = load_img(image_path, target_size=(128, 128))
        img_array = img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0) / 255.0
        
        # Create gradient model
        grad_model = models.Model(
            [model.inputs],
            [model.get_layer(layer_name).output, model.output]
        )
        
        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model(img_array)
            loss = predictions[:, class_idx]
        
        # Compute gradients
        grads = tape.gradient(loss, conv_outputs)
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        
        # Weight feature maps
        conv_outputs = conv_outputs[0]
        heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)
        heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
        heatmap = heatmap.numpy()
        
        # Resize heatmap
        heatmap = cv2.resize(heatmap, (img.width, img.height))
        heatmap = np.uint8(255 * heatmap)
        heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
        
        # Superimpose heatmap
        img_array_display = np.array(img)
        superimposed = cv2.addWeighted(img_array_display, 0.6, heatmap, 0.4, 0)
        
        # Display
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        axes[0].imshow(img)
        axes[0].set_title('Original Image')
        axes[0].axis('off')
        
        axes[1].imshow(heatmap)
        axes[1].set_title('Grad-CAM Heatmap')
        axes[1].axis('off')
        
        axes[2].imshow(superimposed)
        axes[2].set_title('Superimposed')
        axes[2].axis('off')
        
        plt.tight_layout()
        plt.savefig('grad_cam_visualization.png', dpi=300, bbox_inches='tight')
        plt.show()


# ==================== Dataset Preparation Guide ====================
def print_dataset_guide():
    """Print instructions for dataset preparation"""
    guide = """
    ╔════════════════════════════════════════════════════════════════╗
    ║          DATASET PREPARATION GUIDE                             ║
    ╚════════════════════════════════════════════════════════════════╝
    
    📁 Required Folder Structure:
    
    plant_dataset/
    ├── train/
    │   ├── Tomato_Early_Blight/
    │   │   ├── image1.jpg
    │   │   ├── image2.jpg
    │   │   └── ...
    │   ├── Tomato_Late_Blight/
    │   │   ├── image1.jpg
    │   │   └── ...
    │   ├── Tomato_Healthy/
    │   │   └── ...
    │   └── [other disease classes]/
    │
    ├── validation/
    │   ├── Tomato_Early_Blight/
    │   ├── Tomato_Late_Blight/
    │   └── ...
    │
    └── test/
        ├── Tomato_Early_Blight/
        ├── Tomato_Late_Blight/
        └── ...
    
    📊 Recommended Split:
    • Training: 70-80% of images
    • Validation: 10-15% of images
    • Testing: 10-15% of images
    
    📷 Image Requirements:
    • Format: JPG, JPEG, or PNG
    • Quality: Clear, well-lit images
    • Focus: Leaf should be the main subject
    • Variety: Different angles, lighting conditions
    • Minimum: 100+ images per class (more is better)
    
    
    
    print(guide)


if __name__ == "__main__":
    # Print dataset guide first
    show_guide = input("Would you like to see the dataset preparation guide? (y/n): ").strip().lower()
    if show_guide == 'y':
        print_dataset_guide()
        input("\nPress Enter to continue to main menu...")
    
    # Run main application
    main()
