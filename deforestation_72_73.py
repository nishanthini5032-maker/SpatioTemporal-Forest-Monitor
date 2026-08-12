#Accuracy-72.73%

# ==============================================================================
# FOREST DISTURBANCE & CHANGE DETECTION SYSTEM (VERSION 2 - FIXED & KERAS 3 COMPATIBLE)
# Architecture: TimeDistributed Depthwise CNN + Bidirectional GRU
# Inputs: Sentinel-1 (VV) + Sentinel-2 (B2, B3, B4, NDVI, NBR)
# ==============================================================================

import os
import sys
import time
import hashlib
import json
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support
from sklearn.utils.class_weight import compute_class_weight

# ------------------------------------------------------------------------------
# 1. INSTALLATION & DEPENDENCY SETUP
# ------------------------------------------------------------------------------
try:
    import ee
    import geemap
except ImportError:
    print("Installing Earth Engine and Geemap dependencies...")
    os.system("pip install -q earthengine-api geemap scikit-learn matplotlib tensorflow")
    import ee
    import geemap

import tensorflow as tf
from tensorflow.keras import layers, models, regularizers, callbacks

# ------------------------------------------------------------------------------
# 2. EXPERIMENT CONFIGURATION
# ------------------------------------------------------------------------------
EE_PROJECT = "peppy-oven-489103-s7"  # Configured Earth Engine project ID

# Temporal Observation Windows (Format: YYYY-MM-DD)
DATE_T1 = ("2023-01-01", "2023-04-30")  # T1: Baseline / Earlier
DATE_T2 = ("2023-05-01", "2023-08-31")  # T2: Intermediate
DATE_T3 = ("2023-09-01", "2023-12-31")  # T3: Latest / Disturbance window

PATCH_SIZE = 64
NUM_CLASSES = 3
CLASS_NAMES = ["HEALTHY", "FIRE", "LOGGING_MINING"]

BATCH_SIZE = 8
EPOCHS = 50
NDVI_THRESHOLD = 0.25  # Pixel-level vegetation loss threshold
RANDOM_SEED = 42

CACHE_FILE = "forest_temporal_dataset_v2_fixed.npz"

# Seed reproducibility
np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)

# ------------------------------------------------------------------------------
# 3. PROTOTYPE REFERENCE LOCATIONS (~90 Independent Coordinates)
# Ground Truth Reference Dataset: [Latitude, Longitude, Label]
# ------------------------------------------------------------------------------
PROTOTYPE_LOCATIONS = [
    # --- HEALTHY FOREST LOCATIONS (Label 0) ---
    [-3.107, -60.026, 0], [-3.180, -60.100, 0], [-3.250, -60.200, 0], [-3.050, -59.900, 0],
    [-2.900, -60.000, 0], [-2.850, -59.850, 0], [-2.750, -60.150, 0], [-3.300, -60.300, 0],
    [-3.400, -60.100, 0], [-3.500, -60.000, 0], [-1.500, -62.500, 0], [-1.600, -62.600, 0],
    [-1.700, -62.400, 0], [-1.800, -62.300, 0], [-1.900, -62.200, 0], [-2.000, -62.100, 0],
    [-2.100, -62.000, 0], [-2.200, -61.900, 0], [-2.300, -61.800, 0], [-2.400, -61.700, 0],
    [1.500, 110.500, 0],   [1.600, 110.600, 0],   [1.700, 110.700, 0],   [1.800, 110.800, 0],
    [1.900, 110.900, 0],   [2.000, 111.000, 0],   [2.100, 111.100, 0],   [2.200, 111.200, 0],
    [2.300, 111.300, 0],   [2.400, 111.400, 0],

    # --- WILDFIRE / BURNED LOCATIONS (Label 1) ---
    [-9.200, -55.800, 1], [-9.300, -55.900, 1], [-9.400, -56.000, 1], [-9.500, -56.100, 1],
    [-9.600, -56.200, 1], [-9.700, -56.300, 1], [-9.800, -56.400, 1], [-9.900, -56.500, 1],
    [-10.00, -56.600, 1], [-10.10, -56.700, 1], [-12.50, -55.200, 1], [-12.60, -55.300, 1],
    [-12.70, -55.400, 1], [-12.80, -55.500, 1], [-12.90, -55.600, 1], [-13.00, -55.700, 1],
    [-13.10, -55.800, 1], [-13.20, -55.900, 1], [-13.30, -56.000, 1], [-13.40, -56.100, 1],
    [-15.20, 130.500, 1], [-15.30, 130.600, 1], [-15.40, 130.700, 1], [-15.50, 130.800, 1],
    [-15.60, 130.900, 1], [-15.70, 131.000, 1], [-15.80, 131.100, 1], [-15.90, 131.200, 1],
    [-16.00, 131.300, 1], [-16.10, 131.400, 1],

    # --- LOGGING & MINING LOCATIONS (Label 2) ---
    [-4.500, -52.800, 2], [-4.600, -52.900, 2], [-4.700, -53.000, 2], [-4.800, -53.100, 2],
    [-4.900, -53.200, 2], [-5.000, -53.300, 2], [-5.100, -53.400, 2], [-5.200, -53.500, 2],
    [-5.300, -53.600, 2], [-5.400, -53.700, 2], [-8.100, -63.200, 2], [-8.200, -63.300, 2],
    [-8.300, -63.400, 2], [-8.400, -63.500, 2], [-8.500, -63.600, 2], [-8.600, -63.700, 2],
    [-8.700, -63.800, 2], [-8.800, -63.900, 2], [-8.900, -64.000, 2], [-9.000, -64.100, 2],
    [2.800, 117.200, 2],   [2.900, 117.300, 2],   [3.000, 117.400, 2],   [3.100, 117.500, 2],
    [3.200, 117.600, 2],   [3.300, 117.700, 2],   [3.400, 117.800, 2],   [3.500, 117.900, 2],
    [3.600, 118.000, 2],   [3.700, 118.100, 2]
]

# ------------------------------------------------------------------------------
# 4. EARTH ENGINE INITIALIZATION
# ------------------------------------------------------------------------------
def authenticate_earth_engine():
    """Authenticates and initializes Earth Engine."""
    try:
        ee.Initialize(project=EE_PROJECT)
        print(f"Initialized Earth Engine with Project ID: {EE_PROJECT}")
    except Exception:
        print("Authenticating Earth Engine...")
        ee.Authenticate()
        ee.Initialize(project=EE_PROJECT)

# ------------------------------------------------------------------------------
# 5. SATELLITE PREPROCESSING & FEATURE STACKING
# ------------------------------------------------------------------------------
def mask_s2_clouds(image):
    """Masks clouds and cirrus using S2 QA60 band."""
    qa = image.select('QA60')
    cloud_mask = qa.bitwiseAnd(1 << 10).eq(0).And(qa.bitwiseAnd(1 << 11).eq(0))
    return image.updateMask(cloud_mask)

def get_multimodal_composite(roi, date_range):
    """Generates 6-channel composite (B2, B3, B4, NDVI, NBR, VV)."""
    start_date, end_date = date_range

    s2_col = (ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
              .filterBounds(roi)
              .filterDate(start_date, end_date)
              .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 30))
              .map(mask_s2_clouds))

    if s2_col.size().getInfo() == 0:
        return None

    s2_img = s2_col.median().divide(10000.0)

    ndvi = s2_img.normalizedDifference(['B8', 'B4']).rename('NDVI')
    nbr = s2_img.normalizedDifference(['B8', 'B12']).rename('NBR')

    s1_col = (ee.ImageCollection("COPERNICUS/S1_GRD")
              .filterBounds(roi)
              .filterDate(start_date, end_date)
              .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV'))
              .filter(ee.Filter.eq('instrumentMode', 'IW'))
              .select('VV'))

    if s1_col.size().getInfo() == 0:
        return None

    s1_img = s1_col.median()

    stacked = (s2_img.select(['B2', 'B3', 'B4'])
               .addBands(ndvi)
               .addBands(nbr)
               .addBands(s1_img)
               .select(['B2', 'B3', 'B4', 'NDVI', 'NBR', 'VV']))

    return stacked

# ------------------------------------------------------------------------------
# 6. DATA HARVESTING & CACHING WITH STRICT SHAPE SQUEEZING
# ------------------------------------------------------------------------------
def generate_config_hash():
    config_str = f"{DATE_T1}_{DATE_T2}_{DATE_T3}_{PATCH_SIZE}_{len(PROTOTYPE_LOCATIONS)}_fixed"
    return hashlib.md5(config_str.encode()).hexdigest()

def harvest_dataset():
    """Harvests temporal observation dataset with shape sanitization."""
    cache_hash = generate_config_hash()
    
    if os.path.exists(CACHE_FILE):
        print("Loading cached dataset from disk...")
        data = np.load(CACHE_FILE, allow_pickle=True)
        if str(data.get('hash', '')) == cache_hash:
            X, y = data['X'], data['y']
            print(f"Loaded {len(X)} cached samples. Shape: {X.shape}")
            return X, y

    print("\nHarvesting from Google Earth Engine...")
    X_list, y_list = [], []
    skipped = 0

    for idx, loc in enumerate(PROTOTYPE_LOCATIONS):
        lat, lon, label = loc
        point = ee.Geometry.Point([lon, lat])
        roi = point.buffer(320).bounds()

        print(f"[{idx+1}/{len(PROTOTYPE_LOCATIONS)}] Point ({lat:.3f}, {lon:.3f}) - Class: {CLASS_NAMES[label]}...", end=" ")

        try:
            c1 = get_multimodal_composite(roi, DATE_T1)
            c2 = get_multimodal_composite(roi, DATE_T2)
            c3 = get_multimodal_composite(roi, DATE_T3)

            if c1 is None or c2 is None or c3 is None:
                print("SKIPPED (Missing observations)")
                skipped += 1
                continue

            # Convert to numpy arrays
            a1 = geemap.ee_to_numpy(c1, region=roi, scale=10)
            a2 = geemap.ee_to_numpy(c2, region=roi, scale=10)
            a3 = geemap.ee_to_numpy(c3, region=roi, scale=10)

            # Ensure 3D shape (H, W, C) by removing single-batch dimensions
            a1 = np.squeeze(a1)
            a2 = np.squeeze(a2)
            a3 = np.squeeze(a3)

            # Resize if required
            if a1.shape[:2] != (PATCH_SIZE, PATCH_SIZE):
                a1 = tf.image.resize(a1, [PATCH_SIZE, PATCH_SIZE]).numpy()
            if a2.shape[:2] != (PATCH_SIZE, PATCH_SIZE):
                a2 = tf.image.resize(a2, [PATCH_SIZE, PATCH_SIZE]).numpy()
            if a3.shape[:2] != (PATCH_SIZE, PATCH_SIZE):
                a3 = tf.image.resize(a3, [PATCH_SIZE, PATCH_SIZE]).numpy()

            # Stack into sequence shape: (3, 64, 64, 6)
            stack = np.stack([a1, a2, a3], axis=0)

            if np.isnan(stack).any() or np.isinf(stack).any() or stack.shape != (3, PATCH_SIZE, PATCH_SIZE, 6):
                print(f"SKIPPED (Invalid Shape {stack.shape} or NaN)")
                skipped += 1
                continue

            X_list.append(stack)
            y_list.append(label)
            print("SUCCESS")

        except Exception as e:
            print(f"SKIPPED ({str(e)})")
            skipped += 1

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.int32)

    print(f"\nSuccessfully harvested {len(X)} samples. Skipped {skipped}.")
    np.savez_compressed(CACHE_FILE, X=X, y=y, hash=cache_hash)
    return X, y

# ------------------------------------------------------------------------------
# 7. SPLIT & NORMALIZATION
# ------------------------------------------------------------------------------
def process_data_splits(X, y):
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=RANDOM_SEED, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=RANDOM_SEED, stratify=y_temp
    )

    # Calculate statistics purely on Training Set
    mean_train = np.mean(X_train, axis=(0, 1, 2, 3), keepdims=True)
    std_train = np.std(X_train, axis=(0, 1, 2, 3), keepdims=True) + 1e-7

    X_train_norm = (X_train - mean_train) / std_train
    X_val_norm = (X_val - mean_train) / std_train
    X_test_norm = (X_test - mean_train) / std_train

    classes = np.unique(y_train)
    weights = compute_class_weight(class_weight='balanced', classes=classes, y=y_train)
    class_weight_dict = {cls: weight for cls, weight in zip(classes, weights)}

    norm_stats = {'mean': mean_train, 'std': std_train}
    return (X_train_norm, y_train), (X_val_norm, y_val), (X_test_norm, y_test), class_weight_dict, norm_stats

# ------------------------------------------------------------------------------
# 8. AUGMENTATION & DATASET PIPELINE
# ------------------------------------------------------------------------------
def augment_temporal_sample(x_sample):
    if tf.random.uniform([]) > 0.5:
        x_sample = tf.image.flip_left_right(x_sample)
    if tf.random.uniform([]) > 0.5:
        x_sample = tf.image.flip_up_down(x_sample)
    k_rot = tf.random.uniform([], minval=0, maxval=4, dtype=tf.int32)
    x_sample = tf.image.rot90(x_sample, k=k_rot)
    return x_sample

def create_tf_dataset(X, y, is_training=True):
    dataset = tf.data.Dataset.from_tensor_slices((X, y))
    if is_training:
        dataset = dataset.shuffle(buffer_size=len(X))
        dataset = dataset.map(lambda x, y: (augment_temporal_sample(x), y), 
                              num_parallel_calls=tf.data.AUTOTUNE)
    return dataset.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

# ------------------------------------------------------------------------------
# 9. IMPROVED ARCHITECTURE: TimeDistributed Depthwise CNN + BiGRU (KERAS 3 FIXED)
# ------------------------------------------------------------------------------
def build_model(input_shape=(3, 64, 64, 6), num_classes=3):
    l2_reg = regularizers.l2(1e-4)

    # 2D Spatial Sub-network
    cnn_input = layers.Input(shape=(PATCH_SIZE, PATCH_SIZE, 6))
    
    # Block 1
    x = layers.Conv2D(32, (3, 3), padding='same', kernel_regularizer=l2_reg)(cnn_input)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D((2, 2))(x)

    # Block 2 (SeparableConv2D updated with depthwise_regularizer & pointwise_regularizer)
    x = layers.SeparableConv2D(
        64, (3, 3), padding='same',
        depthwise_regularizer=l2_reg,
        pointwise_regularizer=l2_reg
    )(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D((2, 2))(x)

    # Block 3 (SeparableConv2D updated with depthwise_regularizer & pointwise_regularizer)
    x = layers.SeparableConv2D(
        128, (3, 3), padding='same',
        depthwise_regularizer=l2_reg,
        pointwise_regularizer=l2_reg
    )(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    
    cnn_out = layers.GlobalAveragePooling2D()(x)
    cnn_out = layers.Dropout(0.2)(cnn_out)

    encoder = models.Model(inputs=cnn_input, outputs=cnn_out, name="CNN_Encoder")

    # Sequence Sub-network
    seq_input = layers.Input(shape=input_shape, name="Temporal_Input")
    time_dist = layers.TimeDistributed(encoder)(seq_input)

    # Temporal Sequence Modeling
    gru_out = layers.Bidirectional(layers.GRU(64, return_sequences=False, kernel_regularizer=l2_reg))(time_dist)
    gru_out = layers.Dropout(0.3)(gru_out)

    dense = layers.Dense(32, activation='relu', kernel_regularizer=l2_reg)(gru_out)
    output = layers.Dense(num_classes, activation='softmax', name="Softmax_Output")(dense)

    model = models.Model(inputs=seq_input, outputs=output, name="TimeDistributed_CNN_BiGRU")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    return model

# ------------------------------------------------------------------------------
# 10. TRAINING & EVALUATION
# ------------------------------------------------------------------------------
def train_and_evaluate(X_train, y_train, X_val, y_val, X_test, y_test, class_weights):
    train_ds = create_tf_dataset(X_train, y_train, is_training=True)
    val_ds = create_tf_dataset(X_val, y_val, is_training=False)
    test_ds = create_tf_dataset(X_test, y_test, is_training=False)

    model = build_model(input_shape=(3, PATCH_SIZE, PATCH_SIZE, 6), num_classes=NUM_CLASSES)

    cb_list = [
        callbacks.EarlyStopping(monitor='val_loss', patience=12, restore_best_weights=True, verbose=1),
        callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=4, min_lr=1e-5, verbose=1)
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        class_weight=class_weights,
        callbacks=cb_list,
        verbose=1
    )

    test_loss, test_acc = model.evaluate(test_ds, verbose=0)
    y_pred_probs = model.predict(test_ds, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)

    precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='macro', zero_division=0)
    cm = confusion_matrix(y_test, y_pred)

    return model, history, cm, test_acc, precision, recall, f1

# ------------------------------------------------------------------------------
# 11. CHANGE DETECTION & INFERENCE (FIXED)
# ------------------------------------------------------------------------------
def run_spatial_change_analysis(inference_loc):
    lat, lon = inference_loc
    point = ee.Geometry.Point([lon, lat])
    roi = point.buffer(2000).bounds()

    c_before = get_multimodal_composite(roi, DATE_T1)
    c_after = get_multimodal_composite(roi, DATE_T3)

    if c_before is None or c_after is None:
        return None

    ndvi_loss = c_before.select('NDVI').subtract(c_after.select('NDVI')).rename('NDVI_Loss')
    dnbr = c_before.select('NBR').subtract(c_after.select('NBR')).rename('dNBR')
    veg_mask = ndvi_loss.gt(NDVI_THRESHOLD).rename('Vegetation_Loss_Mask')

    stats = veg_mask.multiply(ee.Image.pixelArea()).reduceRegion(
        reducer=ee.Reducer.sum(), geometry=roi, scale=10, maxPixels=1e9
    )

    loss_area_sqm = stats.get('Vegetation_Loss_Mask').getInfo() or 0.0
    loss_area_ha = loss_area_sqm / 10000.0

    rgb_after = np.clip(geemap.ee_to_numpy(c_after.select(['B4', 'B3', 'B2']), region=roi, scale=20) * 3.0, 0, 1)
    
    return {
        'rgb': rgb_after,
        'ndvi_loss': np.squeeze(geemap.ee_to_numpy(ndvi_loss, region=roi, scale=20)),
        'veg_mask': np.squeeze(geemap.ee_to_numpy(veg_mask, region=roi, scale=20)),
        'dnbr': np.squeeze(geemap.ee_to_numpy(dnbr, region=roi, scale=20)),
        'area_ha': loss_area_ha
    }

def run_model_inference(model, norm_stats, inference_loc):
    """Predicts probabilities with strict dimension shape checks."""
    lat, lon = inference_loc
    point = ee.Geometry.Point([lon, lat])
    roi = point.buffer(320).bounds()

    print(f"\nRunning Model Inference on Selected Location ({lat:.3f}, {lon:.3f})...")

    c1 = get_multimodal_composite(roi, DATE_T1)
    c2 = get_multimodal_composite(roi, DATE_T2)
    c3 = get_multimodal_composite(roi, DATE_T3)

    if c1 is None or c2 is None or c3 is None:
        return None, None

    # 1. Convert Earth Engine images to Numpy
    a1 = geemap.ee_to_numpy(c1, region=roi, scale=10)
    a2 = geemap.ee_to_numpy(c2, region=roi, scale=10)
    a3 = geemap.ee_to_numpy(c3, region=roi, scale=10)

    # 2. Resize spatial dimensions
    a1 = tf.image.resize(a1, [PATCH_SIZE, PATCH_SIZE]).numpy()
    a2 = tf.image.resize(a2, [PATCH_SIZE, PATCH_SIZE]).numpy()
    a3 = tf.image.resize(a3, [PATCH_SIZE, PATCH_SIZE]).numpy()

    # 3. Stack step
    stack = np.stack([a1, a2, a3], axis=0)

    # 4. Normalize
    sample_norm = (stack - norm_stats['mean']) / norm_stats['std']

    # 5. Add batch dimension
    sample_input = np.expand_dims(sample_norm, axis=0)

    # 6. FORCE EXACT TARGET SHAPE: (batch=1, timesteps=3, H=64, W=64, channels=6)
    # This strips ALL accidental extra dimensions regardless of where they came from
    sample_input = np.reshape(sample_input, (1, 3, PATCH_SIZE, PATCH_SIZE, 6))

    print(f"Sanitized input shape to model: {sample_input.shape}")

    # Use direct call instead of model.predict to avoid tf.function retracing warnings
    probs = model(sample_input, training=False).numpy()[0]
    pred_idx = np.argmax(probs)
    pred_class = CLASS_NAMES[pred_idx]
    confidence = probs[pred_idx] * 100.0

    print(f"Predicted Class: {pred_class} | Confidence: {confidence:.2f}%")
    return pred_class, confidence

# ------------------------------------------------------------------------------
# 12. PLOTTING
# ------------------------------------------------------------------------------
def generate_plots(history, cm, change_results):
    fig = plt.figure(figsize=(16, 10))

    ax1 = plt.subplot(2, 3, 1)
    ax1.plot(history.history['accuracy'], label='Train Acc')
    ax1.plot(history.history['val_accuracy'], label='Val Acc', linestyle='--')
    ax1.set_title('Accuracy')
    ax1.grid(True)
    ax1.legend()

    ax2 = plt.subplot(2, 3, 2)
    ax2.plot(history.history['loss'], label='Train Loss')
    ax2.plot(history.history['val_loss'], label='Val Loss', linestyle='--')
    ax2.set_title('Loss')
    ax2.grid(True)
    ax2.legend()

    ax3 = plt.subplot(2, 3, 3)
    im = ax3.imshow(cm, cmap='Blues')
    ax3.set_title('Confusion Matrix')
    ax3.set_xticks(range(NUM_CLASSES))
    ax3.set_yticks(range(NUM_CLASSES))
    ax3.set_xticklabels(CLASS_NAMES, rotation=15)
    ax3.set_yticklabels(CLASS_NAMES)
    plt.colorbar(im, ax=ax3)

    if change_results is not None:
        ax4 = plt.subplot(2, 3, 4)
        ax4.imshow(change_results['ndvi_loss'], cmap='RdYlGn_r')
        ax4.set_title('NDVI Loss')

        ax5 = plt.subplot(2, 3, 5)
        ax5.imshow(change_results['veg_mask'], cmap='binary')
        ax5.set_title('Vegetation Loss Mask')

        ax6 = plt.subplot(2, 3, 6)
        ax6.imshow(change_results['dnbr'], cmap='inferno')
        ax6.set_title('dNBR Severity')

    plt.tight_layout()
    plt.show()

# ------------------------------------------------------------------------------
# 13. MAIN PIPELINE
# ------------------------------------------------------------------------------
def main():
    authenticate_earth_engine()
    X, y = harvest_dataset()

    (X_train, y_train), (X_val, y_val), (X_test, y_test), class_weights, norm_stats = process_data_splits(X, y)

    model, history, cm, test_acc, precision, recall, f1 = train_and_evaluate(
        X_train, y_train, X_val, y_val, X_test, y_test, class_weights
    )

    demo_loc = [-9.300, -55.900]
    change_results = run_spatial_change_analysis(demo_loc)
    pred_class, confidence = run_model_inference(model, norm_stats, demo_loc)

    generate_plots(history, cm, change_results)

    print("\n========================================")
    print("FINAL EXPERIMENT SUMMARY")
    print("========================================")
    print(f"Test Accuracy:   {test_acc * 100:.2f}%")
    print(f"Macro Precision: {precision * 100:.2f}%")
    print(f"Macro Recall:    {recall * 100:.2f}%")
    print(f"Macro F1-Score:  {f1 * 100:.2f}%")
    print(f"Inference Class: {pred_class} ({confidence:.2f}%)")
    print("========================================\n")

if __name__ == "__main__":
    main()
