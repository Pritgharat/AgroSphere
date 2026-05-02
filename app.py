from flask import Flask, render_template, request, jsonify
import pickle
import numpy as np
import traceback
import tensorflow as tf
from PIL import Image
import io
import random
import pandas as pd
import os

app = Flask(__name__)

# ================= LOAD FILES =================
MODEL_PATH = "CROP_TEST/"

# Load Soil Recommendation Model
try:
    crop_model = pickle.load(open(os.path.join(MODEL_PATH, "crop_model.pkl"), "rb"))
    le_crop_soil = pickle.load(open(os.path.join(MODEL_PATH, "label_encoder.pkl"), "rb"))
    print("Soil recommendation models loaded.")
except Exception as e:
    print(f"Error loading soil models: {e}")
    crop_model = None
    le_crop_soil = None

# Load Yield Prediction Model
try:
    yield_model = pickle.load(open(os.path.join(MODEL_PATH, "yield_model.pkl"), "rb"))
    le_state = pickle.load(open(os.path.join(MODEL_PATH, "le_state.pkl"), "rb"))
    le_district = pickle.load(open(os.path.join(MODEL_PATH, "le_district.pkl"), "rb"))
    le_season = pickle.load(open(os.path.join(MODEL_PATH, "le_season.pkl"), "rb"))
    le_crop = pickle.load(open(os.path.join(MODEL_PATH, "le_crop.pkl"), "rb"))
    print("Yield prediction models loaded.")
except Exception as e:
    print(f"Error loading yield models: {e}")
    yield_model = None

# Load the disease model
try:
    disease_model = tf.keras.models.load_model("models/disease/crop_disease_cnn.keras")
    
    with open("models/disease/labels.pkl", "rb") as f:
        class_names = pickle.load(f)

    # Load MobileNetV2 for validating if the image is a plant
    print("Loading MobileNetV2 for image validation...")
    validation_model = tf.keras.applications.MobileNetV2(weights='imagenet')
    print("Disease models loaded successfully.")
except Exception as e:
    print(f"Error loading disease models: {e}")
    disease_model = None
    validation_model = None
    class_names = []

# Disease info

disease_info = {
    'Apple___Apple_scab': {
        'description': 'A fungal disease caused by *Venturia inaequalis*, leading to dark, scabby lesions on leaves and fruit, affecting fruit quality and yield.',
        'treatment': 'Apply fungicides like Captan or Myclobutanil. Rake and destroy fallen leaves to reduce overwintering fungi.'
    },
    'Apple___Black_rot': {
        'description': 'Caused by the fungus *Botryosphaeria obtusa*, it results in black, rotten spots on apples and can also infect leaves and bark.',
        'treatment': 'Prune out dead or diseased wood. Apply protective fungicides like Captan and ensure good air circulation.'
    },
    'Apple___Cedar_apple_rust': {
        'description': 'A fungal disease caused by *Gymnosporangium juniperi-virginianae*, leading to yellow-orange spots on apple leaves and fruit, requiring both apple and cedar hosts to complete its life cycle.',
        'treatment': 'Remove nearby cedar hosts if possible. Apply preventative fungicides like Myclobutanil during the infection period.'
    },
    'Apple___healthy': {
        'description': 'No diseases detected; the apple plant appears healthy.',
        'treatment': 'Continue regular watering, proper fertilization, and routine monitoring.'
    },
    'Blueberry___healthy': {
        'description': 'No diseases detected; the blueberry plant appears healthy.',
        'treatment': 'Maintain acidic soil pH (4.5-5.5), ensure proper drainage, and continue routine care.'
    },
    'Cherry_(including_sour)___Powdery_mildew': {
        'description': 'A fungal disease caused by *Podosphaera clandestina*, leading to white, powdery fungal growth on leaves, shoots, and fruit, affecting fruit development.',
        'treatment': 'Apply sulfur-based fungicides or potassium bicarbonate. Improve air circulation by pruning.'
    },
    'Cherry_(including_sour)___healthy': {
        'description': 'No diseases detected; the cherry plant appears healthy.',
        'treatment': 'Continue standard orchard management practices, including pruning and timely irrigation.'
    },
    'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot': {
        'description': 'Caused by the fungus *Cercospora zeae-maydis*, leading to rectangular gray lesions on maize leaves, reducing photosynthetic area and yield.',
        'treatment': 'Use resistant hybrids. Implement crop rotation and tillage to bury infected residue. Apply foliar fungicides if severe.'
    },
    'Corn_(maize)___Common_rust_': {
        'description': 'A fungal disease caused by *Puccinia sorghi*, resulting in reddish-brown pustules on both leaf surfaces, potentially reducing yield if severe.',
        'treatment': 'Plant rust-resistant hybrids. Foliar fungicides can be applied early in the disease cycle for high-yield environments.'
    },
    'Corn_(maize)___Northern_Leaf_Blight': {
        'description': 'Caused by the fungus *Setosphaeria turcica*, leading to cigar-shaped gray-green lesions on leaves, which can coalesce and cause significant yield loss.',
        'treatment': 'Use resistant hybrids. Rotate crops and manage crop residue. Apply fungicides before tasseling if disease is progressing.'
    },
    'Corn_(maize)___healthy': {
        'description': 'No diseases detected; the corn plant appears healthy.',
        'treatment': 'Maintain proper nitrogen levels and weed control for optimal yield.'
    },
    'Grape___Black_rot': {
        'description': 'A fungal disease caused by *Guignardia bidwellii*, leading to black spots on leaves and fruit, causing fruit to shrivel and turn into mummies.',
        'treatment': 'Remove and destroy mummified fruit. Apply protective fungicides starting from early shoot growth through bloom.'
    },
    'Grape___Esca_(Black_Measles)': {
        'description': 'A complex disease involving multiple fungi, leading to dark streaks on the wood and black spots on leaves and berries, potentially causing vine decline.',
        'treatment': 'Prune out infected wood down to healthy tissue. Avoid pruning during wet weather. Protect large pruning wounds.'
    },
    'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)': {
        'description': 'Caused by the fungus *Pseudocercospora vitis*, leading to irregular, necrotic spots on leaves, which can merge and cause significant leaf area loss.',
        'treatment': 'Apply broad-spectrum fungicides. Improve canopy management to increase air circulation and reduce leaf wetness.'
    },
    'Grape___healthy': {
        'description': 'No diseases detected; the grapevine appears healthy.',
        'treatment': 'Maintain good canopy management, proper nutrition, and routine vineyard care.'
    },
    'Orange___Haunglongbing_(Citrus_greening)': {
        'description': 'A bacterial disease caused by *Candidatus Liberibacter* species, leading to yellowing of shoots, asymmetrical fruit, and eventual tree death.',
        'treatment': 'Control the Asian citrus psyllid vector using insecticides. Remove and destroy infected trees. Use certified disease-free nursery stock.'
    },
    'Peach___Bacterial_spot': {
        'description': 'Caused by the bacterium *Xanthomonas campestris pv. pruni*, leading to small, water-soaked spots on leaves and fruit, which can coalesce and cause significant damage.',
        'treatment': 'Plant resistant varieties. Apply copper-based bactericides or oxytetracycline during the growing season.'
    },
    'Peach___healthy': {
        'description': 'No diseases detected; the peach tree appears healthy.',
        'treatment': 'Continue standard pruning, fertilizing, and preventative pest management.'
    },
    'Pepper,_bell___Bacterial_spot': {
        'description': 'Caused by the bacterium *Xanthomonas campestris pv. vesicatoria*, leading to dark, water-soaked spots on leaves and fruit, reducing yield and marketability.',
        'treatment': 'Use disease-free seeds and transplants. Apply copper fungicides combined with mancozeb. Rotate crops away from solanaceous plants.'
    },
    'Pepper,_bell___healthy': {
        'description': 'No diseases detected; the bell pepper plant appears healthy.',
        'treatment': 'Provide consistent moisture, adequate nutrition, and standard pest monitoring.'
    },
    'Potato___Early_blight': {
        'description': 'A fungal disease caused by *Alternaria solani*, leading to concentric ring lesions on leaves and tubers, reducing yield and tuber quality.',
        'treatment': 'Apply protectant fungicides like Chlorothalonil or Mancozeb. Practice crop rotation and ensure adequate nitrogen levels.'
    },
    'Potato___Late_blight': {
        'description': 'Caused by the oomycete *Phytophthora infestans*, leading to water-soaked lesions on leaves and tubers, which can rapidly expand and cause total crop loss.',
        'treatment': 'Apply fungicides specifically targeting oomycetes (e.g., metalaxyl). Eliminate cull piles and volunteer potatoes.'
    },
    'Potato___healthy': {
        'description': 'No diseases detected; the potato plant appears healthy.',
        'treatment': 'Continue hilling, proper irrigation, and routine scouting for pests.'
    },
    'Raspberry___healthy': {
        'description': 'No diseases detected; the raspberry plant appears healthy.',
        'treatment': 'Ensure good drainage, proper trellising, and annual pruning of fruited canes.'
    },
    'Soybean___healthy': {
        'description': 'No diseases detected; the soybean plant appears healthy.',
        'treatment': 'Maintain proper row spacing, manage weeds, and monitor for aphids or other pests.'
    },
    'Squash___Powdery_mildew': {
        'description': 'A fungal disease caused by *Podosphaera xanthii* or *Erysiphe cichoracearum*, leading to white, powdery fungal growth on leaves and stems, reducing photosynthesis and yield.',
        'treatment': 'Plant resistant varieties. Apply fungicides like sulfur or chlorothalonil at the first sign of disease. Ensure good air flow.'
    },
    'Strawberry___Leaf_scorch': {
        'description': 'Caused by the fungus *Diplocarpon earlianum*, leading to irregular, dark purple spots on leaves, which can coalesce and cause leaf death.',
        'treatment': 'Remove infected leaves. Apply protective fungicides like captan. Ensure good weed control and air circulation.'
    },
    'Strawberry___healthy': {
        'description': 'No diseases detected; the strawberry plant appears healthy.',
        'treatment': 'Continue regular watering, mulching, and proper spacing to maintain plant health.'
    },
    'Tomato___Bacterial_spot': {
        'description': 'Caused by the bacterium *Xanthomonas campestris pv. vesicatoria*, leading to small, water-soaked spots on leaves and fruit, reducing yield and fruit quality.',
        'treatment': 'Apply copper-based bactericides. Avoid overhead watering to reduce leaf wetness. Practice 2-3 year crop rotations.'
    },
    'Tomato___Early_blight': {
        'description': 'A fungal disease caused by *Alternaria solani*, leading to concentric ring lesions on leaves, stems, and fruit, causing defoliation and yield loss.',
        'treatment': 'Use protectant fungicides (Mancozeb, Chlorothalonil). Stake plants to increase airflow and mulch to prevent soil splashing.'
    },
    'Tomato___Late_blight': {
        'description': 'Caused by the oomycete *Phytophthora infestans*, leading to large, water-soaked lesions on leaves and fruit, causing rapid plant decline and fruit rot.',
        'treatment': 'Apply specific fungicides (e.g., chlorothalonil, copper). Destroy infected plants immediately to prevent spread. Do not compost infected material.'
    },
    'Tomato___Leaf_Mold': {
        'description': 'A fungal disease caused by *Passalora fulva*, leading to yellow spots on upper leaf surfaces and olive-green to gray mold on the undersides, causing defoliation.',
        'treatment': 'Improve ventilation and reduce humidity, especially in greenhouses. Apply appropriate fungicides. Use resistant varieties.'
    },
    'Tomato___Septoria_leaf_spot': {
        'description': 'Caused by the fungus *Septoria lycopersici*, leading to small, circular spots with gray centers and dark borders on leaves, causing premature defoliation.',
        'treatment': 'Apply protectant fungicides. Remove infected lower leaves. Water at the base of the plant to keep leaves dry.'
    },
    'Tomato___Spider_mites Two-spotted_spider_mite': {
        'description': 'Infestation by *Tetranychus urticae*, leading to stippling and bronzing of leaves, which can cause defoliation and reduced yield.',
        'treatment': 'Use miticides or horticultural oils. Introduce predatory mites. Keep plants well-watered to reduce stress.'
    },
    'Tomato___Target_Spot': {
        'description': 'Caused by the fungus *Corynespora cassiicola*, leading to dark, concentric lesions on leaves, stems, and fruit, causing defoliation and fruit rot.',
        'treatment': 'Apply fungicides such as chlorothalonil or mancozeb. Ensure adequate spacing and prune lower leaves to improve airflow.'
    },
    'Tomato___Tomato_Yellow_Leaf_Curl_Virus': {
        'description': 'A viral disease transmitted by whiteflies, leading to yellowing and curling of leaves, stunted growth, and reduced yield.',
        'treatment': 'Control whitefly populations using insecticides or reflective mulches. Plant resistant tomato varieties. Remove and destroy infected plants.'
    },
    'Tomato___Tomato_mosaic_virus': {
        'description': 'A viral disease causing mottling, yellowing, and distortion of leaves, leading to reduced fruit size and yield.',
        'treatment': 'Use certified virus-free seeds. Disinfect tools and hands, as the virus is mechanically transmitted. Remove infected plants.'
    },
    'Tomato___healthy': {
        'description': 'No diseases detected; the tomato plant appears healthy.',
        'treatment': 'Continue regular care including staking, consistent watering, and balanced fertilization.'
    }
}

# ================= DATA FROM MODEL =================
try:
    STATES = sorted(le_state.classes_.tolist())
    DISTRICTS = sorted(le_district.classes_.tolist())
    SEASONS = sorted(le_season.classes_.tolist())
    
    # Build State-District Mapping for the UI
    print("Building State-District mapping...")
    df_map = pd.read_csv(os.path.join(MODEL_PATH, "AgrcultureDataset.csv"))
    # Normalize to match encoder expectations
    df_map['State_Name'] = df_map['State_Name'].str.lower().str.strip()
    df_map['District_Name'] = df_map['District_Name'].str.lower().str.strip()
    
    # Filter only districts/states that exist in our encoders
    state_set = set(STATES)
    dist_set = set(DISTRICTS)
    
    mapping_df = df_map[df_map['State_Name'].isin(state_set) & df_map['District_Name'].isin(dist_set)]
    mapping_df = mapping_df[['State_Name', 'District_Name']].drop_duplicates()
    
    STATE_DISTRICT_MAPPING = {}
    for state in STATES:
        dists = mapping_df[mapping_df['State_Name'] == state]['District_Name'].tolist()
        STATE_DISTRICT_MAPPING[state] = sorted(dists)
    print("Mapping built successfully.")
    
except Exception as e:
    print(f"Error building mapping: {e}")
    STATES = []
    DISTRICTS = []
    SEASONS = []
    STATE_DISTRICT_MAPPING = {}

# ================= HELPERS =================
def get_top_soil_crops(user_input, top_n=5):
    if not crop_model or not le_crop_soil:
        return []
        
    sample = [[
        user_input['N'],
        user_input['P'],
        user_input['K'],
        user_input['temperature'],
        user_input['humidity'],
        user_input['ph'],
        user_input['rainfall']
    ]]
    
    probs = crop_model.predict_proba(sample)
    top_indices = np.argsort(probs[0])[::-1][:top_n]
    crops = le_crop_soil.inverse_transform(top_indices)
    
    return list(crops)

def get_best_yield_crop(crops, user_input):
    if not yield_model:
        return []
        
    results = []
    
    try:
        # Encoders expect lowercase based on training data
        s = le_state.transform([user_input['state'].lower().strip()])[0]
        d = le_district.transform([user_input['district'].lower().strip()])[0]
        se = le_season.transform([user_input['season'].lower().strip()])[0]
    except Exception as e:
        print(f"Encoding error in yield stage: {e}")
        return []
    
    for crop in crops:
        try:
            # Check if crop exists in yield model's encoder
            c = le_crop.transform([crop.lower().strip()])[0]
        except:
            continue
        
        sample = pd.DataFrame([{
            'State_Name_enc': s,
            'District_Name_enc': d,
            'Season_enc': se,
            'Crop_enc': c
        }])
        
        pred = yield_model.predict(sample)[0]
        results.append((crop, pred))
    
    # Sort crops by predicted yield (descending)
    return sorted(results, key=lambda x: x[1], reverse=True)

def final_recommendation(user_input):
    # Step 1 → Soil model (Top 5)
    soil_crops = get_top_soil_crops(user_input, top_n=5)
    
    if not soil_crops:
        return None, []
        
    # Step 2 → Yield model
    yield_results = get_best_yield_crop(soil_crops, user_input)
    
    if not yield_results:
        # Fallback to top soil crop if yield model fails for some reason
        return soil_crops[0], soil_crops
        
    best_crop = yield_results[0][0]
    return best_crop, soil_crops

def safe_float(value, name):
    try:
        return float(value)
    except:
        raise ValueError(f"Invalid value for {name}")

def encode_label(encoder, value, name):
    if value not in encoder.classes_:
        raise ValueError(f"{value} not valid for {name}")
    return encoder.transform([value])[0]

# ================= ROUTES =================
@app.route("/")
def home():
    return render_template("index.html", 
                           states=STATES, 
                           districts=DISTRICTS, 
                           seasons=SEASONS,
                           state_district_mapping=STATE_DISTRICT_MAPPING,
                           crop_model_name="Soil: crop_model.pkl | Yield: yield_model.pkl",
                           disease_model_name="crop_disease_cnn.keras",
                           def_N=random.randint(0, 140),
                           def_P=random.randint(5, 145),
                           def_K=random.randint(5, 205),
                           def_temp=round(random.uniform(8, 45), 1),
                           def_hum=round(random.uniform(14, 100), 1),
                           def_ph=round(random.uniform(3, 10), 1),
                           def_rain=round(random.uniform(20, 300), 1))

@app.route("/predict", methods=["POST"])
def predict():
    try:
        state = request.form.get("state")
        district = request.form.get("district")
        season = request.form.get("season")

        user_input = {
            'state': state,
            'district': district,
            'season': season,
            'N': safe_float(request.form.get("N"), "N"),
            'P': safe_float(request.form.get("P"), "P"),
            'K': safe_float(request.form.get("K"), "K"),
            'temperature': safe_float(request.form.get("temperature"), "temperature"),
            'humidity': safe_float(request.form.get("humidity"), "humidity"),
            'ph': safe_float(request.form.get("pH"), "pH"),
            'rainfall': safe_float(request.form.get("rainfall"), "rainfall")
        }

        best_crop, top_5 = final_recommendation(user_input)

        if not best_crop:
            return jsonify({"success": False, "error": "Could not determine crop recommendation."})

        return jsonify({
            "success": True, 
            "predicted_crop": best_crop,
            "top_crops": top_5
        })

    except Exception as e:
        traceback.print_exc()
        return jsonify({"success": False, "error": str(e)})

@app.route("/predict_disease", methods=["POST"])
def predict_disease():
    if disease_model is None:
        return jsonify({"success": False, "error": "Disease model is not loaded."})
    
    try:
        if 'image' not in request.files:
            return jsonify({"success": False, "error": "No image uploaded."})
            
        file = request.files['image']
        if file.filename == '':
            return jsonify({"success": False, "error": "No selected file."})

        # Process the image for disease prediction
        img_bytes = file.read()
        
        # --- 1. Image Validation Step ---
        if validation_model is not None:
            # Preprocess for MobileNetV2
            val_img = tf.keras.preprocessing.image.load_img(io.BytesIO(img_bytes), target_size=(224, 224))
            val_arr = tf.keras.preprocessing.image.img_to_array(val_img)
            val_arr = tf.expand_dims(val_arr, 0)
            val_arr = tf.keras.applications.mobilenet_v2.preprocess_input(val_arr)
            
            # Predict
            val_preds = validation_model.predict(val_arr)
            decoded_preds = tf.keras.applications.mobilenet_v2.decode_predictions(val_preds, top=10)[0]
            
            # Keywords indicating it's likely a plant, fruit, vegetable, or leaf
            plant_keywords = [
                'plant', 'leaf', 'flower', 'tree', 'pot', 'daisy', 'rose', 'grass', 
                'strawberry', 'corn', 'fruit', 'vegetable', 'apple', 'orange', 'lemon', 
                'fig', 'pineapple', 'banana', 'jackfruit', 'custard_apple', 'pomegranate', 
                'acorn', 'hip', 'ear', 'buckeye', 'coral_fungus', 'agaric', 'mushroom', 
                'gyromitra', 'stinkhorn', 'earthstar', 'hen-of-the-woods', 'bolete', 
                'bell_pepper', 'head_cabbage', 'broccoli', 'cauliflower', 'zucchini', 
                'squash', 'cucumber', 'artichoke', 'cardoon', 'greenhouse', 'hay', 'vase',
                'potted_plant', 'green', 'vine'
            ]
            
            is_plant = False
            for _, label, prob in decoded_preds:
                if prob > 0.02: # Consider reasonably confident predictions
                    if any(keyword in label.lower() for keyword in plant_keywords):
                        is_plant = True
                        break
            
            if not is_plant:
                return jsonify({"success": False, "error": "The uploaded image does not appear to be a plant or leaf. Please upload a valid plant image."})

        # --- 2. Disease Prediction Step ---
        img = tf.keras.preprocessing.image.load_img(io.BytesIO(img_bytes), target_size=(128, 128))
        img_array = tf.keras.preprocessing.image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)  # Convert single image to batch
        
        predictions = disease_model.predict(img_array)
        result_index = np.argmax(predictions)
        
        predicted_class = class_names[result_index]
        info = disease_info.get(predicted_class, {
            'description': 'No additional information is available for this prediction.',
            'treatment': 'Consult a local agricultural expert.'
        })
        
        return jsonify({
            "success": True, 
            "disease": predicted_class,
            "description": info['description'],
            "treatment": info['treatment']
        })

    except Exception as e:
        return jsonify({"success": False, "error": str(e)})

@app.route("/api/schemes", methods=["GET"])
def get_schemes():
    # Simulated API data for farming schemes
    schemes = [
        {
            "id": 1,
            "title": "PM-KISAN (Pradhan Mantri Kisan Samman Nidhi)",
            "description": "Financial benefit of Rs 6000/- per year to eligible farmer families, payable in three equal installments.",
            "type": "national",
            "link": "https://pmkisan.gov.in/",
            "icon": "💸"
        },
        {
            "id": 2,
            "title": "PMFBY (Pradhan Mantri Fasal Bima Yojana)",
            "description": "Comprehensive crop insurance scheme protecting against natural calamities, pests & diseases.",
            "type": "national",
            "link": "https://pmfby.gov.in/",
            "icon": "🛡️"
        },
        {
            "id": 3,
            "title": "KCC (Kisan Credit Card)",
            "description": "Provides farmers with timely access to credit for agricultural expenses at low interest rates.",
            "type": "national",
            "link": "https://www.myscheme.gov.in/schemes/kcc",
            "icon": "💳"
        },
        {
            "id": 4,
            "title": "State Subsidy for Drip Irrigation",
            "description": "District-specific financial assistance for installing micro-irrigation systems to conserve water.",
            "type": "district-specific",
            "link": "https://pmksy.gov.in/",
            "icon": "💧"
        },
        {
            "id": 5,
            "title": "Paramparagat Krishi Vikas Yojana (PKVY)",
            "description": "Promotes organic farming through the adoption of eco-friendly techniques and financial aid.",
            "type": "national",
            "link": "https://pgsindia-ncof.gov.in/",
            "icon": "🌿"
        }
    ]
    return jsonify(schemes)

if __name__ == "__main__":
    app.run(debug=True)