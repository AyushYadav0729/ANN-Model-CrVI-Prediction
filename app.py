from flask import Flask, render_template, request
import pandas as pd
import joblib
from tensorflow.keras.models import load_model

app = Flask(__name__)

# Load model and preprocessors once
# Replace these filenames if your final cleaned-data model uses different names
model = load_model("model/ann_removal_model_v3.keras")
preprocessor = joblib.load("model/preprocessor_v3.pkl")
y_scaler = joblib.load("model/y_scaler_v3.pkl")

# Short names used by dataset/model
ADSORBENT_OPTIONS = sorted([
    "AC-Fe₃O₄",
    "ACI",
    "ACII",
    "AEBB",
    "ATW",
    "ActivatedCarbon",
    "Aspergillus niger",
    "BC450",
    "BMBC",
    "BM_WB",
    "Banana_AC",
    "Bentonite",
    "Bentonite-Fe₃O₄",
    "BoneChar_ZnO",
    "CCWB",
    "Corn_Biochar",
    "Corncob AC",
    "CuONP",
    "Eichhornia_AC",
    "Eucalyptus_AC",
    "Fe304@AC",
    "Fe3O4-Biochar",
    "GFM",
    "LLAC",
    "MOBAC",
    "Mg_Biochar_BSB",
    "NiO",
    "PC",
    "PM_Biochar",
    "PSh",
    "RH",
    "RHB",
    "Resin IRA96",
    "S-nZVI@H",
    "TWB",
    "WASAC",
    "WST",
    "ZnCl2_AC",
    "f-MWCNT"
])

# Full names shown in dropdown
ADSORBENT_DISPLAY_MAP = {
    "AC-Fe₃O₄": "Activated Carbon - Fe₃O₄ Composite",
    "ACI": "Activated Carbon (Sample I)",
    "ACII": "Activated Carbon (Sample II)",
    "AEBB": "Alginate Entrapped Biochar Beads",
    "ATW": "Acid Treated Wood",
    "ActivatedCarbon": "Activated Carbon",
    "Aspergillus niger": "Aspergillus niger Biomass",
    "BC450": "Biochar Prepared at 450°C",
    "BMBC": "Ball-Milled Biochar",
    "BM_WB": "Ball-Milled Wood Biochar",
    "Banana_AC": "Banana Peel Activated Carbon",
    "Bentonite": "Bentonite Clay",
    "Bentonite-Fe₃O₄": "Fe₃O₄ Modified Bentonite",
    "BoneChar_ZnO": "ZnO Modified Bone Char",
    "CCWB": "Chemically Converted Waste Biomass",
    "Corn_Biochar": "Corn Residue Biochar",
    "Corncob AC": "Corncob Activated Carbon",
    "CuONP": "Copper Oxide Nanoparticles",
    "Eichhornia_AC": "Eichhornia Activated Carbon",
    "Eucalyptus_AC": "Eucalyptus Activated Carbon",
    "Fe304@AC": "Fe₃O₄ Supported on Activated Carbon",
    "Fe3O4-Biochar": "Fe₃O₄ Modified Biochar",
    "GFM": "Graphene-Based Functional Material",
    "LLAC": "Low-Lignin Activated Carbon",
    "MOBAC": "Modified Orange Peel Biochar Activated Carbon",
    "Mg_Biochar_BSB": "Magnesium Modified Biochar",
    "NiO": "Nickel Oxide Nanoparticles",
    "PC": "Pine Cone Adsorbent",
    "PM_Biochar": "Plant Material Biochar",
    "PSh": "Peanut Shell Adsorbent",
    "RH": "Rice Husk",
    "RHB": "Rice Husk Biochar",
    "Resin IRA96": "Amberlite IRA-96 Resin",
    "S-nZVI@H": "Supported Nanoscale Zero-Valent Iron",
    "TWB": "Tea Waste Biochar",
    "WASAC": "Waste Activated Sludge Activated Carbon",
    "WST": "Wood Sawdust Treated Adsorbent",
    "ZnCl2_AC": "ZnCl₂ Activated Carbon",
    "f-MWCNT": "Functionalized Multi-Walled Carbon Nanotubes"
}

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    error = None
    selected_adsorbent = None

    if request.method == "POST":
        try:
            adsorbent = request.form["adsorbent"].strip()
            selected_adsorbent = adsorbent

            time = float(request.form["time"])
            initial_concentration = float(request.form["initial_concentration"])
            ph = float(request.form["ph"])
            dosage = float(request.form["dosage"])
            temperature = float(request.form["temperature"])

            # Backend validation
            if adsorbent == "":
                error = "Please select an adsorbent."
            elif adsorbent not in ADSORBENT_OPTIONS:
                error = "Selected adsorbent is not in the trained model list."
            elif not (0 <= ph <= 14):
                error = "pH must be between 0 and 14."
            elif time < 0:
                error = "Time cannot be negative."
            elif initial_concentration < 0:
                error = "Initial concentration cannot be negative."
            elif dosage < 0:
                error = "Dosage cannot be negative."
            elif temperature < 0:
                error = "Temperature cannot be negative."
            else:
                new_data = pd.DataFrame([{
                    "Adsorbent": adsorbent,  # short name still sent to model
                    "Time": time,
                    "Initial_Concentration": initial_concentration,
                    "pH": ph,
                    "Dosage": dosage,
                    "Temperature": temperature
                }])

                X_new = preprocessor.transform(new_data)
                if hasattr(X_new, "toarray"):
                    X_new = X_new.toarray()

                y_pred_scaled = model.predict(X_new, verbose=0)
                y_pred = y_scaler.inverse_transform(y_pred_scaled)

                prediction = round(float(y_pred[0][0]), 2)
                prediction = max(0, min(100, prediction))

        except ValueError:
            error = "Please enter valid numeric input values."
        except Exception as e:
            error = str(e)

    return render_template(
        "index.html",
        prediction=prediction,
        error=error,
        adsorbent_options=ADSORBENT_OPTIONS,
        adsorbent_display_map=ADSORBENT_DISPLAY_MAP,
        selected_adsorbent=selected_adsorbent
    )

if __name__ == "__main__":
    app.run(debug=True)