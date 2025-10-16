import pandas as pd
import numpy as np

# Define possible values for each column based on the original dataset
eating_behavior_opts = ["normal", "less", "not eating", "overeating"]
water_intake_opts = ["normal", "more", "less"]
bad_smell_opts = ["none", "mouth", "body", "urine"]
vomiting_opts = ["no", "once", "frequent", "after eating"]
stool_condition_opts = ["normal", "diarrhea", "hard", "none", "bloody"]
stomach_state_opts = ["normal", "bloated", "tight", "gurgling"]
mouth_injury_opts = ["no", "yes", "bleeding", "ulcer"]
ingestion_opts = ["no", "bones", "plastic", "cloth", "unknown"]
diagnoses = ["Gastrointestinal Issue", "Oral Injury", "Obstruction (Foreign Body)", "Mild Indigestion", "Healthy"]

# Define probabilities for each diagnosis (adjusted to include rare cases)
diagnosis_probs = {
    "Gastrointestinal Issue": 0.35,  # Common
    "Oral Injury": 0.15,             # Rare
    "Obstruction (Foreign Body)": 0.15,  # Rare
    "Mild Indigestion": 0.20,        # Common
    "Healthy": 0.15                  # Common
}

# Define symptom probabilities based on diagnosis for logical consistency
symptom_probs = {
    "Gastrointestinal Issue": {
        "vomiting": ["frequent", "after eating", "once"],
        "stool_condition": ["diarrhea", "bloody"],
        "stomach_state": ["bloated", "gurgling"]
    },
    "Oral Injury": {
        "bad_smell": ["mouth"],
        "mouth_injury": ["yes", "bleeding", "ulcer"]
    },
    "Obstruction (Foreign Body)": {
        "ingestion_history": ["bones", "plastic", "cloth"],
        "stomach_state": ["bloated", "tight"]
    },
    "Mild Indigestion": {
        "eating_behavior": ["less"],
        "stomach_state": ["gurgling", "bloated"]
    },
    "Healthy": {
        "eating_behavior": ["normal"],
        "water_intake": ["normal"],
        "bad_smell": ["none"],
        "vomiting": ["no"],
        "stool_condition": ["normal"],
        "stomach_state": ["normal"],
        "mouth_injury": ["no"],
        "ingestion_history": ["no"]
    }
}

# Function to generate a unique case_id
def generate_case_id(index):
    return f"CASE-20250629-{str(index + 1).zfill(4)}"

# Function to generate a row based on diagnosis
def generate_row(diagnosis, index):
    row = {"case_id": generate_case_id(index)}
    for col in ["eating_behavior", "water_intake", "bad_smell", "vomiting", "stool_condition", "stomach_state", "mouth_injury", "ingestion_history"]:
        if col in symptom_probs[diagnosis]:
            row[col] = np.random.choice(symptom_probs[diagnosis][col])
        else:
            row[col] = np.random.choice(globals()[col + "_opts"])
    row["image_path"] = f"images/case_{str(index + 1).zfill(4)}.jpg"  # Placeholder consistent with original
    row["predicted_diagnosis"] = diagnosis
    row["confidence_score"] = f"{np.random.randint(85, 101)}%"  # Matches original range (85-98%)
    return row

# Generate dataset
num_rows = 10000  # Adjust this number to enlarge the dataset as needed
data = []
for i in range(num_rows):
    diagnosis = np.random.choice(diagnoses, p=[diagnosis_probs[d] for d in diagnoses])
    row = generate_row(diagnosis, i)
    data.append(row)

# Create DataFrame
df = pd.DataFrame(data)

# Save to CSV
df.to_csv("large_cases_dataset.csv", index=False)

print(f"Generated {num_rows} rows and saved to 'large_cases_dataset.csv'")