# Guardian Forest AI: Spatio-Temporal Surveillance 🌲🛰️

**Guardian Forest AI** is a deep-learning-powered system designed to detect illegal logging and forest fires using satellite imagery. Unlike traditional methods that look at a single photo, this system "watches" the forest over time to distinguish between seasonal changes and actual environmental destruction.

---

## 🌟 The Vision
Deforestation often goes unnoticed until it's too late. This project provides a **proactive monitoring tool** for Forest Departments. By using AI to scan vast areas of land automatically, we can reduce response times and protect critical ecosystems before they vanish.

---

## 🧠 Technical Architecture
The system uses a **Hybrid CNN-LSTM** model to process satellite data as a sequence:

* **CNN (Convolutional Neural Network):** Acts as the "Eyes" to identify spatial features like canopy density, smoke, or soil clearings.
* **LSTM (Long Short-Term Memory):** Acts as the "Brain" to remember what the forest looked like months ago, allowing the AI to detect a transition from "Healthy" to "Disturbed."
* **Sensor Fusion:** Combines **Sentinel-2 (Optical)** color data with **Sentinel-1 (SAR Radar)**, which can see through clouds and smoke.



---

## 🛠️ Tech Stack
* **Language:** Python
* **Satellite Engine:** Google Earth Engine (GEE)
* **Deep Learning:** TensorFlow / Keras
* **Geospatial Tools:** Geemap, PostGIS
* **Data Processing:** NumPy, PIL

---

## 📊 How It Works
1.  **Input:** Provide a specific Latitude and Longitude.
2.  **Harvesting:** The script pulls a 3-step time sequence of satellite data via the Earth Engine API.
3.  **Analysis:** The AI classifies the area as **HEALTHY**, **FIRE**, or **LOGGING**.
4.  **Reporting:** A side-by-side visual report is generated, highlighting specific pixels where vegetation has been lost.



---

## 🚀 Future Roadmap
* **District-Level Scanning:** Moving from point-monitoring to scanning entire districts using a tiling strategy.
* **Department Dashboards:** Role-based access for District Forest Officers (DFOs) to manage local alerts.
* **Automated Alerts:** SMS/Email integration for real-time reporting of detected fires.

---

## 📝 Setup & Requirements
To run this project, you will need:
- A Google Cloud Project with **Earth Engine API** enabled.
- A valid `Project ID` from the Google Cloud Console.
- Python environment with the libraries listed in `requirements.txt`.

---
*Developed as a Technical Venture Project for AI-Driven Environmental Sustainability.*
