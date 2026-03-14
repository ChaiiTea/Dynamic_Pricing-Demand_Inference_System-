# Bangalore Dynamic Pricing Engine

A two-model ML system that predicts ride fares with real-time surge pricing —
given only a pickup location, drop location, and vehicle type.

Demand is inferred automatically from the time of day. Surge multipliers up to
1.78x are applied based on the predicted demand/supply ratio. The same route
costs nearly twice as much during rush hour as it does at 2am — which is
exactly how Uber's pricing works.

---

## How It Works

```
User sends: { pickup, drop, vehicle_type }
                      │
                      ▼
        Step 1 — Distance Matrix
        Koramangala → Whitefield = 14.13 km
                      │
                      ▼
        Step 2 — Demand Model (classifier)
        Input : pickup location + hour + day of week
        Output: Low / Mid / High demand
                      │
                      ▼
        Step 3 — Surge Calculation
        Low  → DSR ~0.67 → 1.00x multiplier
        Mid  → DSR ~2.4  → 1.10x multiplier
        High → DSR ~7.1  → 1.78x multiplier
                      │
                      ▼
        Step 4 — Pricing Model (regressor)
        Input : distance + vehicle + demand + time + zone
        Output: Final price in ₹
```

---

## Project Structure

```
project/
├── data/
│   ├── bangalore_rides_100k.csv      # 100k synthetic ride records
│   └── location_metadata.json        # Distance matrix + zone classifications
├── models/                           # Populated after training
│   ├── demand_model.joblib
│   ├── demand_label_encoder.joblib
│   └── pricing_model.joblib
├── train_demand_model.py             # Notebook: trains demand classifier
├── train_pricing_model.py            # Notebook: trains pricing regressor
├── main.py                           # FastAPI application
├── debug_pipeline.py                 # Diagnostic script
├── requirements.txt
└── README.md
```

---

## Setup

**1. Clone and create a virtual environment**
```bash
git clone <your-repo-url>
cd <project-folder>
python -m venv venv

# Windows
venv\Scripts\activate

# Mac/Linux
source venv/bin/activate
```

**2. Install dependencies**
```bash
pip install -r requirements.txt
```

> **Important:** The project was built and tested with `scikit-learn==1.5.0`.
> Using a different version will cause model loading errors. Do not upgrade
> scikit-learn without retraining and resaving all models.

---

## Training

Run the training scripts in order. Both scripts expect the `data/` folder to
exist with the CSV and JSON files in place.

**Step 1 — Train the demand classifier**
```bash
python train_demand_model.py
```
Produces:
- `models/demand_model.joblib`
- `models/demand_label_encoder.joblib`

**Step 2 — Train the pricing model**
```bash
python train_pricing_model.py
```
Produces:
- `models/pricing_model.joblib`

---

## Running the API

```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

Interactive docs available at: `http://localhost:8000/docs`

---

## API Endpoints

### `POST /predict`
Predict the fare for a ride right now (uses server clock for time).

**Request:**
```json
{
  "pickup_location": "Koramangala",
  "drop_location": "Whitefield",
  "vehicle_type": "Prime Sedan",
  "loyalty_status": "Regular",
  "average_ratings": 4.2,
  "number_of_past_rides": 10
}
```

**Response:**
```json
{
  "pickup_location": "Koramangala",
  "drop_location": "Whitefield",
  "vehicle_type": "Prime Sedan",
  "distance_km": 14.13,
  "demand_level": "High",
  "surge_multiplier": 1.782,
  "base_fare": 316.64,
  "final_price": 564.26,
  "time_of_booking": "Morning",
  "pricing_zone": "Urban"
}
```

### `POST /predict/simulate?hour=8`
Same as `/predict` but with an injected hour — useful for testing surge
pricing without waiting for rush hour.

### `GET /locations`
Returns all 50 supported pickup and drop locations.

### `GET /health`
Liveness check. Returns 200 when models are loaded.

---

## Supported Values

**Vehicle types:**
`Bike`, `eBike`, `Auto`, `Mini`, `Prime Sedan`, `Prime SUV`, `Premium`

**Locations (50 Bangalore areas):**
Call `GET /locations` for the full list.

**Loyalty status:**
`Regular`, `Silver`, `Gold`

---

## Model Performance

### Demand Classifier
| Metric | Value |
|---|---|
| Accuracy | 82% |
| Cross-val accuracy | 82% ± 0.001 |
| High demand F1 | 0.83 |
| Low demand F1 | 0.93 |
| Mid demand F1 | 0.65 |

Mid demand (shoulder hours) is the weakest class — this is expected because
the transition periods between rush and off-peak are genuinely ambiguous.

### Pricing Model
| Metric | Value |
|---|---|
| R² | 0.9970 |
| MAE | ₹9.85 |
| RMSE | ₹17.27 |
| MAPE | 4.76% |

**Surge pricing validation — same route, different demand:**

| DSR Bucket | Mean Actual | Mean Predicted |
|---|---|---|
| Low | ₹189 | ₹188 |
| Mid | ₹236 | ₹236 |
| High | ₹532 | ₹532 |

---

## Dataset

The dataset (`bangalore_rides_100k.csv`) is synthetic, generated to reflect
realistic Bangalore ride-sharing patterns:

- 50 real Bangalore locations with haversine distances
- Vehicle pricing based on real Ola/Uber rate cards
- Demand deliberately correlated with time of day:
  - Rush hours (7-10am, 5-8pm): 75-100 riders, 5-20 drivers
  - Shoulder hours: 45-75 riders, 15-40 drivers
  - Off-peak: 20-45 riders, 35-89 drivers
- Surge multipliers up to 1.75x applied to high DSR rides

The raw Bookings.csv (103k real Ola rides from Bangalore) was used to source
real location names, vehicle types, and validate that the synthetic
distributions are plausible.

---

## Known Limitations

- Distance matrix uses straight-line haversine distance, not road distance.
  Real distances would be 20-30% higher depending on route.
- Demand model has 65% F1 on Mid demand (shoulder hours) due to genuine
  ambiguity at the boundary between rush and off-peak periods.
- Extreme surge events (DSR > 12) have higher prediction error — these
  represent rare events with limited training examples.
- No weather, events, or traffic data — all of which Uber uses in production.

---

## Debugging

If you get model loading errors:

```bash
python debug_pipeline.py
```

This runs 8 checks without starting the API and tells you exactly what is
wrong and how to fix it.

The most common issue is a scikit-learn version mismatch between the
environment used for training and the environment running the API.
Always use `scikit-learn==1.5.0` in both.
