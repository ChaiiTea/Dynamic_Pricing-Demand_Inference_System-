from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

PRICING_MODEL_PATH     = os.getenv("PRICING_MODEL_PATH",      "models/pricing_model.joblib")
DEMAND_MODEL_PATH      = os.getenv("DEMAND_MODEL_PATH",       "models/demand_model.joblib")
DEMAND_ENCODER_PATH    = os.getenv("DEMAND_ENCODER_PATH",     "models/demand_label_encoder.joblib")
LOCATION_METADATA_PATH = os.getenv("LOCATION_METADATA_PATH",  "data/location_metadata.json")

def build_demand_features(
    pickup_location: str,
    pickup_zone: str,
    hour: int,
    day_of_week: int,
) -> pd.DataFrame:
    is_rush    = int(hour in [7, 8, 9, 17, 18, 19, 20])
    is_weekend = int(day_of_week >= 5)
    return pd.DataFrame([{
        'Pickup_Location': pickup_location,
        'Pickup_Zone':     pickup_zone,
        'Hour':            hour,
        'Day_of_Week':     day_of_week,
        'Is_Rush_Hour':    is_rush,
        'Is_Weekend':      is_weekend,
    }])

def build_pricing_features(
    pickup_location: str,
    drop_location: str,
    pickup_zone: str,
    vehicle_type: str,
    time_of_booking: str,
    loyalty_status: str,
    distance_km: float,
    hour: int,
    day_of_week: int,
    number_of_riders: int,
    number_of_drivers: int,
    average_ratings: float,
    number_of_past_rides: int,
) -> pd.DataFrame:
    dsr        = number_of_riders / max(number_of_drivers, 1)
    is_rush    = int(hour in [7, 8, 9, 17, 18, 19, 20])
    is_weekend = int(day_of_week >= 5)
    return pd.DataFrame([{
        'Pickup_Location':         pickup_location,
        'Drop_Location':           drop_location,
        'Pickup_Zone':             pickup_zone,
        'Vehicle_Type':            vehicle_type,
        'Time_of_Booking':         time_of_booking,
        'Customer_Loyalty_Status': loyalty_status,
        'Ride_Distance_km':        distance_km,
        'Hour':                    hour,
        'Day_of_Week':             day_of_week,
        'Number_of_Riders':        number_of_riders,
        'Number_of_Drivers':       number_of_drivers,
        'DSR':                     dsr,
        'Is_Rush_Hour':            is_rush,
        'Is_Weekend':              is_weekend,
        'Average_Ratings':         average_ratings,
        'Number_of_Past_Rides':    number_of_past_rides,
    }])

def hour_to_time_slot(hour: int) -> str:
    if 6  <= hour < 10: return 'Morning'
    if 10 <= hour < 16: return 'Afternoon'
    if 16 <= hour < 21: return 'Evening'
    return 'Night'

def demand_level_to_riders_drivers(demand_level: str) -> tuple[int, int]:
    mapping = {
        'Low':  (30, 45),
        'Mid':  (60, 25),
        'High': (85, 12),
    }
    return mapping.get(demand_level, (60, 25))

class AppState:
    pricing_model:   Any  = None
    demand_model:    Any  = None
    demand_encoder:  Any  = None
    distance_matrix: dict = {}
    location_zone:   dict = {}

state = AppState()

@asynccontextmanager
async def lifespan(app: FastAPI):
    for path, label in [
        (PRICING_MODEL_PATH,     "Pricing model"),
        (DEMAND_MODEL_PATH,      "Demand model"),
        (DEMAND_ENCODER_PATH,    "Demand encoder"),
        (LOCATION_METADATA_PATH, "Location metadata"),
    ]:
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"{label} not found at '{path}'. "
                "Run both training notebooks first."
            )

    state.pricing_model  = joblib.load(PRICING_MODEL_PATH)
    state.demand_model   = joblib.load(DEMAND_MODEL_PATH)
    state.demand_encoder = joblib.load(DEMAND_ENCODER_PATH)

    with open(LOCATION_METADATA_PATH) as f:
        meta = json.load(f)
    state.distance_matrix = meta['distance_matrix']
    state.location_zone   = meta['location_zone']

    print(f"[startup] All models and metadata loaded ✓")
    print(f"[startup] Known locations: {len(state.distance_matrix)}")
    yield
    print("[shutdown] Releasing resources.")

app = FastAPI(
    title="Bangalore Dynamic Pricing Engine",
    description=(
        "Predicts ride fare from pickup + drop + vehicle type. "
        "Demand is inferred automatically from current time. "
        "Surge pricing is applied based on predicted demand/supply ratio."
    ),
    version="2.0.0",
    lifespan=lifespan,
)

#Schemas
VALID_VEHICLES = ['Bike', 'eBike', 'Auto', 'Mini', 'Prime Sedan', 'Prime SUV', 'Premium']
VALID_LOYALTY  = ['Regular', 'Silver', 'Gold']

class PredictRequest(BaseModel):
    pickup_location:      str   = Field(...,            example="Koramangala")
    drop_location:        str   = Field(...,            example="Whitefield")
    vehicle_type:         str   = Field(...,            example="Prime Sedan")
    loyalty_status:       str   = Field("Regular",      example="Silver")
    average_ratings:      float = Field(4.2, ge=3.5, le=5.0)
    number_of_past_rides: int   = Field(10,  ge=0,   le=100)

class PredictResponse(BaseModel):
    pickup_location:  str
    drop_location:    str
    vehicle_type:     str
    distance_km:      float
    demand_level:     str
    surge_multiplier: float
    base_fare:        float
    final_price:      float
    time_of_booking:  str
    pricing_zone:     str

#Endpoints
@app.get("/health", tags=["ops"])
def health():
    if state.pricing_model is None:
        raise HTTPException(503, "Models not loaded")
    return {
        "status": "ok",
        "known_locations": len(state.distance_matrix),
        "vehicles_supported": VALID_VEHICLES,
    }

@app.get("/locations", tags=["info"])
def list_locations():
    return {
        "locations": sorted(state.distance_matrix.keys()),
        "count": len(state.distance_matrix),
    }

@app.post("/predict", response_model=PredictResponse, tags=["inference"])
def predict(request: PredictRequest) -> PredictResponse:
    pickup = request.pickup_location.strip()
    drop   = request.drop_location.strip()

    if pickup not in state.distance_matrix:
        raise HTTPException(422,
            f"Unknown pickup: '{pickup}'. Call GET /locations for valid options.")
    if drop not in state.distance_matrix:
        raise HTTPException(422,
            f"Unknown drop: '{drop}'. Call GET /locations for valid options.")
    if pickup == drop:
        raise HTTPException(422, "Pickup and drop cannot be the same location.")
    if request.vehicle_type not in VALID_VEHICLES:
        raise HTTPException(422,
            f"Invalid vehicle_type. Valid options: {VALID_VEHICLES}")
    if request.loyalty_status not in VALID_LOYALTY:
        raise HTTPException(422,
            f"Invalid loyalty_status. Valid options: {VALID_LOYALTY}")

    # ── Distance + zone ───────────────────────────────────────────────────────
    distance_km = state.distance_matrix[pickup][drop]
    pickup_zone = state.location_zone.get(pickup, 'Suburban')

    # ── Time ──────────────────────────────────────────────────────────────────
    now         = datetime.now()
    hour        = now.hour
    day_of_week = now.weekday()
    time_slot   = hour_to_time_slot(hour)

    # ── Step 1: Demand prediction ─────────────────────────────────────────────
    try:
        demand_feat  = build_demand_features(pickup, pickup_zone, hour, day_of_week)
        demand_enc   = state.demand_model.predict(demand_feat)
        demand_level = state.demand_encoder.inverse_transform(demand_enc)[0]
    except Exception as exc:
        raise HTTPException(500, f"Demand model error: {exc}")

    # ── Step 2: Riders/drivers from demand level ──────────────────────────────
    num_riders, num_drivers = demand_level_to_riders_drivers(demand_level)
    dsr = num_riders / max(num_drivers, 1)

    # ── Step 3: Surge multiplier (mirrors training formula exactly) ───────────
    surge = 1.0
    if dsr > 2:  surge *= 1.10
    if dsr > 3:  surge *= 1.20
    if dsr > 5:  surge *= 1.35
    if dsr > 8:  surge *= 1.50
    if dsr > 12: surge *= 1.75
    surge = round(surge, 4)

    # ── Step 4: Final price prediction ────────────────────────────────────────
    try:
        pricing_feat = build_pricing_features(
            pickup_location      = pickup,
            drop_location        = drop,
            pickup_zone          = pickup_zone,
            vehicle_type         = request.vehicle_type,
            time_of_booking      = time_slot,
            loyalty_status       = request.loyalty_status,
            distance_km          = distance_km,
            hour                 = hour,
            day_of_week          = day_of_week,
            number_of_riders     = num_riders,
            number_of_drivers    = num_drivers,
            average_ratings      = request.average_ratings,
            number_of_past_rides = request.number_of_past_rides,
        )
        final_price = float(np.round(
            state.pricing_model.predict(pricing_feat)[0], 2
        ))
    except Exception as exc:
        raise HTTPException(500, f"Pricing model error: {exc}")

    base_fare = round(final_price / surge, 2)

    return PredictResponse(
        pickup_location  = pickup,
        drop_location    = drop,
        vehicle_type     = request.vehicle_type,
        distance_km      = round(distance_km, 2),
        demand_level     = demand_level,
        surge_multiplier = surge,
        base_fare        = base_fare,
        final_price      = final_price,
        time_of_booking  = time_slot,
        pricing_zone     = pickup_zone,
    )

@app.post("/predict/simulate", tags=["testing"])
def predict_simulate(request: PredictRequest, hour: int = 8):
    """Simulate a prediction at a specific hour for testing."""
    # Same as /predict but with injected hour instead of server time
    pickup = request.pickup_location.strip()
    drop   = request.drop_location.strip()
    
    distance_km = state.distance_matrix[pickup][drop]
    pickup_zone = state.location_zone.get(pickup, 'Suburban')
    day_of_week = 1  # Tuesday — weekday rush
    time_slot   = hour_to_time_slot(hour)

    demand_feat  = build_demand_features(pickup, pickup_zone, hour, day_of_week)
    demand_enc   = state.demand_model.predict(demand_feat)
    demand_level = state.demand_encoder.inverse_transform(demand_enc)[0]

    num_riders, num_drivers = demand_level_to_riders_drivers(demand_level)
    dsr = num_riders / max(num_drivers, 1)

    surge = 1.0
    if dsr > 2:  surge *= 1.10
    if dsr > 3:  surge *= 1.20
    if dsr > 5:  surge *= 1.35
    if dsr > 8:  surge *= 1.50
    if dsr > 12: surge *= 1.75
    surge = round(surge, 4)

    pricing_feat = build_pricing_features(
        pickup, drop, pickup_zone, request.vehicle_type,
        time_slot, request.loyalty_status, distance_km,
        hour, day_of_week, num_riders, num_drivers,
        request.average_ratings, request.number_of_past_rides,
    )
    final_price = float(np.round(state.pricing_model.predict(pricing_feat)[0], 2))
    base_fare   = round(final_price / surge, 2)

    return {**PredictResponse(
        pickup_location=pickup, drop_location=drop,
        vehicle_type=request.vehicle_type, distance_km=round(distance_km,2),
        demand_level=demand_level, surge_multiplier=surge,
        base_fare=base_fare, final_price=final_price,
        time_of_booking=time_slot, pricing_zone=pickup_zone,
    ).dict(), "simulated_hour": hour}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8001, reload=True)