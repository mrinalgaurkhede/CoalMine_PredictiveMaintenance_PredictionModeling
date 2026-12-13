
from pydantic import BaseModel, Field


class CoalMineInput(BaseModel):

    vibration_rms: float = Field(ge=0)
    vibration_peak: float = Field(ge=0)
    vibration_kurtosis: float
    vibration_crest_factor: float = Field(ge=0)

    bpfo_amplitude: float = Field(ge=0)
    bpfi_amplitude: float = Field(ge=0)
    bsf_amplitude: float = Field(ge=0)
    ftf_amplitude: float = Field(ge=0)

    bearing_temperature: float
    acoustic_level: float = Field(ge=0)
    rotational_speed: float = Field(ge=0)
    ambient_temperature: float

    humidity: float = Field(ge=0, le=100)
    dust_concentration: float = Field(ge=0)
    moisture_level: float = Field(ge=0)

    operating_hours: float = Field(ge=0)
    conveyor_load: float = Field(ge=0)
    belt_speed: float = Field(ge=0)
    motor_current: float = Field(ge=0)

    lubrication_age_hours: float = Field(ge=0)
    last_maintenance_hours: float = Field(ge=0)
    previous_failure_count: int = Field(ge=0)
    seal_condition_score: float = Field(ge=0)
    bearing_age_months: float = Field(ge=0)


class PredictionResponse(BaseModel):

    prediction: int
    result: str
