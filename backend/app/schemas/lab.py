from pydantic import BaseModel, ConfigDict


class LabResponse(BaseModel):
    id: int
    name: str
    location: str | None = None
    capacity: int
    open_time: str | None = None
    close_time: str | None = None
    description: str | None = None
    img: str | None = None
    status: int
    category: str | None = None
    required_cert: str | None = None
    open_days: str | None = "1,2,3,4,5,6,7"

    model_config = ConfigDict(from_attributes=True)


class LabCreateRequest(BaseModel):
    name: str
    location: str | None = None
    capacity: int = 0
    open_time: str | None = None
    close_time: str | None = None
    description: str | None = None
    img: str | None = None
    status: int = 1
    category: str | None = None
    required_cert: str | None = None
    open_days: str = "1,2,3,4,5,6,7"


class LabUpdateRequest(BaseModel):
    name: str | None = None
    location: str | None = None
    capacity: int | None = None
    open_time: str | None = None
    close_time: str | None = None
    description: str | None = None
    img: str | None = None
    status: int | None = None
    category: str | None = None
    required_cert: str | None = None
    open_days: str | None = None
