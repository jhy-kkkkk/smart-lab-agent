from pydantic import BaseModel, ConfigDict


class UserResponse(BaseModel):
    id: int
    username: str
    name: str
    role: str
    email: str | None = None
    phone: str | None = None
    avatar: str | None = None
    status: int
    department: str | None = None
    certifications: str | None = "[]"

    model_config = ConfigDict(from_attributes=True)


class UserUpdateRequest(BaseModel):
    password: str | None = None
    name: str | None = None
    email: str | None = None
    phone: str | None = None
    avatar: str | None = None
    role: str | None = None
    status: int | None = None
    department: str | None = None
    certifications: str | None = None


class PasswordUpdateRequest(BaseModel):
    old_password: str
    new_password: str


class UserCreateRequest(BaseModel):
    username: str
    password: str = "123"
    name: str | None = None
    email: str | None = None
    phone: str | None = None
    avatar: str | None = None
    role: str = "student"
    status: int = 1
    department: str | None = None
    certifications: str = "[]"
