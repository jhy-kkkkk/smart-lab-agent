from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.common.response import Response
from app.database import get_db
from app.schemas.auth import LoginRequest, RegisterRequest
from app.services import auth_service
from fastapi.security import OAuth2PasswordRequestForm
from fastapi.responses import JSONResponse
from app.common.exceptions import BusinessException

router = APIRouter(prefix="/auth", tags=["权限验证"])


@router.post("/login")
def login(data: LoginRequest, db: Session = Depends(get_db)):
    result = auth_service.login(db, data)
    return Response.success(message="登录成功", data=result)


@router.post("/register")
def register(data: RegisterRequest, db: Session = Depends(get_db)):
    auth_service.register(db, data)
    return Response.success(message="注册成功")


@router.post("/token")
def token(
    form: OAuth2PasswordRequestForm = Depends(),
    db: Session = Depends(get_db),
):
    """仅供 Swagger Authorize 使用；前端仍调用原来的 /api/auth/login。"""
    try:
        result = auth_service.login(
            db,
            LoginRequest(
                username=form.username,
                password=form.password,
            ),
        )
    except BusinessException as exc:
        return JSONResponse(
            status_code=400,
            content={
                "error": "invalid_grant",
                "error_description": exc.message,
            },
        )

    return {
        "access_token": result.token,
        "token_type": "bearer",
    }
