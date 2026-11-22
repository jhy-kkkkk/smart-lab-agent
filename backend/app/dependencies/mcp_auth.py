"""MCP 请求鉴权：从 Authorization 中找出当前用户。"""

from sqlalchemy.orm import Session

from app.common.exceptions import BusinessException
from app.models.user import User
from app.utils.jwt import decode_access_token


def get_user_from_authorization(
    db: Session,
    authorization: str | None,
) -> User:
    """验证 Bearer Token，并返回当前有效用户。"""

    if not authorization:
        raise BusinessException(
            message="缺少 Authorization",
            code=401,
        )

    scheme, _, token = authorization.partition(" ")

    if scheme.lower() != "bearer" or not token.strip():
        raise BusinessException(
            message="登录凭证格式错误，应为 Bearer <token>",
            code=401,
        )

    try:
        payload = decode_access_token(token.strip())
    except Exception:
        raise BusinessException(
            message="登录已失效，请重新登录",
            code=401,
        )

    user_id = payload.get("user_id")
    if not user_id:
        raise BusinessException(
            message="无效的登录凭证",
            code=401,
        )

    user = (
        db.query(User)
        .filter(
            User.id == user_id,
            User.status == 1,
        )
        .first()
    )

    if user is None:
        raise BusinessException(
            message="用户不存在或已被禁用",
            code=401,
        )

    return user
