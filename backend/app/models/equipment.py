from sqlalchemy import ForeignKey, Integer, String
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base
from app.models.lab import Lab


class Equipment(Base):
    __tablename__ = "equipments"
    __table_args__ = {"comment": "实验室设备表"}

    lab_id: Mapped[int] = mapped_column(
        ForeignKey("labs.id"), comment="所属实验室", nullable=False
    )
    name: Mapped[str] = mapped_column(String(50), comment="设备名称", nullable=False)
    description: Mapped[str | None] = mapped_column(
        String(500), comment="说明", nullable=True
    )
    img: Mapped[str | None] = mapped_column(String(200), comment="图片", nullable=True)
    spec: Mapped[str | None] = mapped_column(
        String(100), comment="型号规格", nullable=True
    )
    quantity: Mapped[int] = mapped_column(Integer, comment="数量", default=1)
    status: Mapped[int] = mapped_column(default=1, comment="状态：0-维修，1-正常")
    category: Mapped[str | None] = mapped_column(
        String(50),
        nullable=True,
        comment="设备品类编码（用于跨实验室同类替代推荐），如 gpu/depth_camera/centrifuge",
    )
    required_cert: Mapped[str | None] = mapped_column(
        String(100), nullable=True, comment="操作准入资质编码"
    )
    max_duration_hours: Mapped[int] = mapped_column(
        Integer, default=4, nullable=False, comment="单次预约最大允许时长（小时）"
    )

    lab: Mapped[Lab] = relationship()
