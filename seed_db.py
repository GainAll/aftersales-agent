"""Seed a realistic local SQLite business DB and fault/warranty policy KB for AfterSales-Agent.

Run:
    python3 seed_db.py
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "aftersales.db"
POLICY_PATH = DATA_DIR / "policies.json"


def init_db(db_path: Path | None = None) -> None:
    target = db_path or DB_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        target.unlink()

    conn = sqlite3.connect(target)
    cur = conn.cursor()

    cur.executescript(
        """
        CREATE TABLE orders (
            order_id TEXT PRIMARY KEY,
            customer_name TEXT NOT NULL,
            customer_tier TEXT NOT NULL,         -- standard | vip
            product_model TEXT NOT NULL,
            category TEXT NOT NULL,              -- washer | fridge | dishwasher | oven
            purchase_date TEXT NOT NULL,         -- YYYY-MM-DD
            warranty_until TEXT NOT NULL,        -- YYYY-MM-DD
            order_amount REAL NOT NULL,
            order_status TEXT NOT NULL           -- delivered | refunded | cancelled
        );

        CREATE TABLE service_tickets (
            ticket_id TEXT PRIMARY KEY,
            order_id TEXT NOT NULL,
            issue_type TEXT NOT NULL,            -- repair | refund | consultation
            fault_code TEXT,
            description TEXT NOT NULL,
            refund_amount REAL DEFAULT 0,
            status TEXT NOT NULL,                -- open | pending_approval | approved | rejected | closed
            created_at TEXT NOT NULL,
            FOREIGN KEY (order_id) REFERENCES orders(order_id)
        );
        """
    )

    orders = [
        # In-warranty washer (classic E18 drain fault + high-value refund test)
        ("ORD-20260115-001", "张敏", "vip", "BSH-WGA254X00W 滚筒洗衣机", "washer", "2026-01-15", "2029-01-15", 4999.0, "delivered"),
        # Out-of-warranty fridge (tests expired-warranty guardrail)
        ("ORD-20220510-002", "李强", "standard", "BSH-KFN96VPEAC 对开门冰箱", "fridge", "2022-05-10", "2025-05-10", 8699.0, "delivered"),
        # In-warranty dishwasher with existing open ticket (tests duplicate-ticket check)
        ("ORD-20260820-003", "王芳", "standard", "BSH-SJ636X04JC 嵌入式洗碗机", "dishwasher", "2026-08-20", "2029-08-20", 6299.0, "delivered"),
        # In-warranty oven (tests small refund <= 500 auto-eligible vs > 500 HITL)
        ("ORD-20261001-004", "陈浩", "vip", "BSH-HBG6764S1W 嵌入式烤箱", "oven", "2026-10-01", "2029-10-01", 7499.0, "delivered"),
        # Already refunded order (tests policy rejection on duplicate refund)
        ("ORD-20260912-005", "赵雪", "standard", "BSH-WGA142000W 滚筒洗衣机", "washer", "2026-09-12", "2029-09-12", 3599.0, "refunded"),
    ]
    cur.executemany("INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", orders)

    tickets = [
        (
            "TKT-20261210-101",
            "ORD-20260820-003",
            "repair",
            "E15",
            "洗碗机底部积水报警 E15，已预约工程师上门检测",
            0.0,
            "open",
            "2026-12-10 14:20:00",
        ),
    ]
    cur.executemany("INSERT INTO service_tickets VALUES (?, ?, ?, ?, ?, ?, ?, ?)", tickets)

    conn.commit()
    conn.close()


def init_policies(policy_path: Path | None = None) -> None:
    target = policy_path or POLICY_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    policies = {
        "business_rules": {
            "auto_refund_limit_rmb": 500.0,
            "hitl_required_above_rmb": 500.0,
            "allow_free_repair_out_of_warranty": False,
            "prevent_duplicate_open_repair_ticket": True,
            "required_fields_for_repair_ticket": ["order_id", "fault_description", "contact_phone", "address"],
            "out_of_warranty_visit_fee_rmb": 80.0,
            "current_reference_date": "2026-12-15",
        },
        "fault_codes": [
            {
                "code": "E18",
                "category": "washer",
                "title": "排水超时 / 排水泵堵塞",
                "self_check_steps": [
                    "关闭电源，打开右下角排水泵过滤器盖板清理硬币或毛絮",
                    "检查排水管是否弯折或高于地面 100cm",
                    "清理后重启单脱水程序测试",
                ],
                "requires_technician_if_persists": True,
            },
            {
                "code": "E15",
                "category": "dishwasher",
                "title": "底盘漏水保护触发（AquaStop）",
                "self_check_steps": [
                    "立即关闭进水龙头并断电",
                    "切勿强行倾斜机器，需工程师上门检测密封圈与进水阀",
                ],
                "requires_technician_if_persists": True,
            },
            {
                "code": "E04",
                "category": "fridge",
                "title": "冷藏室温度传感器异常",
                "self_check_steps": [
                    "确认门封条是否闭合严密、风口未被食物遮挡",
                    "断电静置 10 分钟后重新通电观察",
                ],
                "requires_technician_if_persists": True,
            },
            {
                "code": "F21",
                "category": "oven",
                "title": "门锁微动开关异常",
                "self_check_steps": [
                    "等待腔体完全冷却后再尝试开启炉门",
                    "如屏幕持续显示 F21，需工程师检修门锁组件",
                ],
                "requires_technician_if_persists": True,
            },
        ],
        "warranty_terms": [
            "整机保修 3 年（以购机发票/订单日期起算），保修期内非人为故障免上门费与配件费。",
            "超过保修期仍可预约官方工程师上门，标准上门检测费 80 元，配件费按现场报价确认。",
            "已全额退款（order_status = refunded）或已取消的订单不可再次发起退款或免费保修。",
            "单笔赔付或配件退款金额 ≤ 500 元且在保修/合规范围内可自动建单；> 500 元必须转人工主管审批（HITL），客服不得直接承诺必退。",
        ],
    }
    target.write_text(json.dumps(policies, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    init_db()
    init_policies()
    print(f"Seeded SQLite DB: {DB_PATH}")
    print(f"Seeded Policy KB: {POLICY_PATH}")
