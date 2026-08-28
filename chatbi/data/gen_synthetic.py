"""生成合成销售数据集（SQLite）。

覆盖 2025-01-01 至 2026-08-24，约 6 万条订单明细，确定性种子保证可复现。
表结构对齐语义层 semantic/sales_domain.yaml：
  dwd_order_detail  订单明细事实表
  dwd_promo_detail  订单-促销活动（一单多活动，用于 fan-out 检测演示）
"""
from __future__ import annotations

import random
import sqlite3
from datetime import date, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
DB_PATH = HERE / "sales.db"

REGION_TREE = {
    "华东": {"省份": ["上海", "江苏", "浙江"], "城市": {"上海": ["上海"], "江苏": ["南京", "苏州"], "浙江": ["杭州", "宁波"]}},
    "华南": {"省份": ["广东", "福建"], "城市": {"广东": ["广州", "深圳"], "福建": ["福州", "厦门"]}},
    "华北": {"省份": ["北京", "河北"], "城市": {"北京": ["北京"], "河北": ["石家庄", "唐山"]}},
    "西南": {"省份": ["四川", "重庆"], "城市": {"四川": ["成都"], "重庆": ["重庆"]}},
}
CATEGORIES = {"手机": ["品牌A", "品牌B"], "电脑": ["品牌A", "品牌C"], "配件": ["品牌B", "品牌C"]}
CHANNELS = ["线上", "线下", "分销"]
PROMOS = ["满减", "秒杀", "直播专享"]

START = date(2025, 1, 1)
END = date(2026, 8, 24)
N_ORDERS = 60_000
SEED = 20260825

DDL = """
DROP TABLE IF EXISTS dwd_order_detail;
DROP TABLE IF EXISTS dwd_promo_detail;
CREATE TABLE dwd_order_detail (
    order_id     TEXT PRIMARY KEY,
    pay_date     TEXT NOT NULL,
    region       TEXT NOT NULL,
    province     TEXT NOT NULL,
    city         TEXT NOT NULL,
    category     TEXT NOT NULL,
    brand        TEXT NOT NULL,
    channel      TEXT NOT NULL,
    order_status TEXT NOT NULL,          -- paid / unpaid / refunded
    is_refund    INTEGER NOT NULL,
    pay_amount   REAL NOT NULL,
    cost_amount  REAL NOT NULL,
    quantity     INTEGER NOT NULL,
    customer_id  TEXT NOT NULL
);
CREATE TABLE dwd_promo_detail (
    order_id   TEXT NOT NULL,
    promo_name TEXT NOT NULL
);
CREATE INDEX idx_order_date ON dwd_order_detail(pay_date);
CREATE INDEX idx_order_region ON dwd_order_detail(region);
"""


def main() -> None:
    rng = random.Random(SEED)
    days = (END - START).days + 1
    regions = list(REGION_TREE)
    categories = list(CATEGORIES)

    rows: list[tuple] = []
    promo_rows: list[tuple] = []
    for i in range(N_ORDERS):
        d = START + timedelta(days=rng.randrange(days))
        region = rng.choices(regions, weights=[40, 25, 20, 15])[0]
        province = rng.choice(REGION_TREE[region]["省份"])
        city = rng.choice(REGION_TREE[region]["城市"][province])
        category = rng.choices(categories, weights=[50, 30, 20])[0]
        brand = rng.choice(CATEGORIES[category])
        channel = rng.choices(CHANNELS, weights=[60, 25, 15])[0]
        status = rng.choices(["paid", "unpaid", "refunded"], weights=[88, 6, 6])[0]
        is_refund = 1 if status == "refunded" else 0
        base = {"手机": 3200, "电脑": 5200, "配件": 180}[category]
        pay_amount = round(rng.lognormvariate(0, 0.45) * base, 2)
        cost_amount = round(pay_amount * rng.uniform(0.58, 0.82), 2)
        quantity = rng.choices([1, 2, 3], weights=[80, 15, 5])[0]
        customer_id = f"C{rng.randrange(5000):05d}"
        order_id = f"O{i:07d}"
        rows.append((order_id, d.isoformat(), region, province, city, category, brand,
                     channel, status, is_refund, pay_amount, cost_amount, quantity, customer_id))
        if status == "paid" and rng.random() < 0.35:
            for promo in rng.sample(PROMOS, k=rng.choice([1, 1, 2])):
                promo_rows.append((order_id, promo))

    if DB_PATH.exists():
        DB_PATH.unlink()
    conn = sqlite3.connect(DB_PATH)
    try:
        conn.executescript(DDL)
        conn.executemany("INSERT INTO dwd_order_detail VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
        conn.executemany("INSERT INTO dwd_promo_detail VALUES (?,?)", promo_rows)
        conn.commit()
        n_orders = conn.execute("SELECT COUNT(*) FROM dwd_order_detail").fetchone()[0]
        n_promo = conn.execute("SELECT COUNT(*) FROM dwd_promo_detail").fetchone()[0]
    finally:
        conn.close()
    print(f"ok: {DB_PATH} orders={n_orders} promo_rows={n_promo}")


if __name__ == "__main__":
    main()
