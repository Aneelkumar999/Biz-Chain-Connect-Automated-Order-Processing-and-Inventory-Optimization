# src/db.py  -- load Olist dataset into your BizChain DB structure
from pathlib import Path
from sqlalchemy import create_engine, text
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_FILE = PROJECT_ROOT / "data" / "bizchain.db"
DB_FILE.parent.mkdir(parents=True, exist_ok=True)  # ensure /data exists
DB_URL = f"sqlite:///{DB_FILE.as_posix()}"

engine = create_engine(DB_URL, echo=False)


def inventory_rows_by_sku(target_engine=None) -> dict:
    """Latest inventory snapshot per SKU."""
    eng = target_engine or engine
    with eng.connect() as conn:
        rows = conn.execute(
            text(
                "SELECT sku, on_hand, reserved, date FROM ("
                "  SELECT sku, on_hand, reserved, date,"
                "         ROW_NUMBER() OVER (PARTITION BY sku ORDER BY date DESC, id DESC) AS rn"
                "  FROM inventory"
                ") WHERE rn = 1"
            )
        ).fetchall()
    return {
        r[0]: {"on_hand": int(r[1] or 0), "reserved": int(r[2] or 0), "snapshot_date": r[3]}
        for r in rows
    }


def migrate_purchase_orders_table(target_engine=None) -> None:
    """Idempotently migrate purchase_orders table without touching existing rows."""
    eng = target_engine or engine
    with eng.begin() as conn:
        conn.execute(
            text(
                """CREATE TABLE IF NOT EXISTS purchase_orders (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    order_id TEXT,
                    sku TEXT NOT NULL,
                    qty INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    expected_delivery_at TEXT,
                    received_at TEXT,
                    lead_time_days INTEGER,
                    status TEXT NOT NULL,
                    updated_at TEXT,
                    idempotency_key TEXT,
                    policy_source TEXT,
                    notes TEXT
                );"""
            )
        )
        existing_cols = {
            row[1]
            for row in conn.execute(text("PRAGMA table_info(purchase_orders)")).fetchall()
        }
        additions = {
            "order_id": "TEXT",
            "expected_delivery_at": "TEXT",
            "received_at": "TEXT",
            "lead_time_days": "INTEGER",
            "updated_at": "TEXT",
            "idempotency_key": "TEXT",
            "policy_source": "TEXT",
            "notes": "TEXT",
        }
        for col, col_type in additions.items():
            if col not in existing_cols:
                conn.execute(text(f"ALTER TABLE purchase_orders ADD COLUMN {col} {col_type}"))

        conn.execute(
            text(
                "CREATE UNIQUE INDEX IF NOT EXISTS ux_po_order_id "
                "ON purchase_orders (order_id) WHERE order_id IS NOT NULL"
            )
        )
        conn.execute(
            text(
                "CREATE UNIQUE INDEX IF NOT EXISTS ux_po_idempotency_key "
                "ON purchase_orders (idempotency_key) WHERE idempotency_key IS NOT NULL"
            )
        )
        conn.execute(
            text(
                "CREATE INDEX IF NOT EXISTS ix_po_sku_status "
                "ON purchase_orders (sku, status)"
            )
        )

def ensure_inventory_table(target_engine=None) -> None:
    """Create the inventory table if it does not exist."""
    eng = target_engine or engine

    with eng.begin() as conn:
        conn.execute(
            text(
                """
                CREATE TABLE IF NOT EXISTS inventory (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    date TEXT,
                    sku TEXT,
                    warehouse TEXT,
                    on_hand INTEGER,
                    reserved INTEGER
                )
                """
            )
        )

def seed_inventory_from_csv(csv_path: Path | None = None) -> int:
    """Load the warehouse snapshot into the inventory table.

    The table is append-only here: existing rows are left untouched so live
    order intake is never overwritten by a reload.
    """

    ensure_inventory_table()

    csv_path = csv_path or (PROJECT_ROOT / "data" / "inventory.csv")
    if not csv_path.exists():
        return 0

    with engine.begin() as conn:
        existing = conn.execute(text("SELECT COUNT(*) FROM inventory")).scalar() or 0
    if existing:
        return 0

    df = pd.read_csv(csv_path)
    df.to_sql("inventory", engine, if_exists="append", index=False)
    with engine.begin() as conn:
        conn.execute(text("CREATE INDEX IF NOT EXISTS ix_inventory_sku_date ON inventory (sku, date)"))
    return len(df)


def init_db_and_load():
    engine = create_engine(DB_URL, echo=False)

    # ---------- 1) CREATE INTERNAL TABLES ----------
    create_statements = [
        '''CREATE TABLE IF NOT EXISTS product_master (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            sku TEXT UNIQUE,
            category TEXT,
            lead_time_days INTEGER,
            supplier_id TEXT
        );''',

        '''CREATE TABLE IF NOT EXISTS sales (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            date TEXT,
            sku TEXT,
            qty INTEGER,
            price REAL,
            promo_flag INTEGER,
            channel TEXT,
            order_id TEXT
        );''',

        '''CREATE TABLE IF NOT EXISTS inventory (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            date TEXT,
            sku TEXT,
            warehouse TEXT,
            on_hand INTEGER,
            reserved INTEGER
        );''',

        '''CREATE TABLE IF NOT EXISTS lead_times (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            sku TEXT,
            supplier_id TEXT,
            lead_time_days INTEGER
        );''',

        '''CREATE TABLE IF NOT EXISTS purchase_orders (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            sku TEXT,
            qty INTEGER,
            created_at TEXT,
            status TEXT
        );'''
    ]

    with engine.begin() as conn:
        for stmt in create_statements:
            conn.execute(text(stmt))

    # ---------- 2) LOAD RAW OLIST CSVs ----------
    base = Path('data')
    df_orders = pd.read_csv(base / 'olist_orders_dataset.csv')
    df_orditems = pd.read_csv(base / 'olist_order_items_dataset.csv')
    df_products = pd.read_csv(base / 'olist_products_dataset.csv')

    # Replace raw tables for clean reload
    df_orders.to_sql('orders', engine, if_exists='replace', index=False)
    df_orditems.to_sql('orditems', engine, if_exists='replace', index=False)
    df_products.to_sql('products', engine, if_exists='replace', index=False)

    print("Raw Olist tables loaded.")

    # ---------- 3) BUILD product_master ----------
    df_pm = df_products[['product_id', 'product_category_name']].copy()
    df_pm = df_pm.rename(columns={
        'product_id': 'sku',
        'product_category_name': 'category'
    })
    df_pm['lead_time_days'] = 7     # default placeholder
    df_pm['supplier_id'] = 'SUP001' # placeholder supplier

    df_pm.to_sql('product_master', engine, if_exists='replace', index=False)
    print("product_master populated.")

    # ---------- 4) BUILD sales table ----------
    df_sales = df_orditems.merge(
        df_orders[['order_id', 'order_purchase_timestamp']],
        on='order_id',
        how='left'
    )

    df_sales = df_sales.rename(columns={
        'order_purchase_timestamp': 'date',
        'product_id': 'sku',
        'price': 'price'
    })

    df_sales['qty'] = 1                     # each row = 1 item sold
    df_sales['promo_flag'] = 0              # Olist has no promo data
    df_sales['channel'] = 'online'          # Olist = online marketplace

    df_sales = df_sales[['date', 'sku', 'qty', 'price', 'promo_flag', 'channel', 'order_id']]

    df_sales.to_sql('sales', engine, if_exists='replace', index=False)
    print("sales table populated.")

    print('Database ready:', DB_FILE)


if __name__ == '__main__':
    init_db_and_load()
