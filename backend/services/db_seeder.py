import pandas as pd
# pyrefly: ignore [missing-import]
import numpy as np
from datetime import datetime, timedelta
from sqlalchemy.orm import Session
from backend.utils.db import Base, engine, SessionLocal
from backend.models.database import Product, Order, Inventory, Forecast, RLDecision

def seed_db(db: Session, data_path: str = 'datasets/archive/data.csv'):
    # Create tables if not exists
    Base.metadata.create_all(bind=engine)
    
    # Check if database is already seeded
    if db.query(Product).count() > 0:
        print("Database already seeded. Skipping...")
        return
        
    print(f"Loading raw data from {data_path} for database seeding...")
    df = pd.read_csv(data_path, encoding='ISO-8859-1')
    
    mapping = {
        'StockCode': 'Product_ID',
        'Quantity': 'Units_Sold',
        'InvoiceDate': 'Order_Date',
        'Description': 'Product_Name',
        'Country': 'Region',
        'CustomerID': 'Customer_Type',
        'UnitPrice': 'Price'
    }
    df = df.rename(columns=mapping)
    
    # Preprocess
    df['Order_Date'] = pd.to_datetime(df['Order_Date']).dt.date
    df['Units_Sold'] = df['Units_Sold'].astype(int)
    df['Price'] = df['Price'].astype(float)
    df = df[df['Units_Sold'] > 0]
    
    # Add general category and fill Customer_Type
    df['Category'] = 'General'
    df['Customer_Type'] = df['Customer_Type'].fillna('Unknown').astype(str)
    
    # Select top 10 products
    top_products = df.groupby('Product_ID')['Units_Sold'].sum().nlargest(100).index
    df_subset = df[df['Product_ID'].isin(top_products)].reset_index(drop=True)
    
    print(f"Seeding database with {len(top_products)} top products and {len(df_subset)} orders...")
    
    # 1. Seed Products
    products_to_insert = []
    for pid in top_products:
        prod_data = df_subset[df_subset['Product_ID'] == pid].iloc[0]
        prod_name = str(prod_data['Product_Name']) if pd.notna(prod_data['Product_Name']) else f"Product {pid}"
        
        # Add product
        product = Product(
            product_id=pid,
            product_name=prod_name,
            category='General',
            lead_time=2,
            holding_cost=0.1,
            stockout_penalty=10.0
        )
        products_to_insert.append(product)
        
    db.add_all(products_to_insert)
    db.commit()
    print("Products table seeded successfully.")
    
    # 2. Seed Orders
    orders_to_insert = []
    for idx, row in df_subset.iterrows():
        order = Order(
            order_date=row['Order_Date'],
            product_id=row['Product_ID'],
            units_sold=row['Units_Sold'],
            price=row['Price'],
            discount=0.0,
            seasonal_flag=False,
            region=row['Region'],
            customer_type=row['Customer_Type']
        )
        orders_to_insert.append(order)
        # Commit in chunks to prevent memory blowup
        if len(orders_to_insert) >= 2000:
            db.add_all(orders_to_insert)
            db.commit()
            orders_to_insert = []
            
    if orders_to_insert:
        db.add_all(orders_to_insert)
        db.commit()
    print("Orders table seeded successfully.")
    
    # 3. Seed Inventory Snapshots
    print("Generating and seeding Inventory snapshots...")
    inventory_to_insert = []
    # Seed inventory over the range of order dates
    min_date = df_subset['Order_Date'].min()
    max_date = df_subset['Order_Date'].max()
    
    current_date = min_date
    delta = timedelta(days=1)
    
    # Track inventory per product
    product_inventories = {pid: 100 for pid in top_products}
    
    # Pre-aggregate daily sales for ultra-fast lookup
    daily_sales_map = df_subset.groupby(['Product_ID', 'Order_Date'])['Units_Sold'].sum().to_dict()
    
    while current_date <= max_date:
        for pid in top_products:
            # Simple inventory simulation for history:
            # Sales reduce stock, orders arrive (mocked for history)
            sales_today = daily_sales_map.get((pid, current_date), 0)
            product_inventories[pid] = max(0, product_inventories[pid] - sales_today)
            
            # Simple mock replenishment
            if product_inventories[pid] < 20:
                product_inventories[pid] += 100
                
            inv = Inventory(
                product_id=pid,
                record_date=current_date,
                inventory_level=int(product_inventories[pid])
            )
            inventory_to_insert.append(inv)
            
        if len(inventory_to_insert) >= 2000:
            db.add_all(inventory_to_insert)
            db.commit()
            inventory_to_insert = []
            
        current_date += delta
        
    if inventory_to_insert:
        db.add_all(inventory_to_insert)
        db.commit()
    print("Inventory table seeded successfully.")
    
    # 4. Seed some mock Forecasts and Decisions for visualization
    print("Seeding sample Forecasts and Decisions...")
    sample_pid = top_products[0]
    forecast_date = max_date + timedelta(days=1)
    
    for i in range(14):
        fc_date = forecast_date + timedelta(days=i)
        for pid in top_products:
            fc = Forecast(
                product_id=pid,
                forecast_date=fc_date,
                predicted_demand=float(np.random.randint(10, 80)),
                model_version="xgboost_v1.0"
            )
            db.add(fc)
            
            dec = RLDecision(
                product_id=pid,
                decision_date=fc_date,
                current_inventory=int(product_inventories[pid]),
                forecasted_demand=fc.predicted_demand,
                recommended_order_quantity=int(np.random.choice([0, 10, 20, 50, 100])),
                expected_reward=float(np.random.uniform(-15.0, -1.0)),
                is_executed=True if i < 1 else False
            )
            db.add(dec)
            
    db.commit()
    print("Sample Forecasts and Decisions seeded successfully. Database fully ready!")
