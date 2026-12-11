-- ===========================================================================
-- etlkit - Esquema de la base de datos
-- ===========================================================================
--
-- El demo usa SQLite y, en la practica, el cargador (SQLiteLoader) crea las
-- tablas automaticamente con pandas.DataFrame.to_sql(). Ese camino es comodo
-- pero no declara claves ni restricciones: crea columnas con tipos inferidos y
-- nada mas.
--
-- Este archivo documenta el esquema de forma EXPLICITA y canonica: las mismas
-- tablas, pero con claves primarias, claves foraneas e indices. Sirve para dos
-- cosas: (1) dejar claro el modelo de datos, y (2) poder apuntar el ETL a una
-- base real (Postgres, MySQL) donde si queremos esas garantias. Para usarlo con
-- SQLite basta con:  sqlite3 warehouse.db < examples/schema.sql
--
-- Al final se incluye el esquema REAL que genera pandas (tal cual, como
-- referencia) y la consulta de cruce que usa el pipeline.
-- ===========================================================================

PRAGMA foreign_keys = ON;

-- ---------------------------------------------------------------------------
-- 1) Almacen (warehouse.db) - tablas de negocio
-- ---------------------------------------------------------------------------

-- Catalogo de productos. Lo carga el job 'ingest_products' desde products.csv.
DROP TABLE IF EXISTS products;
CREATE TABLE products (
    product_id   TEXT    PRIMARY KEY,          -- codigo unico del producto (P001...)
    product_name TEXT    NOT NULL,             -- nombre comercial
    category     TEXT    NOT NULL,             -- familia (Celulares, Accesorios...)
    unit_price   REAL    NOT NULL CHECK (unit_price >= 0)  -- precio unitario
);

-- Ventas ya limpias y cruzadas con el catalogo. Lo carga el job 'ingest_sales'
-- desde sales.csv despues de: coercion de tipos, deduplicacion y JOIN con
-- products. Por eso incluye product_name y category (vienen del cruce).
DROP TABLE IF EXISTS sales;
CREATE TABLE sales (
    sale_id        TEXT    NOT NULL,           -- id de la venta (puede repetirse en origen; se deduplica)
    date           TEXT,                       -- fecha de la venta (ISO-8601; TIMESTAMP en el motor real)
    product_id     TEXT,                       -- FK a products.product_id
    region         TEXT,                       -- plaza / region
    quantity       REAL,                       -- unidades (REAL porque la coercion deja NaN en los invalidos)
    amount         REAL,                       -- monto de la venta
    customer_email TEXT,                       -- PII: se enmascara antes de enviar al LLM
    product_name   TEXT,                       -- denormalizado desde el JOIN con products
    category       TEXT,                       -- denormalizado desde el JOIN con products
    PRIMARY KEY (sale_id),
    FOREIGN KEY (product_id) REFERENCES products(product_id)
);

CREATE INDEX IF NOT EXISTS idx_sales_product ON sales(product_id);
CREATE INDEX IF NOT EXISTS idx_sales_date    ON sales(date);
CREATE INDEX IF NOT EXISTS idx_sales_region  ON sales(region);

-- ---------------------------------------------------------------------------
-- 2) Registro de corridas (etl_runs.db) - lo mantiene RunRegistry
-- ---------------------------------------------------------------------------
-- Cada ejecucion de un job deja aqui su rastro: estado, tiempos, filas de
-- salida, error, metricas (JSON) y un snapshot del esquema (JSON). El snapshot
-- es lo que habilita la deteccion de drift: comparar el esquema de hoy contra
-- el de la ultima corrida exitosa.
CREATE TABLE IF NOT EXISTS runs (
    run_id      TEXT PRIMARY KEY,   -- uuid corto de la corrida
    job         TEXT NOT NULL,      -- nombre del job
    status      TEXT NOT NULL,      -- running | success | failed
    started_at  REAL,              -- epoch (segundos)
    finished_at REAL,
    rows_out    INTEGER,           -- filas del dataframe final
    error       TEXT,              -- mensaje si status = failed
    metrics     TEXT,              -- JSON con metricas por paso
    schema_json TEXT               -- JSON {columna: tipo} para el drift
);

CREATE INDEX IF NOT EXISTS idx_runs_job ON runs(job, finished_at DESC);

-- ---------------------------------------------------------------------------
-- 3) Datos de ejemplo (equivalentes a los CSV de examples/data/)
-- ---------------------------------------------------------------------------
INSERT INTO products (product_id, product_name, category, unit_price) VALUES
    ('P001', 'Telefono Gama A',  'Celulares',  199.99),
    ('P002', 'Telefono Gama B',  'Celulares',  299.00),
    ('P003', 'Audifonos BT',     'Accesorios',  25.50),
    ('P004', 'Cargador rapido',  'Accesorios',  12.00),
    ('P005', 'Funda protectora', 'Accesorios',   8.75);

-- Nota: el CSV de ventas trae anomalias a proposito (nulos, texto en un campo
-- numerico, un monto negativo, un outlier, un product_id fuera del catalogo,
-- una fila duplicada y una fecha futura). El pipeline las limpia/deduplica y la
-- capa de calidad las reporta; no se insertan aqui crudas para no romper las
-- restricciones de esta version canonica.

-- ---------------------------------------------------------------------------
-- 4) La consulta de cruce que usa el pipeline (en el transform JoinProductos)
-- ---------------------------------------------------------------------------
-- SELECT product_id, product_name, category FROM products;
-- ...y luego en pandas:  ventas.merge(productos, on='product_id', how='left')
--
-- Equivalente 100% en SQL:
--   SELECT s.sale_id, s.date, s.product_id, s.region, s.quantity, s.amount,
--          s.customer_email, p.product_name, p.category
--   FROM   sales s
--   LEFT JOIN products p ON p.product_id = s.product_id;

-- ===========================================================================
-- ANEXO: esquema REAL que genera pandas.to_sql() (sin claves ni constraints)
-- ===========================================================================
-- CREATE TABLE "products" (
--   "product_id" TEXT, "product_name" TEXT, "category" TEXT, "unit_price" REAL
-- );
-- CREATE TABLE "sales" (
--   "sale_id" TEXT, "date" TIMESTAMP, "product_id" TEXT, "region" TEXT,
--   "quantity" REAL, "amount" REAL, "customer_email" TEXT,
--   "product_name" TEXT, "category" TEXT
-- );
