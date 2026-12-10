"""
PipelineDoctor - synthetic dataset generator
============================================

Builds a labeled dataset of data-pipeline failure logs (ADF, dbt, Snowflake,
Kafka, Spark, Airflow) paired with a structured diagnosis:

    {"category", "platform", "severity", "retryable", "root_cause", "fix_steps"}

Design choices (worth explaining to judges):
  * Every template has a stable id. ~20% of templates per category are HELD OUT
    and appear only in the test split, so the test set measures generalisation
    to unseen error phrasings, not memorisation.
  * root_cause is filled with entities pulled from the log (table, column,
    file, user...). A keyword classifier can't produce that; a fine-tuned LLM can.
  * Logs are wrapped in realistic noise (INFO lines, run ids, timestamps,
    stack-trace fragments) so the model learns to find the signal.
  * 100% synthetic - no client or production data.

Usage:
    python generate_dataset.py --n 4000 --seed 42 --out ./output
"""
import argparse
import json
import os
import random
import string
from datetime import datetime, timedelta

# --------------------------------------------------------------------------
# Vocabulary for slot filling
# --------------------------------------------------------------------------
DOMAINS = ["sales", "trades", "customer", "invoice", "meter", "position", "price_curve",
           "inventory", "payment", "shipment", "contract", "settlement", "forecast", "asset"]
LAYERS = ["stg", "int", "dim", "fct", "raw", "mart"]
COLUMNS = ["customer_id", "trade_date", "amount", "currency_code", "volume_mwh", "price_eur",
           "order_id", "created_at", "updated_at", "counterparty_id", "delivery_start",
           "status", "region", "product_code", "quantity", "unit_price", "meter_id", "book_id"]
TYPES = ["NUMBER(38,0)", "VARCHAR", "TIMESTAMP_NTZ", "DATE", "FLOAT", "BOOLEAN", "NUMBER(18,4)"]
BAD_VALUES = ["'N/A'", "'abc'", "'2026-13-45'", "''", "'1,234.50'", "'NULL'", "'TRUE '", "'12/31/2026'",
              "'--'", "'1.2E+'"]
USERS = ["svc_adf_loader", "svc_dbt_prod", "etl_user", "svc_ingest", "airflow_svc", "svc_kafka_conn",
         "spark_job_user", "svc_reporting"]
ROLES = ["TRANSFORMER", "LOADER", "REPORTER", "ANALYST_RO", "INGEST_RW"]
WAREHOUSES = ["TRANSFORM_WH", "LOAD_WH", "ADHOC_WH", "REPORTING_WH", "DBT_WH"]
DBS = ["ANALYTICS", "RAW", "STAGING", "EDW", "LANDING"]
SCHEMAS = ["PUBLIC", "CORE", "FINANCE", "TRADING", "OPS", "STAGE"]
CONTAINERS = ["landing", "raw-zone", "bronze", "inbound", "archive", "sftp-drop"]
HOSTS = ["sqlsrv-prod-01.database.windows.net", "sap-bw-gw.internal", "kafka-broker-2:9092",
         "api.vendor-feed.com", "sftp.partner-data.net", "oracle-erp-db:1521", "myacct.snowflakecomputing.com"]
TOPICS = ["trades.v1", "meter-readings", "orders-events", "price-ticks", "positions.cdc", "invoices.raw"]
DAGS = ["daily_sales_load", "trade_ingest", "finance_close", "market_data_refresh", "customer_360",
        "hourly_meter_sync", "risk_positions"]
LINKED_SERVICES = ["LS_AzureSqlDb", "LS_SnowflakeProd", "LS_ADLS_Gen2", "LS_SAP_HANA", "LS_RestApi_Vendor",
                   "LS_KeyVault", "LS_Oracle_ERP", "LS_SFTP_Partner"]
ACTIVITIES = ["Copy_Raw_To_Stage", "Lookup_Watermark", "Execute_dbt_Job", "DataFlow_Transform",
              "Copy_Sftp_Files", "Stored_Proc_Merge", "Web_Call_API", "ForEach_Tables"]


def rid(n=8):
    return "".join(random.choices(string.hexdigits.lower()[:16], k=n))


def guid():
    return f"{rid(8)}-{rid(4)}-{rid(4)}-{rid(4)}-{rid(12)}"


def table():
    return f"{random.choice(LAYERS)}_{random.choice(DOMAINS)}"


def fq_table():
    return f"{random.choice(DBS)}.{random.choice(SCHEMAS)}.{table().upper()}"


def filename():
    d = datetime(2026, 1, 1) + timedelta(days=random.randint(0, 340))
    return f"{random.choice(DOMAINS)}_{d:%Y%m%d}.{random.choice(['csv', 'parquet', 'json', 'csv.gz'])}"


def fill():
    """Fresh random slot values for one example."""
    tbl = table()
    return {
        "table": tbl,
        "TABLE": tbl.upper(),
        "fq_table": fq_table(),
        "ref_model": table(),
        "column": random.choice(COLUMNS),
        "COLUMN": random.choice(COLUMNS).upper(),
        "column2": random.choice(COLUMNS),
        "type": random.choice(TYPES),
        "bad_value": random.choice(BAD_VALUES),
        "user": random.choice(USERS),
        "role": random.choice(ROLES),
        "wh": random.choice(WAREHOUSES),
        "db": random.choice(DBS),
        "schema": random.choice(SCHEMAS),
        "container": random.choice(CONTAINERS),
        "file": filename(),
        "host": random.choice(HOSTS),
        "topic": random.choice(TOPICS),
        "dag": random.choice(DAGS),
        "task": random.choice(["extract", "load_stage", "transform", "publish", "validate", "merge"]) + "_" + random.choice(DOMAINS),
        "ls": random.choice(LINKED_SERVICES),
        "activity": random.choice(ACTIVITIES),
        "pipeline": "PL_" + random.choice(["Ingest", "Load", "Transform", "Publish"]) + "_" + random.choice(DOMAINS).title(),
        "run_id": guid(),
        "query_id": f"01b{rid(5)}-0{random.randint(100, 999)}-{rid(4)}-0000-{rid(12)}",
        "secs": random.choice([300, 600, 1800, 3600, 7200, 14400]),
        "mins": random.choice([10, 30, 60, 120]),
        "rows": random.randint(1, 250000),
        "line": random.randint(3, 220),
        "pk": random.randint(10000, 999999),
        "partition": random.randint(0, 23),
        "offset": random.randint(100000, 9999999),
        "mem": random.choice(["4.0 GB", "8.0 GB", "16.0 GB", "2.5 GB"]),
        "exec": random.randint(1, 40),
        "stage": random.randint(2, 60),
        "code": random.choice([401, 403]),
        "retry_after": random.choice([30, 60, 120, 300]),
        "lock_secs": random.choice([50, 120, 300]),
        "pid": random.randint(1000, 65000),
        "kv": "kv-" + random.choice(["data", "prod", "etl"]) + "-" + random.choice(["weu", "neu"]),
        "secret": random.choice(["snowflake-password", "sql-conn-string", "sap-user-pwd", "api-client-secret"]),
        "port": random.choice([1433, 443, 22, 9092, 1521, 30015]),
    }


# --------------------------------------------------------------------------
# Category definitions: templates + diagnosis
# Each template: (template_id, platform, log_text, root_cause_text)
# --------------------------------------------------------------------------
CATEGORIES = {}


def cat(name, severity, retryable, fix_common, fix_platform, templates):
    CATEGORIES[name] = {
        "severity": severity,
        "retryable": retryable,
        "fix_common": fix_common,
        "fix_platform": fix_platform,
        "templates": templates,
    }


cat("AUTH_FAILURE", "high", False,
    ["Verify the credential has not expired or been rotated",
     "Update the secret in the key vault / secret store and re-test the connection"],
    {"adf": "Re-test the linked service connection in ADF Studio after updating the Key Vault secret",
     "snowflake": "Check the user is not locked/disabled with SHOW USERS and verify key-pair or password auth",
     "kafka": "Check the SASL username/password or API key configured on the connector",
     "airflow": "Update the Airflow Connection (or secrets backend) used by the task",
     "spark": "Refresh the service principal secret or token used by the Spark job",
     "dbt": "Update credentials in profiles.yml / the dbt Cloud environment connection"},
    [
        ("auth_adf_1", "adf", "Operation on target {activity} failed: ErrorCode=SqlFailedToConnect,'Cannot connect to SQL Database: '{host}', Database: 'edw', User: '{user}'. Login failed for user '{user}'.'", "Login failed for user '{user}' when {ls} connected to {host}; the password/secret is invalid or expired."),
        ("auth_adf_2", "adf", "ErrorCode=AzureKeyVaultSecretNotFound: Failed to get secret '{secret}' from Azure Key Vault '{kv}'. The secret is disabled or has expired. Linked service: {ls}", "Key Vault secret '{secret}' in {kv} used by {ls} is disabled or expired."),
        ("auth_adf_3", "adf", "Activity {activity} failed. ErrorCode=UserErrorInvalidCredential, Message=The credential provided for linked service '{ls}' is invalid: AADSTS7000222: The provided client secret keys for app are expired.", "Service principal client secret for {ls} has expired (AADSTS7000222)."),
        ("auth_sf_1", "snowflake", "snowflake.connector.errors.DatabaseError: 250001 (08001): Failed to connect to DB: {host}:443. Incorrect username or password was specified.", "Snowflake rejected the username/password for the connection to {host}."),
        ("auth_sf_2", "snowflake", "390144 (08004): JWT token is invalid. User: {user}. The public key fingerprint registered for the user does not match the private key used.", "Key-pair auth failed for {user}: the registered public key does not match the private key."),
        ("auth_kafka_1", "kafka", "org.apache.kafka.common.errors.SaslAuthenticationException: Authentication failed: Invalid username or password for principal User:{user}", "SASL authentication failed for Kafka principal {user}."),
        ("auth_af_1", "airflow", "[{dag}.{task}] ERROR - Failed to execute job: 401 Client Error: Unauthorized for url: https://{host}/v2/export. Token expired.", "API token used by task {task} in DAG {dag} has expired (401 Unauthorized)."),
        ("auth_spark_1", "spark", "Py4JJavaError: An error occurred while calling o{pid}.load. : shaded.databricks.org.apache.hadoop.fs.azure.AzureException: Unable to access container {container}: AuthorizationFailure - Server failed to authenticate the request. Make sure the value of Authorization header is formed correctly.", "Spark job could not authenticate to storage container {container}; the access key or SAS token is invalid."),
        ("auth_dbt_1", "dbt", "Database Error\n  250001 (08001): Failed to connect to DB. Incorrect username or password was specified.\n  Encountered an error while connecting to target 'prod' as user {user}", "dbt could not connect to target 'prod': credentials for {user} are invalid."),
        ("auth_adf_4", "adf", "Failure happened on 'Source' side. ErrorCode=SftpPermissionDenied,'Authentication failed for user '{user}' on host {host}. Private key or password invalid.'", "SFTP authentication failed for {user} on {host}."),
    ])

cat("PERMISSION_DENIED", "medium", False,
    ["Identify the exact object and privilege missing from the error",
     "Grant the minimum required privilege to the service role/identity and re-run"],
    {"snowflake": "Run SHOW GRANTS TO ROLE {role} and GRANT the missing privilege (e.g. USAGE/SELECT/INSERT)",
     "adf": "Assign the required RBAC role (e.g. Storage Blob Data Contributor) to the ADF managed identity",
     "dbt": "Grant the dbt role usage on the schema and create privileges, or set the correct role in profiles.yml",
     "spark": "Grant the cluster identity access to the storage path / Unity Catalog object",
     "kafka": "Add an ACL allowing the principal to read/write the topic or consumer group",
     "airflow": "Grant the Airflow service identity the needed permission on the target resource"},
    [
        ("perm_sf_1", "snowflake", "SQL access control error: Insufficient privileges to operate on table '{TABLE}'. Query ID: {query_id}. Current role: {role}", "Role {role} lacks privileges on table {TABLE}."),
        ("perm_sf_2", "snowflake", "002003 (02000): SQL compilation error: Schema '{db}.{schema}' does not exist or not authorized.", "Schema {db}.{schema} is missing or the current role is not authorized to use it."),
        ("perm_sf_3", "snowflake", "003001 (42501): SQL access control error: Insufficient privileges to operate on warehouse '{wh}'", "Current role has no USAGE privilege on warehouse {wh}."),
        ("perm_adf_1", "adf", "ErrorCode=AdlsGen2OperationFailed,'ADLS Gen2 operation failed for: Operation returned an invalid status code 'Forbidden'. Account: 'datalake'. FileSystem: '{container}'. ErrorCode: 'AuthorizationPermissionMismatch'. This request is not authorized to perform this operation using this permission.'", "ADF managed identity lacks write/read permission on container {container} (AuthorizationPermissionMismatch)."),
        ("perm_dbt_1", "dbt", "Database Error in model {table} (models/{table}.sql)\n  003001 (42501): SQL access control error:\n  Insufficient privileges to operate on schema '{schema}'", "dbt role cannot create or modify objects in schema {schema} for model {table}."),
        ("perm_spark_1", "spark", "AnalysisException: [INSUFFICIENT_PERMISSIONS] Insufficient privileges: User does not have SELECT on Table '{db}.{schema}.{table}'.", "Spark identity lacks SELECT on {db}.{schema}.{table}."),
        ("perm_kafka_1", "kafka", "org.apache.kafka.common.errors.TopicAuthorizationException: Not authorized to access topics: [{topic}]", "Kafka principal is not authorized (no ACL) on topic {topic}."),
        ("perm_kafka_2", "kafka", "org.apache.kafka.common.errors.GroupAuthorizationException: Not authorized to access group: cg-{task}", "Consumer group cg-{task} has no READ ACL for the principal."),
        ("perm_af_1", "airflow", "[{dag}.{task}] ERROR - google.api_core.exceptions.Forbidden: 403 Access Denied: Table {db}:{schema}.{table}: Permission bigquery.tables.updateData denied", "Airflow service account lacks bigquery.tables.updateData on {schema}.{table}."),
        ("perm_adf_2", "adf", "Operation on target {activity} failed: The EXECUTE permission was denied on the object 'usp_merge_{table}', database 'edw', schema 'dbo'.", "ADF login lacks EXECUTE permission on stored procedure usp_merge_{table}."),
    ])

cat("SCHEMA_DRIFT", "high", False,
    ["Compare the current source schema with the expected target schema",
     "Update the mapping/model for the added, removed or renamed column and backfill if needed"],
    {"adf": "Re-import the schema in the dataset and fix the Copy activity column mapping (or enable schema drift in Data Flow)",
     "dbt": "Update the model SQL / source YAML and consider on_schema_change='append_new_columns' for incremental models",
     "snowflake": "ALTER TABLE to add/rename the column or adjust the COPY INTO column list / MATCH_BY_COLUMN_NAME",
     "spark": "Use mergeSchema or an explicit schema, and update downstream selects",
     "kafka": "Check Schema Registry compatibility and evolve the Avro/JSON schema in a compatible way",
     "airflow": "Update the task's expected schema contract and notify the source owner"},
    [
        ("drift_sf_1", "snowflake", "000904 (42000): SQL compilation error: error line {line} at position 7\ninvalid identifier '{COLUMN}'. Query ID: {query_id}", "Column {COLUMN} no longer exists (or was renamed) in the source referenced by the query."),
        ("drift_sf_2", "snowflake", "100080 (22000): Number of columns in file ({rows}) does not match that of the corresponding table ({line}), use file format option error_on_column_count_mismatch=false to ignore this error. File '{file}'", "File {file} has a different column count than the target table: the source layout changed."),
        ("drift_adf_1", "adf", "ErrorCode=UserErrorInvalidColumnMappingColumnNotFound,'Column '{column}' specified in column mapping cannot be found in source data.' Activity: {activity}", "Mapped column '{column}' is missing from the source data in {activity}."),
        ("drift_adf_2", "adf", "ErrorCode=DelimitedTextMoreColumnsThanDefined,'Error found when processing 'Csv/Tsv Format Text' source '{file}' with row number {line}: found more columns than expected column count {rows}.'", "Source file {file} now has more columns than the dataset definition."),
        ("drift_dbt_1", "dbt", "Database Error in model {table} (models/marts/{table}.sql)\n  000904 (42000): SQL compilation error: error line {line} at position 4\n  invalid identifier '{COLUMN}'\n  compiled Code at target/run/models/marts/{table}.sql", "Model {table} selects column {COLUMN}, which no longer exists upstream."),
        ("drift_dbt_2", "dbt", "Compilation Error in model {table}\n  The source and target schemas on this incremental model are out of sync!\n  Source columns not in target: [{COLUMN}]. Set on_schema_change to handle this.", "Incremental model {table} received new column {COLUMN} that is not in the target table."),
        ("drift_spark_1", "spark", "AnalysisException: [UNRESOLVED_COLUMN.WITH_SUGGESTION] A column or function parameter with name `{column}` cannot be resolved. Did you mean one of the following? [`{column2}`]", "Column `{column}` is not in the input DataFrame; it was likely renamed (suggested: `{column2}`)."),
        ("drift_spark_2", "spark", "AnalysisException: A schema mismatch detected when writing to the Delta table (Table ID: {run_id}). To enable schema migration using DataFrameWriter or DataStreamWriter, please set: '.option(\"mergeSchema\", \"true\")'. Data schema has extra field: {column}", "Write to the Delta table failed because the data contains new field {column}."),
        ("drift_kafka_1", "kafka", "org.apache.kafka.common.errors.SerializationException: Error registering Avro schema for subject '{topic}-value': Schema being registered is incompatible with an earlier schema; field '{column}' removed without default", "Producer schema for {topic} removed field '{column}', breaking Schema Registry compatibility."),
        ("drift_af_1", "airflow", "[{dag}.{task}] ERROR - KeyError: '{column}' -- expected column missing from extracted dataframe (got {rows} columns)", "Extract in {dag}.{task} no longer returns column '{column}'."),
    ])

cat("DATA_TYPE_MISMATCH", "medium", False,
    ["Locate the offending rows/values from the error",
     "Add explicit casting/cleansing (TRY_CAST, format masks) or fix the source data"],
    {"snowflake": "Use TRY_TO_NUMBER/TRY_TO_DATE or set the correct DATE_FORMAT/NULL_IF in the file format",
     "adf": "Fix the sink column type or add a Derived Column with a safe conversion; enable fault tolerance to skip bad rows",
     "dbt": "Cast defensively in the staging model (try_cast) and add a dbt test for the column",
     "spark": "Cast with an explicit schema and handle malformed records (mode=PERMISSIVE / badRecordsPath)",
     "kafka": "Check the converter (Avro/JSON) settings and the producer's field types",
     "airflow": "Validate dtypes before load and coerce or quarantine bad rows"},
    [
        ("type_sf_1", "snowflake", "100038 (22018): Numeric value {bad_value} is not recognized\n  File '{file}', line {line}, character 14, Row {line}, column \"{TABLE}\"[\"{COLUMN}\":3]", "Value {bad_value} in column {COLUMN} of file {file} cannot be converted to a number."),
        ("type_sf_2", "snowflake", "100040 (22007): Date {bad_value} is not recognized. File '{file}', line {line}, column \"{TABLE}\"[\"{COLUMN}\":5]", "Value {bad_value} in column {COLUMN} does not match the expected date format."),
        ("type_sf_3", "snowflake", "100145 (22000): String '{bad_value}' is too long and would be truncated. Column '{COLUMN}' of type VARCHAR(20) in table {TABLE}", "Value in {COLUMN} exceeds VARCHAR(20) length in {TABLE}."),
        ("type_adf_1", "adf", "ErrorCode=TypeConversionFailure,Exception occurred when converting value {bad_value} for column name '{column}' from type 'String' (precision:, scale:) to type 'Decimal' (precision:18, scale:4).", "Value {bad_value} in column '{column}' cannot be converted from String to Decimal(18,4)."),
        ("type_adf_2", "adf", "ErrorCode=SqlOperationFailed,'Conversion failed when converting date and/or time from character string.' Column: {column}, Row: {line}", "Column {column} contains a string that is not a valid datetime."),
        ("type_dbt_1", "dbt", "Database Error in model {table} (models/staging/{table}.sql)\n  100038 (22018): Numeric value {bad_value} is not recognized", "Model {table} casts a non-numeric value {bad_value} to a number."),
        ("type_spark_1", "spark", "org.apache.spark.SparkNumberFormatException: [CAST_INVALID_INPUT] The value {bad_value} of the type \"STRING\" cannot be cast to \"DECIMAL(18,4)\" because it is malformed. Correct the value as per the syntax, or change its target type.", "Value {bad_value} cannot be cast to DECIMAL(18,4) in the Spark job."),
        ("type_spark_2", "spark", "SparkDateTimeException: [CAST_INVALID_INPUT] The value {bad_value} of the type \"STRING\" cannot be cast to \"DATE\" because it is malformed. Use `try_cast` to tolerate malformed input.", "Value {bad_value} is not a valid DATE for the cast."),
        ("type_kafka_1", "kafka", "org.apache.kafka.connect.errors.DataException: Failed to convert field '{column}' of type STRING to INT64 for record at partition {partition}, offset {offset}", "Field '{column}' at {topic} partition {partition} offset {offset} has a STRING where INT64 is expected."),
        ("type_af_1", "airflow", "[{dag}.{task}] ERROR - ValueError: could not convert string to float: {bad_value} (column '{column}', row {line})", "Column '{column}' contains non-numeric value {bad_value}."),
    ])

cat("CONSTRAINT_VIOLATION", "medium", False,
    ["Query the source for the duplicate or NULL key values reported",
     "Deduplicate or default the values upstream, then re-run the load"],
    {"snowflake": "Use QUALIFY ROW_NUMBER() to deduplicate before MERGE and add NOT NULL handling",
     "adf": "Add a deduplication step (Data Flow aggregate / staging + MERGE) before the sink",
     "dbt": "Fix the model grain and keep unique/not_null tests on the key; deduplicate in staging",
     "spark": "dropDuplicates on the business key and filter NULL keys before the write/merge",
     "kafka": "Ensure the producer sets a stable key and enable idempotent producer settings",
     "airflow": "Add a data-quality check task before the load to catch duplicates/NULLs early"},
    [
        ("cons_sf_1", "snowflake", "100132 (P0000): Duplicate row detected during DML action\nRow Values: [{pk}, \"{column}\", ...] MERGE INTO {TABLE}", "MERGE into {TABLE} matched multiple source rows for key {pk}: the source is not unique."),
        ("cons_sf_2", "snowflake", "100072 (22000): NULL result in a non-nullable column '{COLUMN}' while loading {TABLE}", "NULL value arrived for NOT NULL column {COLUMN} in {TABLE}."),
        ("cons_adf_1", "adf", "ErrorCode=SqlOperationFailed,'Violation of PRIMARY KEY constraint 'PK_{table}'. Cannot insert duplicate key in object 'dbo.{table}'. The duplicate key value is ({pk}).'", "Duplicate key {pk} violates primary key PK_{table}."),
        ("cons_adf_2", "adf", "ErrorCode=SqlOperationFailed,'Cannot insert the value NULL into column '{column}', table 'edw.dbo.{table}'; column does not allow nulls. INSERT fails.'", "NULL value for non-nullable column {column} in {table}."),
        ("cons_dbt_1", "dbt", "Failure in test unique_{table}_{column} (models/schema.yml)\n  Got {rows} results, configured to fail if != 0", "dbt unique test on {table}.{column} failed with {rows} duplicate values."),
        ("cons_dbt_2", "dbt", "Failure in test not_null_{table}_{column} (models/schema.yml)\n  Got {rows} results, configured to fail if != 0", "dbt not_null test on {table}.{column} found {rows} NULL values."),
        ("cons_dbt_3", "dbt", "Failure in test relationships_{table}_{column}__{column}__ref_{ref_model}_ (models/schema.yml)\n  Got {rows} results, configured to fail if != 0", "{rows} rows in {table}.{column} have no matching key in {ref_model} (orphan foreign keys)."),
        ("cons_spark_1", "spark", "DeltaUnsupportedOperationException: [DELTA_MULTIPLE_SOURCE_ROW_MATCHING_TARGET_ROW_IN_MERGE] Cannot perform Merge as multiple source rows matched and attempted to modify the same target row in the Delta table", "Delta MERGE source contains duplicate keys matching the same target row."),
        ("cons_af_1", "airflow", "[{dag}.{task}] ERROR - psycopg2.errors.UniqueViolation: duplicate key value violates unique constraint \"{table}_pkey\" DETAIL: Key (id)=({pk}) already exists.", "Insert into {table} hit duplicate key id={pk}."),
        ("cons_sf_3", "snowflake", "Data quality check failed: {rows} rows in {TABLE} have duplicate ({COLUMN}) values after load. Query ID: {query_id}", "{rows} duplicate {COLUMN} values were loaded into {TABLE}."),
    ])

cat("SOURCE_NOT_FOUND", "medium", True,
    ["Confirm whether the source file/table was delivered or renamed",
     "Contact the source owner if the delivery is late; re-run once it arrives"],
    {"adf": "Check the folder path/wildcard and add a Get Metadata 'exists' check before the Copy activity",
     "snowflake": "LIST @stage to confirm files exist and check the object name/case and current database",
     "dbt": "Check the source() definition and that the upstream table was created; run dbt source freshness",
     "spark": "Verify the input path and partition exist before reading",
     "airflow": "Use a sensor with a sensible timeout to wait for the file/table",
     "kafka": "Create the topic or fix the topic name in the connector config"},
    [
        ("src_adf_1", "adf", "ErrorCode=UserErrorFileNotFound,'The required Blob is missing. ContainerName: {container}, path: inbound/{file}.' Activity: {activity}", "Expected file {file} is missing from container {container}."),
        ("src_adf_2", "adf", "ErrorCode=SftpPathNotFound,'Path /outgoing/{file} does not exist on host {host}.'", "File /outgoing/{file} was not found on SFTP host {host}."),
        ("src_sf_1", "snowflake", "002003 (42S02): SQL compilation error:\nObject '{fq_table}' does not exist or not authorized.", "Object {fq_table} does not exist (or is not visible to the current role)."),
        ("src_sf_2", "snowflake", "Remote file 'azure://datalake.blob.core.windows.net/{container}/{file}' was not found. There are several potential causes. The file might not exist.", "File {file} referenced by the stage was not found in {container}."),
        ("src_dbt_1", "dbt", "Compilation Error in model {table} (models/{table}.sql)\n  Model 'model.analytics.{table}' depends on a source named 'raw.{ref_model}' which was not found", "Model {table} references source raw.{ref_model}, which is not defined."),
        ("src_spark_1", "spark", "AnalysisException: [PATH_NOT_FOUND] Path does not exist: abfss://{container}@datalake.dfs.core.windows.net/{table}/dt=2026-11-{line:02d}.", "Input path for {table} partition does not exist in {container}."),
        ("src_af_1", "airflow", "[{dag}.{task}] ERROR - FileNotFoundError: [Errno 2] No such file or directory: '/data/inbound/{file}'", "File /data/inbound/{file} was not delivered."),
        ("src_kafka_1", "kafka", "org.apache.kafka.common.errors.UnknownTopicOrPartitionException: This server does not host this topic-partition: {topic}-{partition}", "Topic {topic} (partition {partition}) does not exist on the broker."),
        ("src_af_2", "airflow", "[{dag}.wait_for_{task}] INFO - Poking for file /data/inbound/{file} ... sensor timed out after {secs}s. AirflowSensorTimeout", "Sensor waited {secs}s but file {file} never arrived."),
        ("src_adf_3", "adf", "Lookup activity {activity} failed: Invalid object name 'dbo.{table}'.", "Table dbo.{table} referenced by {activity} does not exist."),
    ])

cat("TIMEOUT", "medium", True,
    ["Check whether data volume or a slow query plan caused the run to exceed its limit",
     "Optimise or split the workload, then raise the timeout only if the duration is expected"],
    {"snowflake": "Review the Query Profile for spilling/exploding joins; check STATEMENT_TIMEOUT_IN_SECONDS and warehouse size",
     "adf": "Increase the activity timeout, enable parallel copy/partitioning, or load incrementally",
     "dbt": "Make the model incremental or add clustering; check the query in Snowflake history",
     "spark": "Check skew in the Spark UI; repartition and increase spark.network.timeout if needed",
     "kafka": "Raise request.timeout.ms / max.poll.interval.ms and check consumer processing time",
     "airflow": "Raise execution_timeout for the task and look for slow upstream calls"},
    [
        ("to_sf_1", "snowflake", "000630 (57014): Statement reached its statement or warehouse timeout of {secs} second(s) and was canceled. Query ID: {query_id}", "Query exceeded the {secs}s statement timeout on warehouse {wh}."),
        ("to_adf_1", "adf", "Operation on target {activity} failed: Activity timed out after {mins} minutes. Pipeline: {pipeline}, RunId: {run_id}", "Activity {activity} in {pipeline} exceeded its {mins}-minute timeout."),
        ("to_adf_2", "adf", "ErrorCode=SqlOperationFailed,'Execution Timeout Expired. The timeout period elapsed prior to completion of the operation or the server is not responding.' Activity: {activity}", "SQL command in {activity} exceeded the command timeout."),
        ("to_dbt_1", "dbt", "Database Error in model {table} (models/marts/{table}.sql)\n  000630 (57014): Statement reached its statement or warehouse timeout of {secs} second(s) and was canceled.", "Model {table} ran longer than the {secs}s statement timeout."),
        ("to_spark_1", "spark", "org.apache.spark.SparkException: Job aborted due to stage failure: Task {exec} in stage {stage}.0 failed 4 times: java.util.concurrent.TimeoutException: Futures timed out after [{secs} seconds]", "Spark stage {stage} timed out after {secs}s (likely skew or a slow broadcast)."),
        ("to_kafka_1", "kafka", "org.apache.kafka.common.errors.TimeoutException: Expiring {rows} record(s) for {topic}-{partition}: {secs}000 ms has passed since batch creation", "Producer batches for {topic}-{partition} expired after {secs}s without acknowledgement."),
        ("to_kafka_2", "kafka", "CommitFailedException: Commit cannot be completed since the group has already rebalanced. The time between subsequent calls to poll() was longer than the configured max.poll.interval.ms", "Consumer processing exceeded max.poll.interval.ms, causing a rebalance."),
        ("to_af_1", "airflow", "[{dag}.{task}] ERROR - airflow.exceptions.AirflowTaskTimeout: Timeout, PID: {pid}. Task exceeded execution_timeout of {mins} minutes", "Task {task} exceeded its {mins}-minute execution_timeout."),
        ("to_adf_3", "adf", "ErrorCode=DataFlowTimeout: Data flow activity {activity} did not complete within {mins} minutes; cluster compute time exceeded.", "Data Flow {activity} exceeded {mins} minutes."),
        ("to_sf_2", "snowflake", "Query {query_id} was queued for {secs} seconds on warehouse {wh} and exceeded STATEMENT_QUEUED_TIMEOUT_IN_SECONDS", "Query waited in the {wh} queue longer than the queued timeout."),
    ])

cat("RESOURCE_EXHAUSTED", "high", True,
    ["Identify which resource ran out (memory, disk, credits, compute)",
     "Reduce data per batch or scale the resource, then re-run"],
    {"snowflake": "Check resource monitors/credit quota; resume or resize the warehouse",
     "spark": "Increase executor/driver memory, repartition skewed keys, avoid collect() on large data",
     "adf": "Increase Data Flow core count / DIU or split the copy into partitions",
     "dbt": "Break the model into smaller steps or run it on a larger warehouse via config",
     "kafka": "Increase broker disk/retention settings or consumer memory and batch sizes",
     "airflow": "Increase worker/pod memory and process data in chunks"},
    [
        ("res_spark_1", "spark", "java.lang.OutOfMemoryError: Java heap space\n\tat java.util.Arrays.copyOf(Arrays.java:3236)\nExecutor {exec} lost; container killed by YARN for exceeding memory limits. {mem} of {mem} physical memory used.", "Executor {exec} ran out of heap memory ({mem})."),
        ("res_spark_2", "spark", "SparkException: Job aborted due to stage failure: Total size of serialized results of {rows} tasks ({mem}) is bigger than spark.driver.maxResultSize", "Driver result size exceeded spark.driver.maxResultSize; too much data collected to the driver."),
        ("res_sf_1", "snowflake", "000606 (57P03): No active warehouse selected in the current session. Warehouse '{wh}' was suspended: resource monitor quota exceeded.", "Warehouse {wh} was suspended by a resource monitor after hitting its credit quota."),
        ("res_sf_2", "snowflake", "Query {query_id} failed: Max LOB size (16777216) exceeded, actual size of parsed column is {rows}000.", "A single value exceeded Snowflake's 16 MB LOB limit."),
        ("res_adf_1", "adf", "ErrorCode=DFExecutorUserError, Job failed due to reason: Cluster ran into out of memory issue during execution, please retry using an integration runtime with bigger core count and/or memory optimized compute type.", "Data Flow cluster ran out of memory."),
        ("res_adf_2", "adf", "ErrorCode=SystemErrorOutOfMemory,'Self-hosted integration runtime node ran out of memory while processing {file}.'", "Self-hosted IR node ran out of memory processing {file}."),
        ("res_af_1", "airflow", "[{dag}.{task}] ERROR - Task exited with return code Negsignal.SIGKILL. Pod OOMKilled: container exceeded memory limit {mem}", "Task {task} pod was OOM-killed at its {mem} limit."),
        ("res_kafka_1", "kafka", "org.apache.kafka.common.errors.KafkaStorageException: Disk error when trying to access log file on the disk. No space left on device (log dir /var/kafka-logs)", "Kafka broker log directory is out of disk space."),
        ("res_dbt_1", "dbt", "Database Error in model {table}\n  090064 (22000): Warehouse '{wh}' cannot be resumed because resource monitor 'RM_MONTHLY' has exceeded its quota.", "dbt model {table} cannot run: warehouse {wh} is blocked by resource monitor quota."),
        ("res_af_2", "airflow", "[{dag}.{task}] ERROR - OSError: [Errno 28] No space left on device: '/tmp/{file}'", "Worker disk is full while writing /tmp/{file}."),
    ])

cat("NETWORK_CONNECTIVITY", "high", True,
    ["Test connectivity (DNS, port, firewall) from the runtime to the host",
     "Check for maintenance/outages on the target, then retry"],
    {"adf": "Check the self-hosted integration runtime is online and the firewall/private endpoint allows the port",
     "snowflake": "Check network policies / allowed IPs and private link settings",
     "kafka": "Verify bootstrap.servers, listener config and security group rules",
     "spark": "Check VNet/NSG rules and private endpoints from the cluster",
     "airflow": "Test from the worker with nc/curl; check proxy and egress rules",
     "dbt": "Check network policy / allowed IPs for the dbt runner"},
    [
        ("net_adf_1", "adf", "ErrorCode=UserErrorSelfHostedIntegrationRuntimeOffline,'The self-hosted integration runtime 'SHIR-ONPREM-01' is offline. Linked service: {ls}'", "Self-hosted integration runtime used by {ls} is offline."),
        ("net_adf_2", "adf", "ErrorCode=SqlFailedToConnect,'A network-related or instance-specific error occurred while establishing a connection to SQL Server. The server was not found or was not accessible. (provider: TCP Provider, error: 0 - A connection attempt failed) Host: {host}'", "Network path from the integration runtime to {host} is blocked or the server is down."),
        ("net_kafka_1", "kafka", "WARN [Consumer clientId=consumer-cg-{task}] Connection to node -1 ({host}) could not be established. Broker may not be available. org.apache.kafka.common.errors.DisconnectException", "Client cannot reach Kafka broker {host}."),
        ("net_sf_1", "snowflake", "250003 (08001): Failed to execute request: HTTPSConnectionPool(host='{host}', port=443): Max retries exceeded with url: /session/v1/login-request (Caused by NewConnectionError: [Errno 111] Connection refused)", "Connection to Snowflake host {host} was refused."),
        ("net_sf_2", "snowflake", "390422 (08001): Incoming request with IP/Token 10.{line}.{exec}.{stage} is not allowed to access Snowflake. Contact your account administrator.", "Client IP is blocked by a Snowflake network policy."),
        ("net_af_1", "airflow", "[{dag}.{task}] ERROR - requests.exceptions.ConnectionError: HTTPSConnectionPool(host='{host}', port={port}): Max retries exceeded (Caused by NameResolutionError: Failed to resolve '{host}')", "DNS resolution failed for {host} from the Airflow worker."),
        ("net_spark_1", "spark", "java.net.SocketTimeoutException: connect timed out while connecting to {host}:{port}\n\tat java.net.PlainSocketImpl.socketConnect(Native Method)", "Spark job could not open a socket to {host}:{port}."),
        ("net_adf_3", "adf", "ErrorCode=SslHandshakeFailed,'The SSL connection could not be established to {host}: The remote certificate is invalid according to the validation procedure.'", "TLS handshake with {host} failed: certificate is invalid or expired."),
        ("net_af_2", "airflow", "[{dag}.{task}] ERROR - ssl.SSLCertVerificationError: [SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed: certificate has expired (_ssl.c:1006) host={host}", "TLS certificate of {host} has expired."),
        ("net_dbt_1", "dbt", "Database Error\n  250001 (08001): Failed to connect to DB: {host}:443. Connection reset by peer.", "Connection to {host} was reset during dbt connect."),
    ])

cat("UPSTREAM_DEPENDENCY", "low", True,
    ["Find the first failed upstream job in the chain - this failure is a symptom",
     "Fix and re-run the upstream job, then clear/re-trigger the downstream tasks"],
    {"airflow": "Inspect the upstream task log, fix it, then clear the downstream tasks with 'Clear downstream'",
     "dbt": "Run dbt build --select result:error+ --state target to rebuild from the failed node",
     "adf": "Check the parent/trigger pipeline run and the dependency condition (Succeeded/Completed)",
     "snowflake": "Check the predecessor task in the task graph with TASK_HISTORY()",
     "spark": "Check the upstream job in the workflow/orchestrator run",
     "kafka": "Check the upstream producer or connector health"},
    [
        ("up_af_1", "airflow", "[{dag}.{task}] INFO - Dependencies not met for <TaskInstance: {dag}.{task} manual__2026-11-{line:02d}>, dependency 'Trigger Rule' FAILED: Task's trigger rule 'all_success' requires all upstream tasks to have succeeded, but found 1 non-success(es). upstream_states=..., upstream_task_ids={{'extract_{table}'}}. State: upstream_failed", "Task {task} did not run because upstream task extract_{table} failed."),
        ("up_dbt_1", "dbt", "Completed with 1 error and 0 warnings:\nSKIP relation {schema}.{table} due to ephemeral model error\nSKIP 7 models: upstream model {ref_model} failed", "Model {table} was skipped because upstream model {ref_model} failed."),
        ("up_adf_1", "adf", "Pipeline {pipeline} skipped activity {activity}: dependency condition 'Succeeded' not met. Upstream activity 'Copy_{table}' status: Failed.", "{activity} was skipped because upstream activity Copy_{table} failed."),
        ("up_sf_1", "snowflake", "Task {TABLE}_LOAD skipped: predecessor task {db}.{schema}.T_EXTRACT did not complete successfully. Graph run {run_id}.", "Snowflake task was skipped because predecessor T_EXTRACT failed."),
        ("up_af_2", "airflow", "[{dag}.{task}] ERROR - ExternalTaskSensor: The external DAG upstream_{table} failed. Upstream DAG run state: failed", "Upstream DAG upstream_{table} failed, so {dag}.{task} cannot proceed."),
        ("up_dbt_2", "dbt", "Freshness check failed for source raw.{table}: max loaded_at is {mins} hours old (error_after: 24 hours)", "Source raw.{table} is stale: the upstream load has not delivered new data."),
        ("up_adf_2", "adf", "Execute Pipeline activity failed: child pipeline {pipeline} failed with error in activity {activity}. RunId: {run_id}", "Parent pipeline failed because child pipeline {pipeline} failed in {activity}."),
        ("up_spark_1", "spark", "Workflow run {run_id}: task transform_{table} was not run because dependency ingest_{table} ended in state FAILED", "transform_{table} did not run because ingest_{table} failed."),
        ("up_kafka_1", "kafka", "Connector sink-{table} task 0: no records received from {topic} for {mins} minutes; upstream source connector status FAILED", "Sink is idle because the upstream source connector for {topic} failed."),
        ("up_af_3", "airflow", "[{dag}.{task}] WARNING - Marking task as UPSTREAM_FAILED. dag_id={dag}, task_id={task}, run_id=scheduled__2026-11-{line:02d}", "Task {task} marked UPSTREAM_FAILED due to an earlier failed task."),
    ])

cat("SYNTAX_COMPILATION", "medium", False,
    ["Open the compiled SQL/code at the line reported and fix the syntax",
     "Run the change in dev/CI before deploying to production"],
    {"dbt": "Run dbt compile -s <model> and inspect target/compiled; fix the Jinja/ref or SQL",
     "snowflake": "Test the statement in a worksheet; check reserved words, commas and quotes",
     "adf": "Validate the pipeline and fix the dynamic content expression / SQL in the activity",
     "spark": "Fix the SQL/PySpark expression and add a unit test",
     "airflow": "Fix the DAG import error and test with airflow dags test",
     "kafka": "Fix the connector config JSON / SMT expression"},
    [
        ("syn_sf_1", "snowflake", "001003 (42000): SQL compilation error:\nsyntax error line {line} at position 12 unexpected 'FROM'.", "SQL syntax error at line {line} near 'FROM' (likely a trailing comma or missing expression)."),
        ("syn_sf_2", "snowflake", "002141 (42601): SQL compilation error: Unknown function TO_TIMESTAMP_TZZ", "The query calls an unknown function TO_TIMESTAMP_TZZ (typo)."),
        ("syn_dbt_1", "dbt", "Compilation Error in model {table} (models/{table}.sql)\n  Model 'model.analytics.{table}' depends on a node named '{ref_model}' which was not found", "Model {table} uses ref('{ref_model}'), which does not exist (typo or disabled model)."),
        ("syn_dbt_2", "dbt", "Compilation Error in model {table} (models/{table}.sql)\n  unexpected '}}', expected ')'\n    line {line}\n      {{{{ config(materialized='incremental' }}}}", "Jinja syntax error in model {table} at line {line}: unbalanced parentheses in config()."),
        ("syn_dbt_3", "dbt", "Compilation Error in macro generate_schema_name (macros/generate_schema_name.sql)\n  'target_schema' is undefined", "Macro generate_schema_name references an undefined variable 'target_schema'."),
        ("syn_adf_1", "adf", "The expression 'concat(pipeline().parameters.folder, '/', formatDateTime(utcnow(), 'yyyyMMdd')' cannot be evaluated because of missing closing parenthesis. Activity: {activity}", "Dynamic content expression in {activity} has a missing closing parenthesis."),
        ("syn_adf_2", "adf", "ErrorCode=SqlOperationFailed,'Incorrect syntax near the keyword 'WHERE'.' Activity {activity}, query line {line}", "SQL in {activity} has a syntax error near WHERE."),
        ("syn_spark_1", "spark", "ParseException: [PARSE_SYNTAX_ERROR] Syntax error at or near 'SELECT'.(line {line}, pos 4)\n== SQL ==\nSELECT {column}, SELECT", "Spark SQL syntax error at line {line} near SELECT."),
        ("syn_af_1", "airflow", "Broken DAG: [/opt/airflow/dags/{dag}.py] Traceback: File \"/opt/airflow/dags/{dag}.py\", line {line}\n    task_{task} >> \nSyntaxError: invalid syntax", "DAG file {dag}.py fails to import because of a Python syntax error at line {line}."),
        ("syn_af_2", "airflow", "Broken DAG: [/opt/airflow/dags/{dag}.py] ModuleNotFoundError: No module named 'pandas_gbq'", "DAG {dag} imports a missing Python package (pandas_gbq)."),
    ])

cat("CONCURRENCY_LOCK", "low", True,
    ["Check which other job held the lock at the same time",
     "Retry with backoff and reschedule overlapping jobs so they do not write the same object together"],
    {"snowflake": "Check LOCK_WAIT_TIMEOUT and SHOW TRANSACTIONS; avoid concurrent MERGEs into the same table",
     "adf": "Set pipeline concurrency to 1 or add retry with interval on the activity",
     "dbt": "Avoid parallel runs of the same job; use dbt Cloud job queueing",
     "spark": "Use Delta optimistic concurrency retries or partition the writes to avoid conflicts",
     "airflow": "Use max_active_runs=1 or a pool to serialise writers",
     "kafka": "Check for duplicate connector tasks / consumer instances"},
    [
        ("lock_sf_1", "snowflake", "000625 (57014): Statement '{query_id}' has locked table '{TABLE}' in transaction {pid} and this lock has not yet been released. Your statement was aborted because the number of waiters for this lock exceeds the 20 statements limit.", "Too many statements queued for a lock on {TABLE}; concurrent writers are colliding."),
        ("lock_sf_2", "snowflake", "Statement reached its lock wait timeout of {lock_secs} seconds on table {TABLE}. Lock held by statement {query_id}.", "Query waited {lock_secs}s for a lock on {TABLE} held by another statement."),
        ("lock_adf_1", "adf", "ErrorCode=SqlOperationFailed,'Transaction (Process ID {pid}) was deadlocked on lock resources with another process and has been chosen as the deadlock victim. Rerun the transaction.'", "SQL Server deadlock: this activity was chosen as the deadlock victim."),
        ("lock_spark_1", "spark", "io.delta.exceptions.ConcurrentAppendException: Files were added to partition [dt=2026-11-{line:02d}] by a concurrent update. Please try the operation again.", "Concurrent write to the same Delta partition caused a conflict."),
        ("lock_spark_2", "spark", "io.delta.exceptions.ConcurrentDeleteReadException: This transaction attempted to read one or more files that were deleted by a concurrent update.", "Delta transaction conflicted with a concurrent delete/OPTIMIZE."),
        ("lock_af_1", "airflow", "[{dag}.{task}] ERROR - psycopg2.errors.DeadlockDetected: deadlock detected DETAIL: Process {pid} waits for ShareLock on transaction; blocked by process {exec}{stage}.", "Postgres deadlock between task {task} and another process."),
        ("lock_dbt_1", "dbt", "Database Error in model {table}\n  000625 (57014): Statement has locked table '{TABLE}' and this lock has not yet been released.", "dbt model {table} was blocked by another transaction holding a lock on {TABLE}."),
        ("lock_af_2", "airflow", "[{dag}.{task}] ERROR - OperationalError: (1205, 'Lock wait timeout exceeded; try restarting transaction')", "MySQL lock wait timeout for task {task}."),
        ("lock_adf_2", "adf", "ErrorCode=SqlOperationFailed,'Lock request time out period exceeded.' Table: dbo.{table}, Activity: {activity}", "Lock request timed out on dbo.{table}."),
        ("lock_kafka_1", "kafka", "org.apache.kafka.common.errors.ProducerFencedException: There is a newer producer with the same transactionalId which fences the current one.", "Two producer instances share the same transactional.id; the older one was fenced."),
    ])

cat("THROTTLING", "low", True,
    ["Confirm the rate limit/quota from the error and the provider docs",
     "Add exponential backoff with jitter and reduce request concurrency"],
    {"adf": "Lower the ForEach batch count / copy parallelism and add retry with interval",
     "airflow": "Use a pool to limit concurrency and add retries with retry_exponential_backoff",
     "snowflake": "Spread load over time or use a multi-cluster warehouse",
     "spark": "Reduce partitions writing to the API/storage concurrently",
     "kafka": "Check client quotas (produce/fetch byte-rate) and raise them if justified",
     "dbt": "Reduce threads in profiles.yml"},
    [
        ("thr_adf_1", "adf", "ErrorCode=RestCallFailedWithClientError,'Rest call failed with client error, status code 429 TooManyRequests. Retry-After: {retry_after}.' Request URL: https://{host}/api/v1/{table}", "API {host} returned 429 Too Many Requests: the rate limit was exceeded."),
        ("thr_adf_2", "adf", "ErrorCode=AdlsGen2OperationFailed,'Operation returned an invalid status code 'ServiceUnavailable'. ErrorCode: 'ServerBusy'. Ingress is over the account limit.'", "Storage account is throttling requests (ServerBusy, ingress limit)."),
        ("thr_af_1", "airflow", "[{dag}.{task}] ERROR - requests.exceptions.HTTPError: 429 Client Error: Too Many Requests for url: https://{host}/v2/{table}?page={line}", "API {host} rate limit hit while paging {table}."),
        ("thr_af_2", "airflow", "[{dag}.{task}] ERROR - google.api_core.exceptions.TooManyRequests: 429 Exceeded rate limits: too many table update operations for this table", "BigQuery table update rate limit exceeded."),
        ("thr_spark_1", "spark", "com.amazonaws.services.s3.model.AmazonS3Exception: Slow Down (Service: Amazon S3; Status Code: 503; Error Code: SlowDown)", "S3 is throttling the Spark job (503 SlowDown)."),
        ("thr_kafka_1", "kafka", "WARN Throttled produce request for client {user}: throttle_time_ms={lock_secs}00 (quota violation producer_byte_rate)", "Producer {user} is being throttled by a Kafka byte-rate quota."),
        ("thr_sf_1", "snowflake", "Too many concurrent requests. Request was rejected: account has exceeded the maximum of 200 concurrent Snowpipe REST requests. Retry later.", "Snowpipe REST API concurrency limit exceeded."),
        ("thr_adf_3", "adf", "ErrorCode=ODataRequestFailed,'Request to SAP OData service failed: 503 Service Unavailable - request limit reached for user {user}.'", "SAP OData service is rate-limiting user {user}."),
        ("thr_af_3", "airflow", "[{dag}.{task}] ERROR - botocore.exceptions.ClientError: An error occurred (ThrottlingException) when calling the PutRecords operation: Rate exceeded", "AWS API ThrottlingException: request rate exceeded."),
        ("thr_dbt_1", "dbt", "Database Error\n  Too many requests: query rate limit exceeded for the current account (HTTP 429). Retrying in {retry_after}s failed.", "dbt runs exceeded the warehouse/account query rate limit."),
    ])

# A few templates break their category's default retry behaviour
# (e.g. an expired TLS certificate will not fix itself by retrying).
RETRYABLE_OVERRIDE = {
    "net_adf_3": False, "net_af_2": False, "net_sf_2": False,
    "res_sf_1": False, "res_sf_2": False, "res_dbt_1": False,
    "src_dbt_1": False, "src_adf_3": False,
}

PLATFORM_NAMES = {"adf": "Azure Data Factory", "dbt": "dbt", "snowflake": "Snowflake",
                  "kafka": "Kafka", "spark": "Spark", "airflow": "Airflow"}

# --------------------------------------------------------------------------
# Noise / context wrappers
# --------------------------------------------------------------------------
INFO_LINES = {
    "adf": ["Pipeline run {run_id} started by trigger TR_Daily_0600", "Activity {activity} queued on AutoResolveIntegrationRuntime",
            "Copy activity reading from {ls}", "Lookup returned watermark 2026-11-{line:02d}T00:00:00Z"],
    "dbt": ["Running with dbt=1.8.7", "Found 214 models, 512 data tests, 48 sources", "Concurrency: 8 threads (target='prod')",
            "1 of 214 START sql incremental model {schema}.{ref_model} ...... [RUN]"],
    "snowflake": ["USE WAREHOUSE {wh};", "ALTER SESSION SET QUERY_TAG='{pipeline}';", "COPY INTO {fq_table} FROM @{container}_stage",
                  "MERGE INTO {fq_table} t USING stg s ON t.id = s.id"],
    "kafka": ["INFO [Consumer clientId=consumer-cg-{task}] Subscribed to topic(s): {topic}",
              "INFO Kafka version: 3.7.1", "INFO [Worker clientId=connect-1] Starting connector sink-{table}"],
    "spark": ["INFO SparkContext: Running Spark version 3.5.1", "INFO DAGScheduler: Submitting stage {stage}",
              "INFO TaskSetManager: Starting task {exec}.0 in stage {stage}.0", "WARN TaskSetManager: Lost task {exec}.0 in stage {stage}.0"],
    "airflow": ["[{dag}.{task}] INFO - Starting attempt 1 of 3", "[{dag}.{task}] INFO - Executing <Task(PythonOperator): {task}>",
                "[{dag}.{task}] INFO - Running on host worker-{exec}"],
}


def ts():
    d = datetime(2026, 1, 1) + timedelta(seconds=random.randint(0, 340 * 86400),
                                         milliseconds=random.randint(0, 999))
    ms = f"{d.microsecond // 1000:03d}"
    return random.choice([d.strftime("%Y-%m-%d %H:%M:%S"),
                          d.strftime("%Y-%m-%dT%H:%M:%S.") + ms + "Z",
                          "[" + d.strftime("%Y-%m-%d %H:%M:%S,") + ms + "]"])


def safe_format(text, slots):
    try:
        return text.format(**slots)
    except (KeyError, IndexError, ValueError):
        return text


def wrap_log(core, platform, slots):
    lines = []
    n_info = random.choice([0, 0, 1, 2, 3])
    for line in random.sample(INFO_LINES[platform], k=min(n_info, len(INFO_LINES[platform]))):
        lines.append(f"{ts()} {safe_format(line, slots)}" if random.random() < 0.7 else safe_format(line, slots))
    error_prefix = random.choice(["", "ERROR ", "FATAL ", f"{ts()} ERROR ", "Error: ", "Failed: "])
    lines.append(error_prefix + core)
    if random.random() < 0.25:
        lines.append(random.choice([f"RunId: {slots['run_id']}", f"Query ID: {slots['query_id']}",
                                    "Retry attempt 3 of 3 failed.", "Marking task as FAILED.",
                                    "Done. PASS=180 WARN=2 ERROR=1 SKIP=31 TOTAL=214"]))
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Example builder
# --------------------------------------------------------------------------
def build_example(category, template, idx):
    spec = CATEGORIES[category]
    tid, platform, log_t, cause_t = template
    slots = fill()
    core = safe_format(log_t, slots)
    log = wrap_log(core, platform, slots)
    fix_steps = list(spec["fix_common"])
    plat_fix = spec["fix_platform"].get(platform)
    if plat_fix:
        fix_steps.insert(1, safe_format(plat_fix, slots))
    diagnosis = {
        "category": category,
        "platform": platform,
        "severity": spec["severity"],
        "retryable": RETRYABLE_OVERRIDE.get(tid, spec["retryable"]),
        "root_cause": safe_format(cause_t, slots),
        "fix_steps": fix_steps,
    }
    return {"id": f"pd-{idx:06d}", "template_id": tid, "log": log, **diagnosis,
            "target_json": json.dumps(diagnosis, ensure_ascii=False)}


def split_templates(holdout_frac, rng):
    """Hold out ~holdout_frac of each category's templates for the test split."""
    train_t, test_t = {}, {}
    for c, spec in CATEGORIES.items():
        ts_ = list(spec["templates"])
        rng.shuffle(ts_)
        k = max(1, round(len(ts_) * holdout_frac))
        test_t[c], train_t[c] = ts_[:k], ts_[k:]
    return train_t, test_t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4000, help="total examples (approx.)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--holdout_frac", type=float, default=0.2)
    ap.add_argument("--out", default="./output")
    args = ap.parse_args()

    random.seed(args.seed)
    rng = random.Random(args.seed)
    os.makedirs(args.out, exist_ok=True)
    train_t, test_t = split_templates(args.holdout_frac, rng)

    cats = list(CATEGORIES)
    per_cat = args.n // len(cats)
    n_test_seen = int(per_cat * 0.10)     # in-distribution test (seen templates)
    n_test_unseen = int(per_cat * 0.10)   # held-out templates
    n_val = int(per_cat * 0.10)
    n_train = per_cat - n_test_seen - n_test_unseen - n_val

    splits = {"train": [], "validation": [], "test": []}
    idx = 0
    for c in cats:
        for split, n, pool, tag in [("train", n_train, train_t[c], "seen"),
                                    ("validation", n_val, train_t[c], "seen"),
                                    ("test", n_test_seen, train_t[c], "seen"),
                                    ("test", n_test_unseen, test_t[c], "unseen")]:
            for _ in range(n):
                ex = build_example(c, random.choice(pool), idx)
                ex["template_seen_in_train"] = tag == "seen"
                splits[split].append(ex)
                idx += 1

    # de-duplicate identical logs within each split
    for s in splits:
        seen, uniq = set(), []
        for ex in splits[s]:
            if ex["log"] not in seen:
                seen.add(ex["log"])
                uniq.append(ex)
        random.shuffle(uniq)
        splits[s] = uniq
        with open(os.path.join(args.out, f"{s}.jsonl"), "w", encoding="utf-8") as f:
            for ex in uniq:
                f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    taxonomy = {c: {"severity": v["severity"], "retryable": v["retryable"],
                    "n_templates": len(v["templates"]),
                    "heldout_templates": [t[0] for t in test_t[c]]} for c, v in CATEGORIES.items()}
    with open(os.path.join(args.out, "taxonomy.json"), "w") as f:
        json.dump(taxonomy, f, indent=2)

    print({s: len(v) for s, v in splits.items()},
          "| categories:", len(cats),
          "| templates:", sum(len(v["templates"]) for v in CATEGORIES.values()))


if __name__ == "__main__":
    main()
