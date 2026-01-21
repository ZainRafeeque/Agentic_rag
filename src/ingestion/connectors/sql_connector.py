"""
SQL Connector

Connector for SQL databases (PostgreSQL, MySQL, SQLite, SQL Server, Oracle).
Supports table extraction, query execution, and incremental sync.
"""

from typing import List, Dict, Any, Optional
import logging

from .base_connector import BaseConnector, ConnectionStatus, DataSourceType


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SQLConnector(BaseConnector):
    """
    Connector for SQL databases
    
    Supports:
    - PostgreSQL
    - MySQL
    - SQLite
    - SQL Server
    - Oracle
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize SQL connector
        
        Args:
            config: Configuration dictionary with:
                - dialect: Database type (postgresql, mysql, sqlite, etc.)
                - host: Database host (not needed for SQLite)
                - port: Database port
                - database: Database name
                - username: Database username
                - password: Database password
                - tables: List of tables to extract
        """
        super().__init__(config)
        self.dialect = config.get('dialect', 'sqlite')
        self.host = config.get('host', 'localhost')
        self.port = config.get('port', self._get_default_port())
        self.database = config.get('database')
        self.username = config.get('username')
        self.password = config.get('password')
        self.tables = config.get('tables', [])
        
        self.engine = None
        self.connection = None
    
    def _get_source_type(self) -> DataSourceType:
        return DataSourceType.SQL
    
    def _get_default_port(self) -> int:
        """Get default port for database dialect"""
        ports = {
            'postgresql': 5432,
            'mysql': 3306,
            'mssql': 1433,
            'oracle': 1521
        }
        return ports.get(self.dialect, 5432)
    
    def connect(self) -> ConnectionStatus:
        """
        Connect to SQL database
        
        Returns:
            ConnectionStatus
        """
        self._log_connection_attempt("database connection")
        
        try:
            from sqlalchemy import create_engine
            
            # Build connection string
            conn_string = self._build_connection_string()
            
            # Create engine
            self.engine = create_engine(conn_string)
            
            # Test connection
            with self.engine.connect() as conn:
                conn.execute("SELECT 1")
            
            self.connected = True
            self._log_connection_success("database connection")
            
            return ConnectionStatus(
                connected=True,
                message=f"Connected to {self.dialect} database",
                details={
                    'dialect': self.dialect,
                    'database': self.database,
                    'host': self.host
                }
            )
            
        except ImportError:
            self._log_connection_failure("database connection", "SQLAlchemy not installed")
            return ConnectionStatus(
                connected=False,
                message="SQLAlchemy not installed. Install with: pip install sqlalchemy"
            )
        except Exception as e:
            self._log_connection_failure("database connection", str(e))
            return ConnectionStatus(
                connected=False,
                message=f"Connection failed: {str(e)}"
            )
    
    def disconnect(self) -> bool:
        """
        Disconnect from database
        
        Returns:
            True if successful
        """
        try:
            if self.engine:
                self.engine.dispose()
            self.connected = False
            logger.info(f"✅ [{self.source_id}] Disconnected from database")
            return True
        except Exception as e:
            logger.error(f"❌ [{self.source_id}] Disconnect failed: {e}")
            return False
    
    def test_connection(self) -> ConnectionStatus:
        """
        Test database connection
        
        Returns:
            ConnectionStatus
        """
        status = self.connect()
        if status.connected:
            self.disconnect()
        return status
    
    def extract(self, config: Dict[str, Any] = None) -> List[Dict[str, Any]]:
        """
        Extract data from database tables
        
        Args:
            config: Optional extraction configuration with:
                - tables: List of table names or table configs
                - query: Custom SQL query
        
        Returns:
            List of data items
        """
        if not self.connected:
            logger.warning("⚠️  Not connected. Attempting to connect...")
            status = self.connect()
            if not status.connected:
                logger.error("❌ Cannot extract: connection failed")
                return []
        
        config = config or self.config
        tables = config.get('tables', self.tables)
        custom_query = config.get('query')
        
        data = []
        
        # Custom query
        if custom_query:
            logger.info(f"📥 Executing custom query...")
            data.extend(self._execute_query(custom_query))
        
        # Table extraction
        elif tables:
            logger.info(f"📥 Extracting from {len(tables)} tables...")
            for table in tables:
                table_data = self._extract_table(table)
                data.extend(table_data)
        
        else:
            logger.warning("⚠️  No tables or query specified")
        
        logger.info(f"✅ Extracted {len(data)} rows from database")
        return data
    
    def _build_connection_string(self) -> str:
        """
        Build SQLAlchemy connection string
        
        Returns:
            Connection string
        """
        if self.dialect == 'sqlite':
            # SQLite: sqlite:///path/to/database.db or sqlite:///:memory:
            return f"sqlite:///{self.database}"
        
        # Other databases: dialect://username:password@host:port/database
        auth = f"{self.username}:{self.password}@" if self.username else ""
        return f"{self.dialect}://{auth}{self.host}:{self.port}/{self.database}"
    
    def _extract_table(self, table_config: Any) -> List[Dict[str, Any]]:
        """
        Extract data from a single table
        
        Args:
            table_config: Table name (string) or table configuration (dict)
        
        Returns:
            List of rows as dictionaries
        """
        # Parse table config
        if isinstance(table_config, str):
            table_name = table_config
            columns = None
            where_clause = None
        else:
            table_name = table_config.get('name')
            columns = table_config.get('columns')
            where_clause = table_config.get('where')
        
        # Build query
        col_str = ', '.join(columns) if columns else '*'
        query = f"SELECT {col_str} FROM {table_name}"
        if where_clause:
            query += f" WHERE {where_clause}"
        
        logger.info(f"📊 Extracting from table: {table_name}")
        
        # Execute query
        return self._execute_query(query, table_name)
    
    def _execute_query(self, query: str, source_name: str = "query") -> List[Dict[str, Any]]:
        """
        Execute SQL query and return results
        
        Args:
            query: SQL query string
            source_name: Name of the source (for metadata)
        
        Returns:
            List of rows as dictionaries
        """
        try:
            with self.engine.connect() as conn:
                result = conn.execute(query)
                
                # Convert to list of dictionaries
                rows = []
                for row in result:
                    row_dict = dict(row._mapping)
                    
                    # Add metadata
                    row_dict['_source_id'] = self.source_id
                    row_dict['_source_type'] = 'sql'
                    row_dict['_table'] = source_name
                    
                    rows.append(row_dict)
                
                logger.info(f"   Retrieved {len(rows)} rows")
                return rows
                
        except Exception as e:
            logger.error(f"❌ Query failed: {e}")
            return []


# Example usage
if __name__ == "__main__":
    print("SQL Connector - Example Usage")
    print("=" * 50)
    print()
    
    # Example 1: SQLite (in-memory)
    print("Example 1: SQLite In-Memory Database")
    print("-" * 50)
    
    config = {
        'id': 'test_sqlite',
        'dialect': 'sqlite',
        'database': ':memory:',
        'tables': ['products']
    }
    
    connector = SQLConnector(config)
    
    # Connect
    status = connector.connect()
    print(f"Connection: {status}")
    print()
    
    if status.connected:
        # Create test table
        with connector.engine.connect() as conn:
            conn.execute("""
                CREATE TABLE products (
                    id INTEGER PRIMARY KEY,
                    name TEXT,
                    description TEXT
                )
            """)
            conn.execute("""
                INSERT INTO products VALUES
                (1, 'Tempered Glass', 'High-strength safety glass'),
                (2, 'Laminated Glass', 'Safety glass that holds together'),
                (3, 'Float Glass', 'Standard flat glass')
            """)
            conn.commit()
        
        # Extract data
        data = connector.extract()
        print(f"Extracted {len(data)} rows:")
        for row in data:
            print(f"  - {row.get('name')}: {row.get('description')}")
        print()
        
        # Disconnect
        connector.disconnect()
    
    print()
    print("=" * 50)
    print("For PostgreSQL/MySQL, use:")
    print()
    print("config = {")
    print("    'id': 'my_database',")
    print("    'dialect': 'postgresql',")
    print("    'host': 'localhost',")
    print("    'port': 5432,")
    print("    'database': 'mydb',")
    print("    'username': 'user',")
    print("    'password': 'pass',")
    print("    'tables': ['products', 'orders']")
    print("}")
