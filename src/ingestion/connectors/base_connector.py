"""
Base Connector

Abstract base class for all data source connectors.
Defines the interface that all connectors must implement.
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
from enum import Enum
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataSourceType(Enum):
    """Enumeration of supported data source types"""
    SQL = "sql"
    FILE = "file"
    API = "api"
    MONGODB = "mongodb"
    ELASTICSEARCH = "elasticsearch"
    CUSTOM = "custom"


@dataclass
class ConnectionStatus:
    """
    Represents the status of a connection attempt
    
    Attributes:
        connected: Whether connection was successful
        message: Status message
        details: Additional connection details
    """
    connected: bool
    message: str
    details: Dict[str, Any] = None
    
    def __repr__(self):
        status = "✅ CONNECTED" if self.connected else "❌ FAILED"
        return f"ConnectionStatus({status}: {self.message})"


class BaseConnector(ABC):
    """
    Abstract base class for data source connectors
    
    All connector implementations must inherit from this class
    and implement the required methods.
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize connector with configuration
        
        Args:
            config: Configuration dictionary containing connection parameters
        """
        self.config = config
        self.source_id = config.get('id', 'unknown')
        self.connected = False
    
    @abstractmethod
    def connect(self) -> ConnectionStatus:
        """
        Establish connection to the data source
        
        Returns:
            ConnectionStatus object indicating success or failure
        """
        pass
    
    @abstractmethod
    def disconnect(self) -> bool:
        """
        Close connection to the data source
        
        Returns:
            True if disconnection was successful
        """
        pass
    
    @abstractmethod
    def test_connection(self) -> ConnectionStatus:
        """
        Test the connection without establishing persistent connection
        
        Returns:
            ConnectionStatus object
        """
        pass
    
    @abstractmethod
    def extract(self, config: Dict[str, Any] = None) -> List[Dict[str, Any]]:
        """
        Extract data from the source
        
        Args:
            config: Optional extraction configuration
        
        Returns:
            List of data items (each item is a dictionary)
        """
        pass
    
    @abstractmethod
    def _get_source_type(self) -> DataSourceType:
        """
        Get the type of this data source
        
        Returns:
            DataSourceType enum value
        """
        pass
    
    def get_metadata(self) -> Dict[str, Any]:
        """
        Get metadata about this connector
        
        Returns:
            Dictionary containing connector metadata
        """
        return {
            'source_id': self.source_id,
            'source_type': self._get_source_type().value,
            'connected': self.connected,
            'config': self._sanitize_config(self.config)
        }
    
    def _sanitize_config(self, config: Dict[str, Any]) -> Dict[str, Any]:
        """
        Remove sensitive information from config for logging
        
        Args:
            config: Configuration dictionary
        
        Returns:
            Sanitized configuration
        """
        sanitized = config.copy()
        
        # Remove sensitive keys
        sensitive_keys = ['password', 'api_key', 'token', 'secret', 'credentials']
        for key in sensitive_keys:
            if key in sanitized:
                sanitized[key] = '***REDACTED***'
        
        return sanitized
    
    def _log_connection_attempt(self, action: str):
        """Log connection attempt"""
        logger.info(f"🔌 [{self.source_id}] Attempting {action}...")
    
    def _log_connection_success(self, action: str):
        """Log successful connection"""
        logger.info(f"✅ [{self.source_id}] {action} successful")
    
    def _log_connection_failure(self, action: str, error: str):
        """Log connection failure"""
        logger.error(f"❌ [{self.source_id}] {action} failed: {error}")


class MockConnector(BaseConnector):
    """
    Mock connector for testing purposes
    
    Returns dummy data without connecting to any real source.
    """
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.mock_data = [
            {
                'id': '1',
                'title': 'Tempered Glass',
                'content': 'Tempered glass is a type of safety glass processed by controlled thermal treatments.'
            },
            {
                'id': '2',
                'title': 'Laminated Glass',
                'content': 'Laminated glass is a type of safety glass that holds together when shattered.'
            }
        ]
    
    def _get_source_type(self) -> DataSourceType:
        return DataSourceType.CUSTOM
    
    def connect(self) -> ConnectionStatus:
        """Mock connection always succeeds"""
        self.connected = True
        return ConnectionStatus(
            connected=True,
            message="Mock connector connected",
            details={'mock': True}
        )
    
    def disconnect(self) -> bool:
        """Mock disconnection always succeeds"""
        self.connected = False
        return True
    
    def test_connection(self) -> ConnectionStatus:
        """Test always succeeds for mock"""
        return ConnectionStatus(
            connected=True,
            message="Mock connector test successful"
        )
    
    def extract(self, config: Dict[str, Any] = None) -> List[Dict[str, Any]]:
        """Return mock data"""
        logger.info(f"📥 [{self.source_id}] Extracting mock data...")
        return self.mock_data

class ConnectorFactory:
    """
    Factory class for creating connector instances.
    
    Usage:
        # Register a connector
        ConnectorFactory.register("sql", SQLConnector)
        
        # Create a connector
        config = {"type": "sql", "database": "mydb"}
        connector = ConnectorFactory.create(config)
    """
    
    _registry = {}
    
    @classmethod
    def register(cls, connector_type, connector_class):
        """Register a connector type."""
        cls._registry[connector_type] = connector_class
        print(f"Registered connector: {connector_type}")
    
    @classmethod
    def create(cls, config):
        """Create a connector from config."""
        connector_type = config.get("type")
        if connector_type not in cls._registry:
            raise ValueError(f"Unknown connector type: {connector_type}")
        return cls._registry[connector_type](config)



# Example usage
if __name__ == "__main__":
    print("Base Connector - Example Usage")
    print("=" * 50)
    print()
    
    # Create mock connector
    config = {
        'id': 'test_source',
        'type': 'mock'
    }
    
    connector = MockConnector(config)
    
    # Test connection
    print("1. Testing connection:")
    status = connector.test_connection()
    print(f"   {status}")
    print()
    
    # Connect
    print("2. Connecting:")
    status = connector.connect()
    print(f"   {status}")
    print()
    
    # Get metadata
    print("3. Connector metadata:")
    metadata = connector.get_metadata()
    for key, value in metadata.items():
        print(f"   {key}: {value}")
    print()
    
    # Extract data
    print("4. Extracting data:")
    data = connector.extract()
    print(f"   Extracted {len(data)} items:")
    for item in data:
        print(f"     - {item['title']}")
    print()
    
    # Disconnect
    print("5. Disconnecting:")
    success = connector.disconnect()
    print(f"   {'✅ Success' if success else '❌ Failed'}")



# ============================================================================
# FACTORY PATTERN FOR CREATING CONNECTORS
# ============================================================================

