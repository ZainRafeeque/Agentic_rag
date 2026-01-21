"""
Configuration Loader

Loads and validates client configurations for data sources.
Supports YAML and JSON configuration files.
"""

import logging
from typing import Dict, Any, List, Optional
from pathlib import Path
from dataclasses import dataclass

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class DataSourceConfig:
    """Configuration for a single data source"""
    id: str
    type: str
    enabled: bool
    config: Dict[str, Any]
    vectorize_strategy: str
    sync_schedule: Optional[str] = None
    
    def __repr__(self):
        status = "enabled" if self.enabled else "disabled"
        return f"DataSourceConfig(id={self.id}, type={self.type}, {status})"


@dataclass
class ClientConfig:
    """Complete client configuration"""
    client_id: str
    client_name: str
    data_sources: List[DataSourceConfig]
    vectorization: Dict[str, Any]
    sync: Dict[str, Any]
    
    def __repr__(self):
        return f"ClientConfig(id={self.client_id}, sources={len(self.data_sources)})"


class ConfigLoader:
    """
    Loads and validates client configurations
    """
    
    def __init__(self, config_dir: str = "configs/clients"):
        """
        Initialize config loader
        
        Args:
            config_dir: Directory containing client config files
        """
        self.config_dir = Path(config_dir)
        logger.info(f"📂 Config directory: {self.config_dir}")
    
    def load_client_config(self, client_id: str) -> Optional[ClientConfig]:
        """
        Load configuration for a specific client
        
        Args:
            client_id: Client identifier
        
        Returns:
            ClientConfig object or None if not found
        """
        # Try YAML first, then JSON
        for ext in ['.yaml', '.yml', '.json']:
            config_file = self.config_dir / f"{client_id}{ext}"
            if config_file.exists():
                logger.info(f"📄 Loading config: {config_file}")
                return self._load_from_file(config_file)
        
        logger.error(f"❌ Config not found for client: {client_id}")
        return None
    
    def _load_from_file(self, file_path: Path) -> Optional[ClientConfig]:
        """
        Load configuration from file
        
        Args:
            file_path: Path to config file
        
        Returns:
            ClientConfig object
        """
        try:
            # Determine file type
            if file_path.suffix in ['.yaml', '.yml']:
                config_dict = self._load_yaml(file_path)
            elif file_path.suffix == '.json':
                config_dict = self._load_json(file_path)
            else:
                logger.error(f"❌ Unsupported config format: {file_path.suffix}")
                return None
            
            # Parse and validate
            return self._parse_config(config_dict)
            
        except Exception as e:
            logger.error(f"❌ Failed to load config: {str(e)}")
            return None
    
    def _load_yaml(self, file_path: Path) -> Dict[str, Any]:
        """Load YAML file"""
        try:
            import yaml
            with open(file_path, 'r') as f:
                return yaml.safe_load(f)
        except ImportError:
            logger.error("❌ PyYAML not installed. Install with: pip install pyyaml")
            return {}
    
    def _load_json(self, file_path: Path) -> Dict[str, Any]:
        """Load JSON file"""
        import json
        with open(file_path, 'r') as f:
            return json.load(f)
    
    def _parse_config(self, config_dict: Dict[str, Any]) -> ClientConfig:
        """
        Parse configuration dictionary into ClientConfig object
        
        Args:
            config_dict: Configuration dictionary
        
        Returns:
            ClientConfig object
        """
        # Parse data sources
        data_sources = []
        for ds_config in config_dict.get('data_sources', []):
            data_source = DataSourceConfig(
                id=ds_config.get('id'),
                type=ds_config.get('type'),
                enabled=ds_config.get('enabled', True),
                config=ds_config.get('config', {}),
                vectorize_strategy=ds_config.get('config', {}).get('vectorize_strategy', 'pre-vectorize'),
                sync_schedule=ds_config.get('config', {}).get('sync_schedule')
            )
            data_sources.append(data_source)
        
        # Create client config
        client_config = ClientConfig(
            client_id=config_dict.get('client_id'),
            client_name=config_dict.get('client_name'),
            data_sources=data_sources,
            vectorization=config_dict.get('vectorization', {}),
            sync=config_dict.get('sync', {})
        )
        
        logger.info(f"✅ Loaded config for {client_config.client_name}")
        logger.info(f"   Data sources: {len(data_sources)}")
        for ds in data_sources:
            logger.info(f"     - {ds.id} ({ds.type}): {ds.vectorize_strategy}")
        
        return client_config
    
    def create_example_config(self, output_path: str):
        """
        Create an example configuration file
        
        Args:
            output_path: Path to save example config
        """
        example_config = {
            'client_id': 'example_client',
            'client_name': 'Example Company',
            'data_sources': [
                {
                    'id': 'products_db',
                    'type': 'sql',
                    'enabled': True,
                    'config': {
                        'dialect': 'postgresql',
                        'host': 'db.example.com',
                        'port': 5432,
                        'database': 'inventory',
                        'username': 'rag_user',
                        'password': 'your_password',
                        'tables': ['products', 'orders'],
                        'vectorize_strategy': 'pre-vectorize',
                        'sync_schedule': 'daily'
                    }
                },
                {
                    'id': 'product_manuals',
                    'type': 'file',
                    'enabled': True,
                    'config': {
                        'path': '/data/manuals/',
                        'file_types': ['pdf', 'docx'],
                        'recursive': True,
                        'vectorize_strategy': 'pre-vectorize',
                        'sync_schedule': 'weekly'
                    }
                },
                {
                    'id': 'weather_api',
                    'type': 'api',
                    'enabled': True,
                    'config': {
                        'base_url': 'https://api.weather.com/v1',
                        'auth_type': 'api_key',
                        'api_key': 'your_api_key',
                        'endpoints': [
                            {'path': '/current', 'method': 'GET'}
                        ],
                        'vectorize_strategy': 'on-demand'
                    }
                }
            ],
            'vectorization': {
                'embedding_model': 'all-MiniLM-L6-v2',
                'chunk_size': 512,
                'chunk_overlap': 50,
                'batch_size': 100
            },
            'sync': {
                'enabled': True,
                'schedules': {
                    'daily': '0 2 * * *',
                    'weekly': '0 2 * * 0'
                }
            }
        }
        
        # Save as YAML
        try:
            import yaml
            output_file = Path(output_path )
            output_file.parent.mkdir(parents=True, exist_ok=True)
            
            with open(output_file, 'w') as f:
                yaml.dump(example_config, f, default_flow_style=False, sort_keys=False)
            
            logger.info(f"✅ Created example config: {output_file}")
        except ImportError:
            logger.error("❌ PyYAML not installed. Install with: pip install pyyaml")


# Example usage
if __name__ == "__main__":
    print("Configuration Loader - Example Usage")
    print("=" * 50)
    print()
    
    # Create example config
    loader = ConfigLoader()
    
    print("1. Creating example configuration file...")
    loader.create_example_config("configs/clients/example_client.yaml")
    print()
    
    print("2. Loading configuration...")
    config = loader.load_client_config("example_client")
    
    if config:
        print(f"   Client: {config.client_name}")
        print(f"   Data sources: {len(config.data_sources)}")
        print()
        
        print("3. Data source details:")
        for ds in config.data_sources:
            print(f"   {ds}")
            print(f"      Strategy: {ds.vectorize_strategy}")
            if ds.sync_schedule:
                print(f"      Sync: {ds.sync_schedule}")
        print()
        
        print("4. Vectorization settings:")
        print(f"   Model: {config.vectorization.get('embedding_model')}")
        print(f"   Chunk size: {config.vectorization.get('chunk_size')}")
        print(f"   Overlap: {config.vectorization.get('chunk_overlap')}")
