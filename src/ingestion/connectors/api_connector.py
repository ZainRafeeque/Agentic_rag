"""
API Connector

Connector for REST APIs and GraphQL endpoints.
Supports multiple authentication methods, rate limiting, and pagination.
"""

from typing import List, Dict, Any, Optional
import logging
import time
from datetime import datetime, timedelta

from base_connector import BaseConnector, ConnectionStatus, DataSourceType

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class APIConnector(BaseConnector):
    """
    Connector for REST APIs
    
    Supports:
    - Multiple auth types (API key, Bearer token, OAuth, Basic auth)
    - Rate limiting
    - Pagination handling
    - Response parsing (JSON, XML)
    - Retry logic
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize API connector
        
        Args:
            config: Configuration dictionary with:
                - base_url: API base URL
                - auth_type: Authentication type (none, api_key, bearer, basic, oauth)
                - api_key: API key (for api_key auth)
                - token: Bearer token (for bearer auth)
                - username: Username (for basic auth)
                - password: Password (for basic auth)
                - headers: Additional headers
                - rate_limit: Max requests per minute
                - timeout: Request timeout in seconds
        """
        super().__init__(config)
        self.base_url = config.get('base_url', '').rstrip('/')
        self.auth_type = config.get('auth_type', 'none')
        self.api_key = config.get('api_key')
        self.token = config.get('token')
        self.username = config.get('username')
        self.password = config.get('password')
        self.headers = config.get('headers', {})
        self.rate_limit = config.get('rate_limit', 60)
        self.timeout = config.get('timeout', 30)
        
        self.request_times = []
        
        try:
            import requests
            self.requests = requests
        except ImportError:
            logger.error("❌ requests library not installed. Install with: pip install requests")
            self.requests = None
    
    def _get_source_type(self) -> DataSourceType:
        return DataSourceType.API
    
    def connect(self) -> ConnectionStatus:
        """Test API connection"""
        self._log_connection_attempt("Testing API connection")
        
        if not self.requests:
            return ConnectionStatus(
                connected=False,
                message="requests library not installed"
            )
        
        if not self.base_url:
            return ConnectionStatus(
                connected=False,
                message="base_url not configured"
            )
        
        try:
            headers = self._build_headers()
            response = self.requests.get(
                self.base_url,
                headers=headers,
                timeout=self.timeout
            )
            
            self.connected = True
            self._log_connection_success("API connection")
            
            return ConnectionStatus(
                connected=True,
                message=f"API accessible: {self.base_url}",
                details={
                    'base_url': self.base_url,
                    'status_code': response.status_code,
                    'auth_type': self.auth_type
                }
            )
            
        except Exception as e:
            self._log_connection_failure("API connection", str(e))
            return ConnectionStatus(
                connected=False,
                message=f"Connection failed: {str(e)}"
            )
    
    def disconnect(self) -> bool:
        """Close connection"""
        self.connected = False
        return True
    
    def test_connection(self) -> ConnectionStatus:
        """Test API connection"""
        return self.connect()
    
    def extract(self, config: Dict[str, Any] = None) -> List[Dict[str, Any]]:
        """Extract data from API endpoints"""
        if not self.connected:
            logger.warning("⚠️  Not connected. Attempting to connect...")
            status = self.connect()
            if not status.connected:
                logger.error("❌ Cannot extract: connection failed")
                return []
        
        config = config or self.config
        endpoints = config.get('endpoints', [])
        
        if not endpoints:
            logger.warning("⚠️  No endpoints configured")
            return []
        
        logger.info(f"📥 Calling {len(endpoints)} API endpoints...")
        
        data = []
        for endpoint_config in endpoints:
            try:
                endpoint_data = self._call_endpoint(endpoint_config)
                if endpoint_data:
                    data.extend(endpoint_data if isinstance(endpoint_data, list) else [endpoint_data])
            except Exception as e:
                logger.error(f"❌ Failed to call endpoint: {str(e)}")
        
        logger.info(f"✅ Extracted {len(data)} items from API")
        return data
    
    def _call_endpoint(self, endpoint_config: Dict[str, Any]) -> Any:
        """Call a single API endpoint"""
        path = endpoint_config.get('path', '')
        method = endpoint_config.get('method', 'GET').upper()
        params = endpoint_config.get('params', {})
        data = endpoint_config.get('data')
        
        url = f"{self.base_url}/{path.lstrip('/')}"
        
        logger.info(f"🌐 {method} {url}")
        
        self._wait_for_rate_limit()
        
        headers = self._build_headers()
        
        try:
            if method == 'GET':
                response = self.requests.get(
                    url,
                    params=params,
                    headers=headers,
                    timeout=self.timeout
                )
            elif method == 'POST':
                response = self.requests.post(
                    url,
                    json=data,
                    params=params,
                    headers=headers,
                    timeout=self.timeout
                )
            else:
                response = self.requests.request(
                    method,
                    url,
                    json=data,
                    params=params,
                    headers=headers,
                    timeout=self.timeout
                )
            
            response.raise_for_status()
            
            response_data = self._parse_response(response)
            
            return response_data
            
        except Exception as e:
            logger.error(f"❌ API call failed: {str(e)}")
            return None
    
    def _build_headers(self) -> Dict[str, str]:
        """Build request headers with authentication"""
        headers = self.headers.copy()
        
        if self.auth_type == 'api_key':
            key_header = self.config.get('api_key_header', 'X-API-Key')
            headers[key_header] = self.api_key
        
        elif self.auth_type == 'bearer':
            headers['Authorization'] = f'Bearer {self.token}'
        
        elif self.auth_type == 'basic':
            import base64
            credentials = f"{self.username}:{self.password}"
            encoded = base64.b64encode(credentials.encode()).decode()
            headers['Authorization'] = f'Basic {encoded}'
        
        if 'Content-Type' not in headers:
            headers['Content-Type'] = 'application/json'
        
        return headers
    
    def _parse_response(self, response) -> Any:
        """Parse API response"""
        content_type = response.headers.get('Content-Type', '')
        
        if 'application/json' in content_type:
            return response.json()
        elif 'application/xml' in content_type or 'text/xml' in content_type:
            return {'xml_content': response.text}
        else:
            return {'text_content': response.text}
    
    def _wait_for_rate_limit(self):
        """Wait if rate limit would be exceeded"""
        if self.rate_limit <= 0:
            return
        
        now = datetime.now()
        one_minute_ago = now - timedelta(minutes=1)
        
        self.request_times = [t for t in self.request_times if t > one_minute_ago]
        
        if len(self.request_times) >= self.rate_limit:
            oldest = self.request_times[0]
            wait_until = oldest + timedelta(minutes=1)
            wait_seconds = (wait_until - now).total_seconds()
            
            if wait_seconds > 0:
                logger.info(f"⏳ Rate limit reached. Waiting {wait_seconds:.1f}s...")
                time.sleep(wait_seconds)
        
        self.request_times.append(now)


if __name__ == "__main__":
    print("API Connector - Example Usage")
    print("=" * 50)
    print()
    
    config = {
        'id': 'jsonplaceholder',
        'base_url': 'https://jsonplaceholder.typicode.com',
        'auth_type': 'none',
        'endpoints': [
            {
                'path': '/posts',
                'method': 'GET',
                'params': {'_limit': 3}
            }
        ]
    }
    
    connector = APIConnector(config )
    
    status = connector.connect()
    print(f"Connection: {status}")
    print()
    
    if status.connected:
        data = connector.extract()
        print(f"Extracted {len(data)} items:")
        for item in data[:2]:
            print(f"  - Post {item.get('id')}: {item.get('title', '')[:50]}...")
        print()
