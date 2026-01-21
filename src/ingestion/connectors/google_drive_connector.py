"""
Google Drive Connector

Connector for Google Drive API integration.
Supports automatic file download, incremental sync, and Farsi filenames.
"""

from typing import List, Dict, Any, Optional
from pathlib import Path
import logging
import os
import io
import json
from datetime import datetime

from base_connector import BaseConnector, ConnectionStatus, DataSourceType

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class GoogleDriveConnector(BaseConnector):
    """
    Connector for Google Drive
    
    Features:
    - OAuth2 authentication
    - Automatic file download
    - Incremental sync (only new/changed files)
    - Supports all file types (PDF, Word, text, etc.)
    - Handles Farsi filenames and content
    - Rate limiting
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize Google Drive connector
        
        Args:
            config: Configuration dictionary with:
                - folder_id: Google Drive folder ID
                - credentials_file: Path to Google API credentials JSON
                - token_file: Path to store OAuth token (default: token.json)
                - download_path: Local path to download files
                - file_types: List of file extensions to download
                - recursive: Whether to scan subfolders
        """
        super().__init__(config)
        self.folder_id = config.get('folder_id')
        self.credentials_file = config.get('credentials_file', 'credentials.json')
        self.token_file = config.get('token_file', 'token.json')
        self.download_path = Path(config.get('download_path', './data/gdrive_downloads'))
        self.file_types = config.get('file_types', ['pdf', 'docx', 'txt', 'doc'])
        self.recursive = config.get('recursive', True)
        
        # Create download directory
        self.download_path.mkdir(parents=True, exist_ok=True)
        
        # Google Drive service
        self.service = None
        
        # Import Google libraries
        try:
            from google.oauth2.credentials import Credentials
            from google_auth_oauthlib.flow import InstalledAppFlow
            from google.auth.transport.requests import Request
            from googleapiclient.discovery import build
            from googleapiclient.http import MediaIoBaseDownload
            
            self.Credentials = Credentials
            self.InstalledAppFlow = InstalledAppFlow
            self.Request = Request
            self.build = build
            self.MediaIoBaseDownload = MediaIoBaseDownload
            
        except ImportError:
            logger.error("❌ Google API libraries not installed" )
            logger.error("Install with: pip install google-auth google-auth-oauthlib google-auth-httplib2 google-api-python-client" )
            self.Credentials = None
    
    def _get_source_type(self) -> DataSourceType:
        return DataSourceType.CUSTOM
    
    def connect(self) -> ConnectionStatus:
        """
        Authenticate with Google Drive API
        
        Returns:
            ConnectionStatus
        """
        self._log_connection_attempt("Google Drive authentication")
        
        if not self.Credentials:
            return ConnectionStatus(
                connected=False,
                message="Google API libraries not installed"
            )
        
        if not Path(self.credentials_file).exists():
            return ConnectionStatus(
                connected=False,
                message=f"Credentials file not found: {self.credentials_file}"
            )
        
        try:
            creds = None
            
            # Load existing token
            if Path(self.token_file).exists():
                creds = self.Credentials.from_authorized_user_file(
                    self.token_file,
                    ['https://www.googleapis.com/auth/drive.readonly']
                 )
            
            # Refresh or get new token
            if not creds or not creds.valid:
                if creds and creds.expired and creds.refresh_token:
                    creds.refresh(self.Request())
                else:
                    flow = self.InstalledAppFlow.from_client_secrets_file(
                        self.credentials_file,
                        ['https://www.googleapis.com/auth/drive.readonly']
                     )
                    creds = flow.run_local_server(port=0)
                
                # Save token
                with open(self.token_file, 'w') as token:
                    token.write(creds.to_json())
            
            # Build service
            self.service = self.build('drive', 'v3', credentials=creds)
            
            # Test connection by getting folder info
            folder_info = self.service.files().get(
                fileId=self.folder_id,
                fields='id, name'
            ).execute()
            
            self.connected = True
            self._log_connection_success("Google Drive")
            
            return ConnectionStatus(
                connected=True,
                message=f"Connected to Google Drive folder: {folder_info.get('name')}",
                details={
                    'folder_id': self.folder_id,
                    'folder_name': folder_info.get('name')
                }
            )
            
        except Exception as e:
            self._log_connection_failure("Google Drive", str(e))
            return ConnectionStatus(
                connected=False,
                message=f"Authentication failed: {str(e)}"
            )
    
    def disconnect(self) -> bool:
        """Close connection"""
        self.service = None
        self.connected = False
        return True
    
    def test_connection(self) -> ConnectionStatus:
        """Test Google Drive connection"""
        return self.connect()
    
    def extract(self, config: Dict[str, Any] = None) -> List[Dict[str, Any]]:
        """
        Extract files from Google Drive
        
        Args:
            config: Optional extraction configuration
        
        Returns:
            List of data items (one per file)
        """
        if not self.connected:
            logger.warning("⚠️  Not connected. Attempting to connect...")
            status = self.connect()
            if not status.connected:
                logger.error("❌ Cannot extract: connection failed")
                return []
        
        logger.info(f"📥 Listing files in Google Drive folder...")
        
        # Get list of files
        files = self._list_files(self.folder_id)
        
        if not files:
            logger.warning(f"⚠️  No files found in folder")
            return []
        
        logger.info(f"📂 Found {len(files)} files")
        
        # Download and extract data
        data = []
        for file_info in files:
            try:
                file_data = self._download_and_extract(file_info)
                if file_data:
                    data.append(file_data)
            except Exception as e:
                logger.error(f"❌ Failed to process {file_info['name']}: {str(e)}")
        
        logger.info(f"✅ Extracted data from {len(data)} files")
        return data
    
    def _list_files(self, folder_id: str) -> List[Dict[str, Any]]:
        """
        List files in a Google Drive folder
        
        Args:
            folder_id: Google Drive folder ID
        
        Returns:
            List of file metadata
        """
        files = []
        page_token = None
        
        while True:
            try:
                # Query files in folder
                query = f"'{folder_id}' in parents and trashed=false"
                
                response = self.service.files().list(
                    q=query,
                    spaces='drive',
                    fields='nextPageToken, files(id, name, mimeType, modifiedTime, size)',
                    pageToken=page_token
                ).execute()
                
                for file in response.get('files', []):
                    # Check if it's a folder
                    if file['mimeType'] == 'application/vnd.google-apps.folder':
                        if self.recursive:
                            # Recursively list files in subfolder
                            subfolder_files = self._list_files(file['id'])
                            files.extend(subfolder_files)
                    else:
                        # Check file extension
                        file_ext = Path(file['name']).suffix.lstrip('.').lower()
                        if file_ext in self.file_types:
                            files.append(file)
                
                page_token = response.get('nextPageToken')
                if not page_token:
                    break
                    
            except Exception as e:
                logger.error(f"❌ Failed to list files: {str(e)}")
                break
        
        return files
    
    def _download_and_extract(self, file_info: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """
        Download file and extract content
        
        Args:
            file_info: File metadata from Google Drive
        
        Returns:
            Dictionary with file data
        """
        file_id = file_info['id']
        file_name = file_info['name']
        
        # Check if already downloaded and up-to-date
        local_path = self.download_path / file_name
        
        if local_path.exists():
            # Check if file was modified
            local_mtime = datetime.fromtimestamp(local_path.stat().st_mtime)
            gdrive_mtime = datetime.fromisoformat(file_info['modifiedTime'].replace('Z', '+00:00'))
            
            if local_mtime >= gdrive_mtime.replace(tzinfo=None):
                logger.info(f"⏭️  Skipping {file_name} (already up-to-date)")
                return self._extract_from_local_file(local_path, file_info)
        
        # Download file
        logger.info(f"⬇️  Downloading {file_name}...")
        
        try:
            request = self.service.files().get_media(fileId=file_id)
            
            with io.FileIO(local_path, 'wb') as fh:
                downloader = self.MediaIoBaseDownload(fh, request)
                done = False
                while not done:
                    status, done = downloader.next_chunk()
                    if status:
                        progress = int(status.progress() * 100)
                        logger.info(f"   Progress: {progress}%")
            
            logger.info(f"✅ Downloaded {file_name}")
            
            # Extract content
            return self._extract_from_local_file(local_path, file_info)
            
        except Exception as e:
            logger.error(f"❌ Download failed: {str(e)}")
            return None
    
    def _extract_from_local_file(self, file_path: Path, file_info: Dict[str, Any]) -> Dict[str, Any]:
        """
        Extract content from downloaded file
        
        Args:
            file_path: Local file path
            file_info: File metadata
        
        Returns:
            Dictionary with file data
        """
        file_ext = file_path.suffix.lstrip('.').lower()
        
        # Extract text based on file type
        content = ""
        
        if file_ext == 'txt':
            content = self._extract_text(file_path)
        elif file_ext == 'pdf':
            content = self._extract_pdf(file_path)
        elif file_ext in ['docx', 'doc']:
            content = self._extract_docx(file_path)
        else:
            content = self._extract_text(file_path)
        
        return {
            'id': file_info['id'],
            'title': file_path.stem,
            'content': content,
            'file_path': str(file_path),
            'file_name': file_path.name,
            'file_type': file_ext,
            'file_size': file_info.get('size', 0),
            'modified_time': file_info.get('modifiedTime'),
            'source': 'google_drive'
        }
    
    def _extract_text(self, file_path: Path) -> str:
        """Extract text from plain text file"""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                return f.read()
        except UnicodeDecodeError:
            # Try with different encoding
            with open(file_path, 'r', encoding='latin-1') as f:
                return f.read()
    
    def _extract_pdf(self, file_path: Path) -> str:
        """Extract text from PDF file"""
        try:
            import PyPDF2
            
            text = []
            with open(file_path, 'rb') as f:
                pdf_reader = PyPDF2.PdfReader(f)
                for page in pdf_reader.pages:
                    text.append(page.extract_text())
            
            return '\n'.join(text)
        except ImportError:
            logger.warning("⚠️  PyPDF2 not installed")
            return ""
        except Exception as e:
            logger.error(f"❌ PDF extraction failed: {str(e)}")
            return ""
    
    def _extract_docx(self, file_path: Path) -> str:
        """Extract text from Word document"""
        try:
            import docx
            
            doc = docx.Document(file_path)
            text = []
            
            for paragraph in doc.paragraphs:
                text.append(paragraph.text)
            
            return '\n'.join(text)
        except ImportError:
            logger.warning("⚠️  python-docx not installed")
            return ""
        except Exception as e:
            logger.error(f"❌ DOCX extraction failed: {str(e)}")
            return ""


# Example usage
if __name__ == "__main__":
    print("Google Drive Connector - Example Usage")
    print("=" * 50)
    print()
    
    print("To use this connector:")
    print("1. Set up Google Drive API credentials")
    print("2. Get your folder ID from Google Drive URL")
    print("3. Configure the connector")
    print()
    print("See GOOGLE_DRIVE_SETUP.md for detailed instructions")
