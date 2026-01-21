"""
File Connector

Connector for file-based data sources (PDF, Word, text, CSV, etc.)
Supports automatic format detection, text extraction, and directory scanning.
"""

from typing import List, Dict, Any, Optional
from pathlib import Path
import logging
import os

from .base_connector import BaseConnector


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FileConnector(BaseConnector):
    """
    Connector for file-based data sources
    
    Supports:
    - PDF files
    - Word documents (docx)
    - Text files (txt, md)
    - CSV files
    - JSON files
    - Directory scanning
    - Recursive file discovery
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize file connector
        
        Args:
            config: Configuration dictionary with:
                - path: File or directory path
                - file_types: List of file extensions to process (e.g., ['pdf', 'docx'])
                - recursive: Whether to scan subdirectories
                - encoding: Text file encoding (default: utf-8)
        """
        super().__init__(config)
        self.path = Path(config.get('path', '.'))
        self.file_types = config.get('file_types', ['txt', 'pdf', 'docx', 'md'])
        self.recursive = config.get('recursive', False)
        self.encoding = config.get('encoding', 'utf-8')
    
    def _get_source_type(self):
        return "FILE"
    
    def connect(self):
        """
        Validate file path exists
        
        Returns:
            Connection status dict
        """
        logger.info("Validating file path...")
        
        if not self.path.exists():
            logger.error(f"Path does not exist: {self.path}")
            return {
                'connected': False,
                'message': f"Path does not exist: {self.path}"
            }
        
        self.connected = True
        logger.info(f"✅ Path validated: {self.path}")
        
        return {
            'connected': True,
            'message': f"Path validated: {self.path}",
            'details': {
                'path': str(self.path),
                'is_file': self.path.is_file(),
                'is_dir': self.path.is_dir()
            }
        }
    
    def disconnect(self) -> bool:
        """
        No-op for file connector (no persistent connection)
        
        Returns:
            True
        """
        self.connected = False
        return True
    
    def test_connection(self):
        """
        Test if path is accessible
        
        Returns:
            Connection status dict
        """
        return self.connect()
    
    def extract(self, config: Dict[str, Any] = None) -> List[Dict[str, Any]]:
        """
        Extract data from files
        
        Args:
            config: Optional extraction configuration
        
        Returns:
            List of documents with text and metadata
        """
        if not self.connected:
            logger.warning("⚠️  Not connected. Attempting to connect...")
            status = self.connect()
            if not status['connected']:
                logger.error("❌ Cannot extract data: path validation failed")
                return []
        
        # Get list of files to process
        files = self._discover_files()
        
        if not files:
            logger.warning(f"⚠️  No files found in {self.path}")
            return []
        
        logger.info(f"📥 Processing {len(files)} files...")
        
        # Extract data from each file
        data = []
        for file_path in files:
            try:
                file_data = self._extract_from_file(file_path)
                if file_data:
                    data.append(file_data)
            except Exception as e:
                logger.error(f"❌ Failed to process {file_path.name}: {str(e)}")
        
        logger.info(f"✅ Extracted data from {len(data)} files")
        return data
    
    def _discover_files(self) -> List[Path]:
        """
        Discover files to process
        
        Returns:
            List of file paths
        """
        files = []
        
        # Single file
        if self.path.is_file():
            if self._should_process_file(self.path):
                files.append(self.path)
        
        # Directory
        elif self.path.is_dir():
            if self.recursive:
                # Recursive search
                for ext in self.file_types:
                    pattern = f"**/*.{ext}"
                    files.extend(self.path.glob(pattern))
            else:
                # Non-recursive search
                for ext in self.file_types:
                    pattern = f"*.{ext}"
                    files.extend(self.path.glob(pattern))
        
        logger.info(f"📂 Discovered {len(files)} files")
        return sorted(files)
    
    def _should_process_file(self, file_path: Path) -> bool:
        """
        Check if file should be processed
        
        Args:
            file_path: Path to file
        
        Returns:
            True if file should be processed
        """
        ext = file_path.suffix.lstrip('.')
        return ext in self.file_types
    
    def _extract_from_file(self, file_path: Path) -> Optional[Dict[str, Any]]:
        """
        Extract data from a single file
        
        Args:
            file_path: Path to file
        
        Returns:
            Dictionary with file data
        """
        ext = file_path.suffix.lstrip('.').lower()
        
        # Dispatch to appropriate extractor
        extractors = {
            'txt': self._extract_text,
            'md': self._extract_text,
            'pdf': self._extract_pdf,
            'docx': self._extract_docx,
            'csv': self._extract_csv,
            'json': self._extract_json
        }
        
        extractor = extractors.get(ext, self._extract_text)
        
        try:
            content = extractor(file_path)
            
            if not content:
                return None
            
            return {
                'text': content,
                'metadata': {
                    'source': str(file_path),
                    'file_name': file_path.name,
                    'file_type': ext,
                    'file_size': file_path.stat().st_size
                }
            }
        except Exception as e:
            logger.error(f"❌ Failed to extract from {file_path.name}: {str(e)}")
            return None
    
    def _extract_text(self, file_path: Path) -> str:
        """
        Extract text from plain text file
        
        Args:
            file_path: Path to text file
        
        Returns:
            File content as string
        """
        try:
            with open(file_path, 'r', encoding=self.encoding) as f:
                return f.read()
        except UnicodeDecodeError:
            # Try with different encoding
            with open(file_path, 'r', encoding='latin-1') as f:
                return f.read()
    
    def _extract_pdf(self, file_path: Path) -> str:
        """
        Extract text from PDF file
        
        Args:
            file_path: Path to PDF file
        
        Returns:
            Extracted text
        """
        try:
            import PyPDF2
            
            text = []
            with open(file_path, 'rb') as f:
                pdf_reader = PyPDF2.PdfReader(f)
                for page in pdf_reader.pages:
                    text.append(page.extract_text())
            
            return '\n'.join(text)
        except ImportError:
            logger.warning("⚠️  PyPDF2 not installed. Install with: pip install PyPDF2")
            return ""
        except Exception as e:
            logger.error(f"❌ PDF extraction failed: {str(e)}")
            return ""
    
    def _extract_docx(self, file_path: Path) -> str:
        """
        Extract text from Word document
        
        Args:
            file_path: Path to Word file
        
        Returns:
            Extracted text
        """
        try:
            import docx
            
            doc = docx.Document(file_path)
            text = []
            
            # Extract paragraphs
            for paragraph in doc.paragraphs:
                text.append(paragraph.text)
            
            # Extract tables
            for table in doc.tables:
                for row in table.rows:
                    row_text = ' | '.join(cell.text for cell in row.cells)
                    text.append(row_text)
            
            return '\n'.join(text)
        except ImportError:
            logger.warning("⚠️  python-docx not installed. Install with: pip install python-docx")
            return ""
        except Exception as e:
            logger.error(f"❌ DOCX extraction failed: {str(e)}")
            return ""
    
    def _extract_csv(self, file_path: Path) -> str:
        """
        Extract text from CSV file
        
        Args:
            file_path: Path to CSV file
        
        Returns:
            CSV content as formatted text
        """
        try:
            import csv
            
            text = []
            with open(file_path, 'r', encoding=self.encoding) as f:
                reader = csv.DictReader(f)
                
                # Add header
                if reader.fieldnames:
                    text.append(' | '.join(reader.fieldnames))
                
                # Add rows
                for row in reader:
                    text.append(' | '.join(str(v) for v in row.values()))
            
            return '\n'.join(text)
        except Exception as e:
            logger.error(f"❌ CSV extraction failed: {str(e)}")
            return ""
    
    def _extract_json(self, file_path: Path) -> str:
        """
        Extract text from JSON file
        
        Args:
            file_path: Path to JSON file
        
        Returns:
            JSON content as formatted text
        """
        try:
            import json
            
            with open(file_path, 'r', encoding=self.encoding) as f:
                data = json.load(f)
            
            # Convert JSON to readable text
            return json.dumps(data, indent=2)
        except Exception as e:
            logger.error(f"❌ JSON extraction failed: {str(e)}")
            return ""
