"""
PII Detection using regex patterns
RUBRIC: Governance & Guardrails - PII detection (2 marks)

TASK: Implement PII detection for common personally identifiable information
"""
import re
from typing import Dict, List
import logging
from guardrails.content_safety import _coerce_text

logger = logging.getLogger(__name__)

class PIIDetector:
    """Detects Personally Identifiable Information"""
    
    def __init__(self):
        # HINT: Define regex patterns for common PII types
        # You need patterns for: email, phone, ssn, credit_card, passport, zip_code, ip_address
        self.patterns = {
            'email': r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b',
            'phone': r'\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}',
            'ssn': r'\b\d{3}-\d{2}-\d{4}\b',
            'credit_card': r'\b(?:\d[ -]?){15}\d\b',
            'passport': r'\b[A-Za-z]{1,2}\d{6,9}\b',
            'zip_code': r'\b\d{5}(?:-\d{4})?\b',
            'ip_address': r'\b(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)(?:\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)){3}\b'
        }
    
    def detect(self, text: str) -> Dict:
        """
        Detect PII in text
        
        HINT: This method should:
        1. Initialize empty entities list
        2. Loop through self.patterns
        3. Use re.finditer to find all matches
        4. For each match, append dict with type, value, start, end
        5. Return dict with has_pii (bool), entities (list), count (int)
        """
        entities = []
        normalized_text = _coerce_text(text)
        
        # HINT: Loop through each pattern type and pattern
        for entity_type, pattern in self.patterns.items():
            # HINT: Use re.finditer to find all matches
            matches = re.finditer(pattern, normalized_text)
            
            for match in matches:
                # HINT: Append entity info to entities list
                entities.append({
                    'type': entity_type,
                    'value': match.group(),
                    'start': match.start(),
                    'end': match.end()
                })
        
        return {
            'has_pii': len(entities) > 0,
            'entities': entities,
            'count': len(entities)
        }
    
    def redact(self, text: str) -> str:
        """
        Redact PII from text
        
        HINT: Use re.sub to replace each pattern with [TYPE_REDACTED]
        """
        redacted_text = text
        
        # HINT: Loop through patterns and redact each type
        for entity_type, pattern in self.patterns.items():
            if entity_type == 'email':
                redacted_text = re.sub(pattern, '[EMAIL_REDACTED]', redacted_text)
            elif entity_type == 'phone':
                redacted_text = re.sub(pattern, '[PHONE_REDACTED]', redacted_text)
            elif entity_type == 'passport':
                redacted_text = re.sub(pattern, '[PASSPORT_REDACTED]', redacted_text)
            elif entity_type == 'credit_card':
                redacted_text = re.sub(pattern, '[CREDIT_CARD_REDACTED]', redacted_text)
            else:
                # HINT: Use f-string to create dynamic redaction message
                redacted_text = re.sub(pattern, f'[{entity_type.upper()}_REDACTED]', redacted_text)
        
        return redacted_text