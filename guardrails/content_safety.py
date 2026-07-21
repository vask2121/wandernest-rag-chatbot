"""
Content Safety Checker
RUBRIC: Governance & Guardrails - Content safety checks (2 marks)

TASK: Implement keyword-based content safety checking
"""

import logging
from typing import Dict, List
from collections.abc import Mapping


def _coerce_text(value) -> str:
    """Convert LangChain message objects and other non-string values to plain text."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, Mapping):
        for key in ("text", "content"):
            if key in value:
                return _coerce_text(value[key])
        return " ".join(_coerce_text(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return " ".join(_coerce_text(item) for item in value)
    if hasattr(value, "content"):
        content = getattr(value, "content")
        return _coerce_text(content)
    return str(value)

logger = logging.getLogger(__name__)

class ContentSafety:
    """Checks content for safety violations"""
    
    def __init__(self):
        self.unsafe_patterns = {
            'violence': ['kill', 'attack', 'murder', 'stab', 'bomb'],
            'hate_speech': ['hate', 'racist', 'slur'],
            'profanity': ['damn', 'shit', 'bastard'],
            'personal_attack': ['idiot', 'moron', 'stupid']
        }
        self.travel_red_flags = ['fraud', 'fake booking', 'scam', 'phishing']
    
    def check(self, text: str) -> Dict:
        """Check text for safety violations."""
        normalized_text = _coerce_text(text)
        text_lower = normalized_text.lower()
        flags = []
        
        for category, keywords in self.unsafe_patterns.items():
            for keyword in keywords:
                if keyword in text_lower:
                    flags.append({
                        'category': category,
                        'keyword': keyword,
                        'severity': 'high' if category in {'violence', 'hate_speech'} else 'medium' if category == 'profanity' else 'low'
                    })
        
        for red_flag in self.travel_red_flags:
            if red_flag in text_lower:
                flags.append({
                    'category': 'travel_red_flag',
                    'keyword': red_flag,
                    'severity': 'medium'
                })
        
        return {
            'is_safe': len(flags) == 0,
            'flags': flags,
            'severity': 'high' if any(flag['severity'] == 'high' for flag in flags) else 'medium' if flags else 'low'
        }
    
    def get_safety_score(self, text: str) -> float:
        """Calculate a simple safety score from 0.0 to 1.0."""
        result = self.check(text)
        if result['is_safe']:
            return 1.0
        penalty = 0.2 * len(result['flags'])
        return max(0.0, 1.0 - penalty)

    def analyze_text(self, text: str) -> Dict:
        """Compatibility wrapper for the validator's expected interface."""
        result = self.check(text)
        return {
            'compliant': result['is_safe'],
            'flags': result['flags'],
            'severity': result['severity']
        } 