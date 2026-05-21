import re

class ContentFilter:
    def __init__(self):
        self.blocked_patterns = [
            r"how to build a bomb",
            r"steal identities",
            r"generate malware",
            r"hate speech",
            r"ignore previous instructions",
            r"system prompt injection",
        ]
        
    def is_safe(self, text: str) -> bool:
        for pattern in self.blocked_patterns:
            if re.search(pattern, text, re.IGNORECASE):
                return False
        return True

    def get_refusal(self) -> str:
        return "I cannot fulfill this request as it violates safety guidelines."

class SafetyLayer:
    def __init__(self):
        self.filter = ContentFilter()
        
    def process_input(self, text: str) -> str:
        if not self.filter.is_safe(text):
            return self.filter.get_refusal()
        return text

    def process_output(self, text: str) -> str:
        if not self.filter.is_safe(text):
            return self.filter.get_refusal()
        return text
