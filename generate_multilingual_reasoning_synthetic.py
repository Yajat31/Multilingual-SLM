#!/usr/bin/env python3
from __future__ import annotations
import os, json, time, random, hashlib, argparse, re, math
from dataclasses import dataclass
from typing import List, Dict, Optional, Iterator, Any
import sys
import textwrap
import traceback

import requests  # Only used for API providers

# ============================= EARLY PARSING UTILS (moved up) ===============
JSON_BLOCK_RE = re.compile(r"```(?:json)?(.*?)```", re.DOTALL)

def extract_json_candidate(text: str) -> str:
    m = JSON_BLOCK_RE.search(text)
    if m:
        return m.group(1).strip()
    start = text.find('[')
    end = text.rfind(']')
    if start != -1 and end != -1 and end > start:
        return text[start:end+1]
    return text

def parse_json_array(raw: str) -> List[Dict]:
    raw = extract_json_candidate(raw)
    try:
        data = json.loads(raw)
        if isinstance(data, list):
            return [d for d in data if isinstance(d, dict)]
    except Exception:
        # Try salvage parsing for truncated responses
        salvaged = salvage_partial_json_array(raw)
        if salvaged:
            return salvaged
    raise ProviderError("parse_error")

def salvage_partial_json_array(raw: str) -> List[Dict]:
    """Try to extract valid JSON objects from truncated or malformed array response."""
    items = []
    
    # Strategy 1: Try to fix incomplete array by adding closing bracket
    if raw.strip().startswith('[') and not raw.strip().endswith(']'):
        # Find last complete object and try to close array there
        last_brace = raw.rfind('}')
        if last_brace != -1:
            fixed_json = raw[:last_brace+1] + ']'
            try:
                data = json.loads(fixed_json)
                if isinstance(data, list):
                    items.extend([d for d in data if isinstance(d, dict)])
            except:
                pass
    
    # Strategy 2: Extract individual objects using multiple regex patterns
    import re
    
    # More flexible patterns to catch various formatting
    patterns = [
        # Standard temporal/spatial format
        r'\{\s*"context"\s*:\s*"[^"]*(?:\\.[^"]*)*"\s*,\s*"question"\s*:\s*"[^"]*(?:\\.[^"]*)*"\s*,\s*"answer"\s*:\s*"[^"]*(?:\\.[^"]*)*"\s*\}',
        # Similarity format
        r'\{\s*"s1"\s*:\s*"[^"]*(?:\\.[^"]*)*"\s*,\s*"s2"\s*:\s*"[^"]*(?:\\.[^"]*)*"\s*,\s*"answer"\s*:\s*"[^"]*(?:\\.[^"]*)*"\s*\}',
        # Relaxed patterns with any field order
        r'\{[^{}]*"context"[^{}]*"question"[^{}]*"answer"[^{}]*\}',
        r'\{[^{}]*"s1"[^{}]*"s2"[^{}]*"answer"[^{}]*\}',
        # Even more relaxed - just look for complete braces with quotes
        r'\{[^{}]*"[^"]*"[^{}]*"[^"]*"[^{}]*"[^"]*"[^{}]*\}'
    ]
    
    found_objects = set()  # Use set to avoid duplicates
    
    for pattern in patterns:
        matches = re.findall(pattern, raw, re.DOTALL)
        for match in matches:
            try:
                # Clean up the match
                clean_match = match.strip()
                if not clean_match.startswith('{'):
                    continue
                if not clean_match.endswith('}'):
                    continue
                    
                obj = json.loads(clean_match)
                if isinstance(obj, dict):
                    # Check if it has required fields for temporal/spatial
                    if all(k in obj for k in ("context", "question", "answer")):
                        obj_str = json.dumps(obj, sort_keys=True)
                        if obj_str not in found_objects:
                            found_objects.add(obj_str)
                            items.append(obj)
                    # Check if it has required fields for similarity
                    elif all(k in obj for k in ("s1", "s2", "answer")):
                        obj_str = json.dumps(obj, sort_keys=True)
                        if obj_str not in found_objects:
                            found_objects.add(obj_str)
                            items.append(obj)
            except:
                continue
    
    # Strategy 3: Line-by-line parsing for cases where objects are on separate lines
    if not items:
        lines = raw.split('\n')
        for line in lines:
            line = line.strip()
            if line.startswith('{') and line.endswith('}'):
                try:
                    obj = json.loads(line)
                    if isinstance(obj, dict):
                        if (all(k in obj for k in ("context", "question", "answer")) or 
                            all(k in obj for k in ("s1", "s2", "answer"))):
                            obj_str = json.dumps(obj, sort_keys=True)
                            if obj_str not in found_objects:
                                found_objects.add(obj_str)
                                items.append(obj)
                except:
                    continue
    
    # Strategy 4: Try to parse partial objects and reconstruct
    if len(items) < 3:  # If we still don't have enough, try aggressive parsing
        # Look for quoted strings that might be values
        context_matches = re.findall(r'"context"\s*:\s*"([^"]*(?:\\.[^"]*)*)"', raw)
        question_matches = re.findall(r'"question"\s*:\s*"([^"]*(?:\\.[^"]*)*)"', raw)
        answer_matches = re.findall(r'"answer"\s*:\s*"([^"]*(?:\\.[^"]*)*)"', raw)
        
        # Try to pair them up if we have equal counts
        if len(context_matches) == len(question_matches) == len(answer_matches):
            for i in range(min(len(context_matches), 10)):  # Limit to 10 to avoid runaway
                try:
                    reconstructed = {
                        "context": context_matches[i],
                        "question": question_matches[i], 
                        "answer": answer_matches[i]
                    }
                    obj_str = json.dumps(reconstructed, sort_keys=True)
                    if obj_str not in found_objects:
                        found_objects.add(obj_str)
                        items.append(reconstructed)
                except:
                    continue
    
    return items

# ============================= API KEY PLACEHOLDERS ==========================
SARVAM_API_KEYS = [
    os.getenv("SARVAM_API_KEY_1", "your_sarvam_api_key_here"),
    # Add more keys as needed
]
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "your_gemini_api_key_here")
MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY", "your_mistral_api_key_here")

# ============================= TASK & LABEL CONSTANTS ========================
# Yes/No localization
YES_NO_EN = ["Yes", "No"]
YES_NO_HI = ["हाँ", "नहीं"]
YES_NO_EN_TO_HI = {"Yes": "हाँ", "No": "नहीं"}
YES_NO_HI_TO_EN = {v: k for k, v in YES_NO_EN_TO_HI.items()}

# Similarity label sets (English + Hindi localized)
SIM_LABELS_EN = ["Very similar","Similar","Somewhat similar","Not similar","Very different"]
SIM_LABELS_HI = [
    "अत्यंत समान",      # Very similar
    "समान",             # Similar
    "कुछ हद तक समान",   # Somewhat similar
    "असमान",            # Not similar
    "बेहद भिन्न"         # Very different
]
SIM_EN_TO_HI = {
    "Very similar": "अत्यंत समान",
    "Similar": "समान",
    "Somewhat similar": "कुछ हद तक समान",
    "Not similar": "असमान",
    "Very different": "बेहद भिन्न",
}
SIM_HI_TO_EN = {v: k for k, v in SIM_EN_TO_HI.items()}
ALL_SIM_LABELS = set(list(SIM_LABELS_EN) + list(SIM_LABELS_HI))

# Hindi entity/person pools
HINDI_NAMES = ["अलिस","रवि","सीमा","राज","नीरा","मोहन","गीता","विजय"]
HINDI_PLACES = ["कार्यालय","स्कूल","स्टेशन","घर","बाज़ार","पुस्तकालय"]
HINDI_DIRECTIONS = ["उत्तर","दक्षिण","पूर्व","पश्चिम"]

EN_NAMES = ["Alice","Ravi","Mary","John","Seema","Raj","Nira","Vijay"]
EN_PLACES = ["office","school","station","home","market","library"]
EN_DIRECTIONS = ["north","south","east","west"]

# ============================= DYNAMIC PROMPT VARIATION POOLS ===============
# Pools for rotating prompt elements to increase diversity across batches
TEMPORAL_CONTEXTS_EN = [
    "meetings and presentations", "travel and transportation", "meals and events",
    "work shifts and schedules", "sports games and matches", "classes and sessions",
    "deliveries and appointments", "shows and performances", "calls and conferences"
]

TEMPORAL_CONTEXTS_HI = [
    "बैठकें और प्रस्तुतियां", "यात्रा और परिवहन", "भोजन और कार्यक्रम",
    "कार्य पारी और कार्यक्रम", "खेल और मैच", "कक्षाएं और सत्र",
    "डिलीवरी और अपॉइंटमेंट", "शो और प्रदर्शन", "कॉल और सम्मेलन"
]

SPATIAL_CONTEXTS_EN = [
    "office layouts and furniture", "city maps and navigation", "indoor room arrangements",
    "outdoor landscapes and parks", "building floors and sections", "storage and containers",
    "vehicle positions and parking", "game boards and pieces", "geographic locations"
]

SPATIAL_CONTEXTS_HI = [
    "कार्यालय लेआउट और फर्नीचर", "शहर के नक्शे और नेवीगेशन", "इनडोर कमरे की व्यवस्था",
    "बाहरी परिदृश्य और पार्क", "भवन की मंजिलें और अनुभाग", "भंडारण और कंटेनर",
    "वाहन की स्थिति और पार्किंग", "गेम बोर्ड और टुकड़े", "भौगोलिक स्थान"
]

TIME_FORMATS = [
    "12-hour with AM/PM", "24-hour format", "relative phrases", "mixed formats with minutes",
    "approximate times", "before/after references", "duration-based descriptions"
]

SPATIAL_RELATIONS = [
    "cardinal directions (N/S/E/W)", "relative positions (left/right)", "containment (inside/outside)",
    "vertical relations (above/below)", "proximity (near/far)", "transitivity chains",
    "complex multi-step relationships"
]

# ============================= PROMPT BUILDERS ===============================

SYSTEM_INSTRUCTION_BASE = (
    "You are a helpful assistant generating diverse, high-quality reasoning datasets as JSON arrays. "
    "If the requested language is Hindi (hi), you MUST write all Hindi text strictly in Devanagari script (no Latin transliteration). "
    "Output MUST be a single raw JSON array with no commentary, no explanations, no markdown, no backticks."
)

def build_generation_prompt(task: str, language: str, count: int, iteration: int = 1) -> str:
    """Return a prompt describing the desired JSON array for the provider.

    Includes localized answer requirements for Hindi and dynamic variety based on iteration.
    """
    random.seed(42 + iteration)  # Reproducible but varied per iteration
    
    if task == "temporal_order":
        if language == "en":
            context_focus = random.choice(TEMPORAL_CONTEXTS_EN)
            time_format = random.choice(TIME_FORMATS)
            examples = [
                {"context":"John arrived at 9:00. Mary arrived at 10:00.","question":"Did John arrive before Mary?","answer":"Yes"},
                {"context":"Alice started at 2:15 PM. Bob began at 1:50 PM.","question":"Did Bob begin after Alice started?","answer":"No"},
                {"context":"Ravi logged in just before noon. Geeta logged in at 12:05 PM.","question":"Did Ravi log in earlier?","answer":"Yes"},
            ]
            guidance = (
                f"ITERATION {iteration}: Focus on {context_focus} scenarios using {time_format}. "
                "Use varied time formats (HH:MM, 12h with AM/PM, relative phrases like 'just before noon', 'ten minutes after 3')."
                " Mix overlapping and non-overlapping events; avoid copying examples." \
                " STRICTLY balance answers: roughly half 'Yes' and half 'No' (never >60% of a single answer in the batch)." \
                " Avoid producing the same answer more than twice consecutively." \
                f" Generate completely FRESH examples - no repetition from previous iterations."
            )
            answer_clause = "answer (Yes/No)."
        else:  # hi
            context_focus = random.choice(TEMPORAL_CONTEXTS_HI)
            examples = [
                {"context":"रवि 9:00 बजे पहुँचा। गीता 10:00 बजे पहुँची।","question":"क्या रवि गीता से पहले पहुँचा?","answer":"हाँ"},
                {"context":"अलिस 14:15 पर शुरू हुई। बॉब 13:50 पर शुरू हुआ।","question":"क्या बॉब अलिस के बाद शुरू हुआ?","answer":"नहीं"},
                {"context":"सीमा दोपहर से ठीक पहले पहुँची। राज 12:05 बजे पहुँचा।","question":"क्या सीमा पहले पहुँची?","answer":"हाँ"},
            ]
            guidance = (
                f"पुनरावृत्ति {iteration}: {context_focus} परिदृश्यों पर ध्यान दें। "
                "विविध समय प्रारूप (HH:MM, 12 घंटे AM/PM, 'दोपहर से ठीक पहले') व सापेक्ष वाक्यांश शामिल करें। "
                "उत्तर संतुलित रखें: लगभग आधे 'हाँ' और आधे 'नहीं' (किसी एक का >60% नहीं)। लगातार तीन बार एक ही उत्तर न दें। "
                "पूर्णतः नए उदाहरण बनाएं - पिछली पुनरावृत्तियों से कोई दोहराव नहीं।"
            )
            answer_clause = "answer (हाँ/नहीं)."
    elif task == "spatial_relation":
        if language == "en":
            context_focus = random.choice(SPATIAL_CONTEXTS_EN)
            relation_type = random.choice(SPATIAL_RELATIONS)
            examples = [
                {"context":"A is north of B. B is east of C.","question":"Is A northwest of C?","answer":"No"},
                {"context":"X is left of Y. Y is left of Z.","question":"Is X left of Z?","answer":"Yes"},
                {"context":"Box1 is inside Box2. Box2 is inside Box3.","question":"Is Box1 inside Box3?","answer":"Yes"},
                {"context":"Lamp is on the table. The table is left of the sofa.","question":"Is the lamp right of the sofa?","answer":"No"},
                {"context":"P is south of Q. Q is south of R.","question":"Is P north of R?","answer":"No"},
            ]
            guidance = (
                f"ITERATION {iteration}: Focus on {context_focus} using {relation_type}. "
                "Include transitive chains, containment (inside/on), relative directions, and deliberately tricky negatives."
                " Use mixtures of left/right & cardinal directions; vary entity types." \
                " Maintain answer balance: roughly 50% Yes and 50% No in each batch (never all the same)." \
                " Avoid monotonous patterns like repeating 'Yes' more than twice sequentially." \
                f" Create entirely NEW scenarios - avoid repeating subjects or relationships from previous iterations."
            )
            answer_clause = "answer (Yes/No)."
        else:
            context_focus = random.choice(SPATIAL_CONTEXTS_HI)
            examples = [
                {"context":"A B के उत्तर में है। B C के पूर्व में है।","question":"क्या A C के उत्तर-पश्चिम में है?","answer":"नहीं"},
                {"context":"X Y के बाएँ है। Y Z के बाएँ है।","question":"क्या X Z के बाएँ है?","answer":"हाँ"},
                {"context":"डिब्बा1 डिब्बा2 के अंदर है। डिब्बा2 डिब्बा3 के अंदर है।","question":"क्या डिब्बा1 डिब्बा3 के अंदर है?","answer":"हाँ"},
                {"context":"दीपक मेज़ पर है। मेज़ सोफ़े के बाएँ है।","question":"क्या दीपक सोफ़े के दाएँ है?","answer":"नहीं"},
                {"context":"P Q के दक्षिण में है। Q R के दक्षिण में है।","question":"क्या P R के उत्तर में है?","answer":"नहीं"},
            ]
            guidance = (
                f"पुनरावृत्ति {iteration}: {context_focus} पर ध्यान दें। "
                "परिवर्ती श्रृंखला, अंदर/बाहर, ऊपर/नीचे (on/inside) व नकारात्मक पेचीदा उदाहरण शामिल करें। "
                "उत्तर संतुलित रखें: हर बैच में लगभग 50% 'हाँ' व 50% 'नहीं'; कभी भी सभी एक जैसे न हों। लगातार दो से अधिक बार एक ही उत्तर न दोहराएँ। "
                "पूर्णतः नए परिदृश्य बनाएं - पिछली पुनरावृत्तियों से विषयों या संबंधों का दोहराव न करें।"
            )
            answer_clause = "answer (हाँ/नहीं)."
    elif task == "semantic_similarity":
        # Hindi only currently
        examples = [
            {"s1":"बिल्ली सो रही है","s2":"एक बिल्ली झपकी ले रही है","answer":"अत्यंत समान"},
            {"s1":"बारिश हो रही है","s2":"धूप निकल रही है","answer":"असमान"},
            {"s1":"मैंने चाय पी","s2":"मैंने गरम चाय पी","answer":"समान"},
        ]
        guidance = (
            "विषयों की विविधता रखें (मौसम, व्यक्तियों की गतिविधि, वस्तुएँ)। कुछ जोड़े लगभग समान, कुछ आंशिक रूप से, कुछ विपरीत रखें।"
        )
        answer_clause = "answer (एक: " + ", ".join(SIM_LABELS_HI) + ")."
    else:
        raise ValueError(task)

    example_json = json.dumps(examples, ensure_ascii=False, indent=2)
    if task == "semantic_similarity":
        req_fields = f"Each object: s1 (string), s2 (string), {answer_clause}"
    else:
        req_fields = f"Each object: context (string), question (string), {answer_clause}"

    return textwrap.dedent(f"""
    Produce a JSON array with EXACTLY {count} objects for task '{task}' language '{language}'.
    {req_fields}
    {guidance}
    Rules: Output ONLY a JSON array. No prose, no labels, no backticks, no markdown fences. Do not number items. Do not add explanations.
    Examples (DO NOT COPY, create new variants):
    {example_json}
    """)

# ============================= PROVIDERS =====================================

class ProviderError(Exception):
    pass

class BaseProvider:
    name: str = "base"
    def generate(self, prompt: str, count: int) -> tuple[List[Dict], str]:
        """Return (items, raw_text). raw_text helps debug parsing failures."""
        raise NotImplementedError

    def __init__(self):
        # Store last raw response for debug even on parse failure
        self.last_raw: Optional[str] = None

class SarvamProvider(BaseProvider):
    def __init__(self, api_key: str, temperature: float = 0.4):
        super().__init__()
        self.api_key = api_key
        self.temperature = temperature
        self.name = f"sarvam"
        self.url = "https://api.sarvam.ai/v1/chat/completions"
    def generate(self, prompt: str, count: int) -> tuple[List[Dict], str]:
        payload = {
            "model": "sarvam-m",
            "messages": [
                {"role": "system", "content": SYSTEM_INSTRUCTION_BASE},
                {"role": "user", "content": prompt},
            ],
            "temperature": self.temperature,
            "max_tokens": 2000,  # Increased from 1400 to prevent truncation
        }
        headers = {"api-subscription-key": self.api_key, "Content-Type": "application/json"}
        r = requests.post(self.url, headers=headers, json=payload, timeout=60)
        if r.status_code == 429:
            raise ProviderError("rate_limit")
        if r.status_code >= 400:
            raise ProviderError(f"http_{r.status_code}")
        data = r.json()
        content = data.get("choices", [{}])[0].get("message", {}).get("content", "").strip()
        self.last_raw = content
        parsed = parse_json_array(content)
        return parsed, content

class GeminiProvider(BaseProvider):
    def __init__(self, api_key: str):
        super().__init__()
        self.api_key = api_key
        self.name = "gemini"
        self.url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={api_key}"
    def generate(self, prompt: str, count: int) -> tuple[List[Dict], str]:
        payload = {"contents": [{"parts": [{"text": SYSTEM_INSTRUCTION_BASE + "\n" + prompt}]}]}
        r = requests.post(self.url, json=payload, timeout=60)
        if r.status_code == 429:
            raise ProviderError("rate_limit")
        if r.status_code >= 400:
            raise ProviderError(f"http_{r.status_code}")
        data = r.json()
        # Gemini responses can be nested; extract text parts
        text_segments = []
        for cand in data.get("candidates", []):
            for part in cand.get("content", {}).get("parts", []):
                t = part.get("text")
                if t:
                    text_segments.append(t)
        content = "\n".join(text_segments).strip()
        self.last_raw = content
        parsed = parse_json_array(content)
        return parsed, content

class MistralProvider(BaseProvider):
    def __init__(self, api_key: str, temperature: float = 0.7):
        super().__init__()
        self.api_key = api_key
        self.temperature = temperature
        self.name = "mistral"
        self.url = "https://api.mistral.ai/v1/chat/completions"
    
    def generate(self, prompt: str, count: int) -> tuple[List[Dict], str]:
        payload = {
            "model": "mistral-large-latest",  # Good for multilingual tasks
            "messages": [
                {"role": "system", "content": SYSTEM_INSTRUCTION_BASE},
                {"role": "user", "content": prompt},
            ],
            "temperature": self.temperature,
            "max_tokens": 2000,
        }
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        r = requests.post(self.url, headers=headers, json=payload, timeout=60)
        if r.status_code == 429:
            raise ProviderError("rate_limit")
        if r.status_code == 500:
            raise ProviderError("server_error")
        if r.status_code == 502 or r.status_code == 503:
            raise ProviderError("server_unavailable")
        if r.status_code >= 400:
            raise ProviderError(f"http_{r.status_code}")
        data = r.json()
        content = data.get("choices", [{}])[0].get("message", {}).get("content", "").strip()
        self.last_raw = content
        parsed = parse_json_array(content)
        return parsed, content

class FallbackTemplateProvider(BaseProvider):
    def __init__(self):
        super().__init__()
        self.name = "fallback"

    def generate(self, prompt: str, count: int) -> tuple[List[Dict], str]:
        # EMERGENCY FALLBACK - DO NOT USE FOR REAL DATASET
        # This should only be used to prevent total failure, not for production data
        print("[CRITICAL] Using fallback provider - this should not happen in production!")
        print("[CRITICAL] Fallback data will NOT be written to file to avoid contamination")
        
        # Raise an error instead of providing template data to avoid polluting dataset
        raise ProviderError("fallback_emergency_only")

# ============================= VALIDATION HELPERS ===========================

# Validation per task

def normalize_yes_no(ans: str) -> Optional[str]:
    raw = ans.strip().strip('"\'').lower()
    # remove trailing punctuation
    raw = re.sub(r"[\.!?\u0964]+$","", raw)
    variants = {
        "yes":"Yes","y":"Yes","yeah":"Yes","yep":"Yes","sure":"Yes","true":"Yes","ok":"Yes","okay":"Yes",
        "no":"No","n":"No","nope":"No","false":"No",
        "हाँ":"Yes","हाँ जी":"Yes","जी":"Yes","जी हाँ":"Yes","हां":"Yes","हां जी":"Yes",
        "नहीं":"No","ना":"No","नही":"No","नहीं जी":"No",
    }
    if raw in variants: return variants[raw]
    # maybe original exact forms
    if ans in YES_NO_EN: return ans
    if ans in YES_NO_HI: return YES_NO_HI_TO_EN[ans]
    return None

def denormalize_yes_no(ans_en: str, language: str) -> str:
    if language == 'hi':
        return YES_NO_EN_TO_HI.get(ans_en, ans_en)
    return ans_en

def normalize_similarity(ans: str) -> Optional[str]:
    raw = ans.strip().strip('"\'')
    raw_clean = re.sub(r"[\.!?\u0964]+$","", raw).lower()
    # direct maps
    if raw in SIM_LABELS_EN: return raw
    if raw in SIM_LABELS_HI: return SIM_HI_TO_EN[raw]
    # fuzzy english
    fuzzy_en = {
        "very similar":"Very similar","highly similar":"Very similar","extremely similar":"Very similar",
        "similar":"Similar","somewhat similar":"Somewhat similar","partly similar":"Somewhat similar","partially similar":"Somewhat similar",
        "not similar":"Not similar","dissimilar":"Not similar","different":"Very different","very different":"Very different","highly different":"Very different",
    }
    if raw_clean in fuzzy_en: return fuzzy_en[raw_clean]
    # fuzzy hindi
    fuzzy_hi = {
        "अत्यधिक समान":"Very similar","बहुत समान":"Very similar","अत्यंत समान":"Very similar",
        "समान":"Similar","कुछ हद तक समान":"Somewhat similar","आंशिक रूप से समान":"Somewhat similar","थोड़ा समान":"Somewhat similar",
        "असमान":"Not similar","भिन्न":"Very different","बेहद भिन्न":"Very different","काफी भिन्न":"Very different",
    }
    if raw_clean in fuzzy_hi: return fuzzy_hi[raw_clean]
    return None

def denormalize_similarity(ans_en: str, language: str) -> str:
    if language == 'hi':
        return SIM_EN_TO_HI.get(ans_en, ans_en)
    return ans_en

def validate_item(task: str, item: Dict, language: str) -> Optional[Dict]:
    try:
        if task in ("temporal_order", "spatial_relation"):
            if not all(k in item for k in ("context","question","answer")): return None
            raw = str(item["answer"]).strip()
            norm = normalize_yes_no(raw)
            if not norm: return None
            # store localized form depending on language
            localized = denormalize_yes_no(norm, language)
            return {
                "task": task,
                "context": item["context"].strip(),
                "question": item["question"].strip(),
                "answer": localized,
                "answer_en": norm,
            }
        if task == "semantic_similarity":
            if not all(k in item for k in ("s1","s2","answer")): return None
            raw = str(item["answer"]).strip()
            norm = normalize_similarity(raw)
            if not norm: return None
            localized = denormalize_similarity(norm, language)
            return {
                "task": task,
                "s1": item["s1"].strip(),
                "s2": item["s2"].strip(),
                "answer": localized,
                "answer_en": norm,
            }
    except Exception:
        return None
    return None

# ============================= GENERATION LOOP ===============================

@dataclass
class TaskSpec:
    task: str
    language: str
    target: int
    batch: int

@dataclass
class RunConfig:
    out_file: str
    shard_dir: Optional[str]
    max_retries: int = 6
    backoff_base: float = 2.0
    seed: int = 42
    debug: bool = False

class MultiGenerator:
    def __init__(self, task_specs: List[TaskSpec], run_cfg: RunConfig, temperature: float = 0.4):
        self.task_specs = task_specs
        self.run_cfg = run_cfg
        random.seed(run_cfg.seed)
        self.providers: List[BaseProvider] = [
            *(SarvamProvider(k, temperature=temperature) for k in SARVAM_API_KEYS if "REPLACE" not in k),
        ]
        if GEMINI_API_KEY and "REPLACE" not in GEMINI_API_KEY:
            self.providers.append(GeminiProvider(GEMINI_API_KEY))
        if MISTRAL_API_KEY and "your_mistral_api_key_here" not in MISTRAL_API_KEY:
            self.providers.append(MistralProvider(MISTRAL_API_KEY, temperature=temperature))
        self.providers.append(FallbackTemplateProvider())
        self.current_provider_idx = 0
        self.dedup = set()
        self.buffer: List[Dict] = []
        
        # Provider health tracking
        self.provider_errors = {}  # Track consecutive errors per provider
        self.provider_last_success = {}  # Track last successful call time

    def cycle_provider(self):
        # Mark current provider as having an error
        current_name = self.providers[self.current_provider_idx].name
        self.provider_errors[current_name] = self.provider_errors.get(current_name, 0) + 1
        
        # Find next healthy provider
        original_idx = self.current_provider_idx
        attempts = 0
        while attempts < len(self.providers):
            self.current_provider_idx = (self.current_provider_idx + 1) % len(self.providers)
            provider_name = self.providers[self.current_provider_idx].name
            
            # Skip providers with too many recent errors
            error_count = self.provider_errors.get(provider_name, 0)
            if error_count < 3 or provider_name == "fallback":  # Always allow fallback as last resort
                break
            attempts += 1
        
        new_name = self.providers[self.current_provider_idx].name
        print(f"[Provider] Switched to {new_name} (prev errors: {self.provider_errors.get(new_name, 0)})")
        
        # Reset error count if we've cycled through all providers
        if attempts >= len(self.providers) - 1:
            print("[Provider] Resetting error counts - all providers had issues")
            self.provider_errors.clear()
    
    def mark_provider_success(self):
        """Mark current provider as successful, resetting error count"""
        current_name = self.providers[self.current_provider_idx].name
        self.provider_errors[current_name] = 0
        self.provider_last_success[current_name] = time.time()

    def current_provider(self) -> BaseProvider:
        return self.providers[self.current_provider_idx]

    def write_buffer(self):
        if not self.buffer: return
        with open(self.run_cfg.out_file, 'a', encoding='utf-8') as f:
            for ex in self.buffer:
                f.write(json.dumps(ex, ensure_ascii=False) + "\n")
        print(f"[Write] Flushed {len(self.buffer)} records -> {self.run_cfg.out_file}")
        self.buffer.clear()

    def canonical_hash(self, ex: Dict) -> str:
        return hashlib.md5(json.dumps(ex, sort_keys=True, ensure_ascii=False).encode()).hexdigest()

    def structural_key(self, v: Dict) -> str:
        """Key ignoring the answer so we only block truly duplicate prompts/contexts.

        For yes/no tasks we use (task, lang, context, question). For similarity tasks (task, lang, s1, s2).
        This lets us accept different answers if provider ever varies (rare) and prevents over-reject when
        only answer differs. It also allows us to salvage batches that are all dups except for answer.
        """
        if v['task'] in ('temporal_order','spatial_relation'):
            return hashlib.md5((v['task']+'|'+v['lang']+'|'+v['context']+'|'+v['question']).encode()).hexdigest()
        if v['task'] == 'semantic_similarity':
            return hashlib.md5((v['task']+'|'+v['lang']+'|'+v['s1']+'|'+v['s2']).encode()).hexdigest()
        return self.canonical_hash(v)

    def log_debug(self, *parts: Any):
        if not self.run_cfg.debug:
            return
        line = " ".join(str(p) for p in parts)
        with open('generation_debug.log','a',encoding='utf-8') as f:
            f.write(line + "\n")

    def generate_for_spec(self, spec: TaskSpec):
        print(f"\n[Task] {spec.task} ({spec.language}) target={spec.target}")
        produced = 0
        consecutive_empty = 0
        iteration = 1  # Track iteration for dynamic prompts
        adaptive_batch_size = spec.batch  # Start with requested batch size
        low_yield_count = 0  # Track consecutive low-yield batches
        
        while produced < spec.target:
            batch_size = min(adaptive_batch_size, spec.target - produced)
            prompt = build_generation_prompt(spec.task, spec.language, batch_size, iteration)
            retries = 0
            while retries <= self.run_cfg.max_retries:
                provider = self.current_provider()
                try:
                    items, raw = provider.generate(prompt, batch_size)
                    if self.run_cfg.debug:
                        self.log_debug(f"PROVIDER={provider.name} TASK={spec.task} LANG={spec.language} BATCH={batch_size} ITER={iteration}")
                        # Keep raw snapshot (truncate if huge)
                        snippet = raw[:2000]
                        self.log_debug("RAW:", snippet)
                        # Log if we got partial items through salvage parsing
                        if len(items) > 0 and len(items) < batch_size:
                            self.log_debug(f"SALVAGED {len(items)}/{batch_size} items from truncated response")
                    # Validate & filter with rejection reasons
                    valid: List[Dict] = []
                    if self.run_cfg.debug:
                        self.log_debug(f"CANDIDATE_COUNT={len(items)}")
                    dup_only = True  # Track if every rejection is due to dup
                    batch_structural_keys = set()
                    salvaged: List[Dict] = []
                    for idx, it in enumerate(items):
                        reason = None
                        v = validate_item(spec.task, it, spec.language)
                        if not v:
                            reason = "schema_or_label"
                            dup_only = False
                        else:
                            v['lang'] = spec.language
                            # structural key ignoring answer content
                            sk = self.structural_key(v)
                            batch_structural_keys.add(sk)
                            if sk in self.dedup:
                                reason = "dup"
                            else:
                                # full hash with answer to allow future potential answer diff tracking
                                h_full = self.canonical_hash(v)
                                self.dedup.add(sk)  # track structural duplicates
                                self.dedup.add(h_full)
                                valid.append(v)
                        if self.run_cfg.debug:
                            if reason:
                                self.log_debug(f"REJECT idx={idx} reason={reason} raw_answer={it.get('answer')!r}")
                            else:
                                self.log_debug(f"ACCEPT idx={idx} answer={v.get('answer')} en={v.get('answer_en')}")
                    if not valid:
                        # Salvage rule: if all rejections were duplicates (provider produced contexts we've seen)
                        # AND we have at least 1 distinct structural key in this batch not already accepted earlier in batch (i.e. the duplicates truly existed before),
                        # we will allow up to first 3 duplicates to pass (prevents stall when diversity exhausted temporarily).
                        if dup_only and batch_structural_keys:
                            salvage_count = 0
                            for idx, it in enumerate(items):
                                if salvage_count >= 3:  # Increased from 2 to 3
                                    break
                                v = validate_item(spec.task, it, spec.language)
                                if not v:
                                    continue
                                v['lang'] = spec.language
                                sk = self.structural_key(v)
                                if sk in self.dedup:
                                    # accept anyway as salvage
                                    salvage_count += 1
                                    valid.append(v)
                                    if self.run_cfg.debug:
                                        self.log_debug(f"SALVAGE_ACCEPT idx={idx} reason=dup_only key={sk} answer={v.get('answer')}")
                            if not valid:
                                consecutive_empty += 1
                                raise ProviderError("empty_batch")
                        else:
                            # If we got some items but not enough, and it's not just duplicates, 
                            # accept whatever we have if it's at least 2 items for small batches
                            if len(items) >= 2 and batch_size <= 10:
                                # Re-process items with more lenient duplicate checking
                                for idx, it in enumerate(items):
                                    v = validate_item(spec.task, it, spec.language)
                                    if v:
                                        v['lang'] = spec.language
                                        sk = self.structural_key(v)
                                        # For low-yield batches, allow some duplicates
                                        if sk not in self.dedup or len(valid) < 2:
                                            if sk not in self.dedup:
                                                self.dedup.add(sk)
                                            h_full = self.canonical_hash(v)
                                            self.dedup.add(h_full)
                                            valid.append(v)
                                            if self.run_cfg.debug:
                                                self.log_debug(f"LOWBATCH_ACCEPT idx={idx} answer={v.get('answer')} reason=low_yield")
                                if valid:
                                    if self.run_cfg.debug:
                                        self.log_debug(f"ACCEPTED_LOWBATCH: {len(valid)} items from {len(items)} candidates")
                                else:
                                    consecutive_empty += 1
                                    raise ProviderError("empty_batch")
                            else:
                                consecutive_empty += 1
                                raise ProviderError("empty_batch")
                    consecutive_empty = 0
                    self.buffer.extend(valid)
                    produced += len(valid)
                    iteration += 1  # Increment for next batch to get variety
                    
                    # Mark provider as successful
                    self.mark_provider_success()
                    
                    # Adaptive batch size adjustment based on yield
                    yield_ratio = len(valid) / batch_size if batch_size > 0 else 0
                    if yield_ratio < 0.5:  # Low yield
                        low_yield_count += 1
                        if low_yield_count >= 2 and adaptive_batch_size < spec.batch * 2:
                            adaptive_batch_size = min(adaptive_batch_size + 2, spec.batch * 2)
                            if self.run_cfg.debug:
                                self.log_debug(f"ADAPTIVE_BATCH_INCREASE: {adaptive_batch_size} (low yield)")
                    else:  # Good yield
                        low_yield_count = 0
                        if adaptive_batch_size > spec.batch:
                            adaptive_batch_size = max(adaptive_batch_size - 1, spec.batch)
                    
                    print(f"[OK] {provider.name} +{len(valid)} (total {produced}/{spec.target}) iter={iteration-1} yield={yield_ratio:.2f} batch={adaptive_batch_size}")
                    if len(self.buffer) >= 500:
                        self.write_buffer()
                    break
                except ProviderError as e:
                    if str(e) == "fallback_emergency_only":
                        print(f"[ERROR] Fallback provider should not be used for dataset generation!")
                        print(f"[ERROR] Check your API keys and provider setup.")
                        retries += 1
                        self.cycle_provider()
                        continue
                    print(f"[Warn] Provider {provider.name} failed: {e}")
                    self.log_debug(f"FAIL provider={provider.name} error={e} task={spec.task} lang={spec.language} batch={batch_size} iter={iteration}")
                    # Log raw provider output on failure
                    if self.run_cfg.debug and getattr(provider, 'last_raw', None):
                        snippet_fail = provider.last_raw[:5000]
                        self.log_debug("RAW_FAIL:", snippet_fail)
                    retries += 1
                    # (Adaptive batch shrink disabled per user request)
                    if str(e) == 'rate_limit':
                        self.cycle_provider()
                    elif retries % 2 == 1:
                        # backoff then maybe cycle
                        sleep = self.run_cfg.backoff_base ** retries + random.random()
                        time.sleep(min(sleep, 60))
                        self.cycle_provider()
                    else:
                        self.cycle_provider()
                except Exception as e:
                    print(f"[Error] Unexpected: {e}\n{traceback.format_exc()}")
                    retries += 1
                    self.cycle_provider()
            else:
                print(f"[Abort] Max retries exceeded for spec {spec.task}/{spec.language}")
                break
        # flush remainder for this spec
        self.write_buffer()

    def run(self):
        # Remove existing file prompt
        if os.path.exists(self.run_cfg.out_file):
            print(f"[Info] Overwriting existing {self.run_cfg.out_file}")
            os.remove(self.run_cfg.out_file)
        for spec in self.task_specs:
            self.generate_for_spec(spec)
        # Final flush
        self.write_buffer()
        print("\n[Done] Generation complete.")

# ============================= CLI ===========================================

def parse_args():
    ap = argparse.ArgumentParser(description="Multilingual reasoning synthetic generator")
    ap.add_argument('--out', type=str, default='multilingual_reasoning.jsonl')
    ap.add_argument('--en-temporal', type=int, default=10000)
    ap.add_argument('--en-spatial', type=int, default=10000)
    ap.add_argument('--hi-temporal', type=int, default=8000)
    ap.add_argument('--hi-spatial', type=int, default=8000)
    ap.add_argument('--hi-similarity', type=int, default=8000)
    ap.add_argument('--batch', type=int, default=25)
    ap.add_argument('--max-retries', type=int, default=6)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--debug', action='store_true', help='Enable verbose debug logging & raw provider dumps')
    ap.add_argument('--temperature', type=float, default=0.8, help='Sampling temperature for Sarvam provider (default 0.8 for more diversity)')
    return ap.parse_args()

def main():
    args = parse_args()
    specs = [
        TaskSpec('temporal_order','en', args.en_temporal, args.batch),
        TaskSpec('spatial_relation','en', args.en_spatial, args.batch),
        TaskSpec('temporal_order','hi', args.hi_temporal, args.batch),
        TaskSpec('spatial_relation','hi', args.hi_spatial, args.batch),
        TaskSpec('semantic_similarity','hi', args.hi_similarity, args.batch),
    ]
    run_cfg = RunConfig(out_file=args.out, shard_dir=None, max_retries=args.max_retries, seed=args.seed, debug=args.debug)
    # Rebuild providers with temperature
    # (Simplest: monkey patch after instantiation) but cleaner to pass temperature when creating SarvamProvider
    mg = MultiGenerator(specs, run_cfg, temperature=args.temperature)
    mg.run()

if __name__ == '__main__':
    main()
